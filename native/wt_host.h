#pragma once
#include "wt_stream.h"
#include <stdlib.h>
#include <new>
#include <pthread.h>

struct WtHost {
  WtOutput out;
  WtPage* gpu=nullptr;
  WtDevice* device=nullptr;
  WtNetPage net{};
  uint64_t heads[MAXCHANNELS]{}, live[MAXCHANNELS][2]{}, netHead=0;
  pthread_t thread{};
  std::atomic<bool> stop{false};
  unsigned pollUs=500;
};

static unsigned wtOption(const char* name, unsigned fallback, unsigned low, unsigned high) {
  const char* s=getenv(name);
  if (!s || !*s) return fallback;
  char* end=nullptr;
  unsigned long v=strtoul(s,&end,10);
  if (!end || *end || v<low || v>high) {
    WARN("WaitTrail ignores invalid %s",name);
    return fallback;
  }
  return unsigned(v);
}
static void wtDrain(WtHost* h) {
  for (int c=0;c<MAXCHANNELS;++c) {
    h->out.drain(c,h->gpu[c].stream,h->heads[c]);
    for (int side=0;side<2;++side) {
      WtEvent e;
      uint64_t v=wtReadSlot(h->gpu[c].live[side],h->live[c][side],e);
      if (!v) continue;
      h->out.event(c,e,v);
      h->live[c][side]=v;
    }
  }
  h->out.drain(-1,h->net.stream,h->netHead);
}
static void* wtWatch(void* arg) {
  WtHost* h=static_cast<WtHost*>(arg);
  uint64_t pulse=0;
  while (!h->stop.load(std::memory_order_acquire)) {
    wtDrain(h);
    uint64_t now=wtMonoNs();
    if (now-pulse>=100000000ull) {
      h->out.put(-1,"pulse",WtEvent{});
      pulse=now;
    }
    if (fflush(h->out.file)!=0) {
      WARN("WaitTrail output failed for rank %d",h->out.rank);
      break;
    }
    usleep(h->pollUs);
  }
  wtDrain(h);
  h->out.put(-1,"close",WtEvent{});
  fflush(h->out.file);
  return nullptr;
}
static void wtRelease(WtHost* h) {
  if (h->out.file) fclose(h->out.file);
  if (h->gpu) cudaFreeHost(h->gpu);
  if (h->device) cudaFree(h->device);
  delete h;
}
static ncclResult_t wtInit(ncclComm* c, ncclKernelComm* dev, cudaStream_t stream) {
  const char* dir=getenv("WT_DIR");
  if (!dir || !*dir || c->nRanks<2) return ncclSuccess;
  if (!c->sharedRes || c->sharedRes->owner!=c || c->shareResources) {
    WARN("WaitTrail disabled on shared communicators");
    return ncclSuccess;
  }
  WtHost* h=new(std::nothrow) WtHost();
  if (!h) return ncclSystemError;
  h->out=WtOutput{nullptr,c->commHash,c->rank,c->nRanks,0};
  h->pollUs=wtOption("WT_POLL_US",500,20,1000000);
  char path[4096];
  int n=snprintf(path,sizeof(path),"%s/wt-%016" PRIx64 "-r%d-p%ld.ndjson",
                 dir,uint64_t(c->commHash),c->rank,long(getpid()));
  int fd=(n>0 && size_t(n)<sizeof(path))?open(path,O_CREAT|O_WRONLY|O_CLOEXEC|O_EXCL,0600):-1;
  if (fd<0 || !(h->out.file=fdopen(fd,"w"))) {
    WARN("WaitTrail cannot create a fresh stream in WT_DIR");
    if (fd>=0) close(fd);
    wtRelease(h);
    return ncclSystemError;
  }
  const size_t size=sizeof(WtPage)*MAXCHANNELS;
  WtPage* mapped=nullptr;
  // NCCL synchronizes its own initialization stream before comm use.
  if (cudaHostAlloc((void**)&h->gpu,size,cudaHostAllocMapped)!=cudaSuccess ||
      cudaHostGetDevicePointer((void**)&mapped,h->gpu,0)!=cudaSuccess ||
      cudaMalloc((void**)&h->device,sizeof(WtDevice)*MAXCHANNELS)!=cudaSuccess ||
      cudaMemsetAsync(h->device,0,sizeof(WtDevice)*MAXCHANNELS,stream)!=cudaSuccess) {
    WARN("WaitTrail cannot allocate observation buffers");
    wtRelease(h);
    return ncclUnhandledCudaError;
  }
  memset(h->gpu,0,size);
  unsigned floor=wtOption("WT_MIN_US",30,1,60000000);
  unsigned hard=wtOption("WT_HARD_US",1000,1,60000000);
  WtLimits limits{uint64_t(floor)*1000,uint64_t(hard)*1000,
    wtOption("WT_FACTOR",5,2,1000),wtOption("WT_WARMUP",8,1,1000000)};
  h->out.put(-1,"open",WtEvent{0,0,0,{limits.floorNs,limits.hardNs,
      limits.factor,limits.warmup,h->pollUs}});
  if (pthread_create(&h->thread,nullptr,wtWatch,h)!=0) {
    wtRelease(h);
    return ncclSystemError;
  }
  dev->wt=WtConfig{mapped,h->device,limits};
  c->wtHost=h;
  if (c->proxyState) __atomic_store_n(&c->proxyState->wtNet,&h->net,__ATOMIC_RELEASE);
  return ncclSuccess;
}
// Called by commFree after the proxy progress thread has joined. No CUDA API
// is executed by the observer, including while a kernel is stuck polling.
static void wtFinish(ncclComm* c) {
  WtHost* h=c->wtHost;
  if (!h) return;
  h->stop.store(true,std::memory_order_release);
  pthread_join(h->thread,nullptr);
  c->wtHost=nullptr;
  wtRelease(h);
}
