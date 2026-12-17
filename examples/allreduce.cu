// Independent FP32 correctness check. No MPI or Python packages required.
#include <cuda_runtime.h>
#include <nccl.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

#define CUDA(expr) do { cudaError_t e=(expr); if(e!=cudaSuccess){\
  fprintf(stderr,"%s: %s\n",#expr,cudaGetErrorString(e)); return 1;}}while(0)
#define NCCL(expr) do { ncclResult_t e=(expr); if(e!=ncclSuccess){\
  fprintf(stderr,"%s: %s\n",#expr,ncclGetErrorString(e)); return 1;}}while(0)

__global__ void fill(float* x,size_t n,float value) {
  for(size_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=size_t(blockDim.x)*gridDim.x)
    x[i]=value;
}
__device__ inline unsigned long long ns() {
  unsigned long long v;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
  return v;
}
__global__ void delayedStart(unsigned long long delay) {
  unsigned long long t=ns();
  while(ns()-t<delay) {}
}
static int number(const char* s,int low,int high) {
  char* tail=nullptr;
  long v=strtol(s,&tail,10);
  if(!*s || *tail || v<low || v>high){fprintf(stderr,"invalid argument %s\n",s);exit(2);}
  return int(v);
}
// Publish a fresh NCCL ID to a private shared directory. Never reuse an old ID.
static int rendezvous(ncclUniqueId* uid,int rank,const char* name) {
  if(rank==0) {
    NCCL(ncclGetUniqueId(uid));
    int fd=open(name,O_WRONLY|O_CREAT|O_EXCL,0600);
    if(fd<0){perror("create new ID file");return 1;}
    ssize_t n=write(fd,uid,sizeof(*uid));
    if(close(fd) || n!=ssize_t(sizeof(*uid))) return 1;
    return 0;
  }
  for(int i=0;i<1200;i++) {
    int fd=open(name,O_RDONLY);
    if(fd>=0) {
      ssize_t n=read(fd,uid,sizeof(*uid));
      close(fd);
      if(n==ssize_t(sizeof(*uid))) return 0;
    } else if(errno!=ENOENT) {perror("read ID file");return 1;}
    usleep(50000);
  }
  fprintf(stderr,"timed out waiting for rank zero\n");
  return 1;
}

int main(int argc,char** argv) {
  int ngpu=2,iters=12,mib=16,rank=-1,world=0,delay_ms=0,delay_rank=0;
  const char* idfile=nullptr;
  for(int i=1;i<argc;i+=2) {
    if(i+1==argc){fprintf(stderr,"missing value\n");return 2;}
    const char* key=argv[i];
    const char* val=argv[i+1];
    if(!strcmp(key,"--gpus")) ngpu=number(val,1,256);
    else if(!strcmp(key,"--mib")) mib=number(val,1,4096);
    else if(!strcmp(key,"--iterations")) iters=number(val,1,1000000);
    else if(!strcmp(key,"--rank")) rank=number(val,0,255);
    else if(!strcmp(key,"--world")) world=number(val,2,256);
    else if(!strcmp(key,"--id-file")) idfile=val;
    else if(!strcmp(key,"--delay-ms")) delay_ms=number(val,0,30000);
    else if(!strcmp(key,"--delay-rank")) delay_rank=number(val,0,255);
    else {fprintf(stderr,"unknown option %s\n",key);return 2;}
  }
  if(rank>=0) {
    if(!idfile || rank>=world) return 2;
    ngpu=1;
  } else {
    if(world || idfile || ngpu<2) return 2;
    world=ngpu;
  }
  if(delay_rank>=world) return 2;
  int visible;
  CUDA(cudaGetDeviceCount(&visible));
  if(visible<ngpu) {fprintf(stderr,"insufficient visible GPUs\n");return 1;}
  std::vector<ncclComm_t> comm(ngpu);
  std::vector<cudaStream_t> streams(ngpu);
  std::vector<float*> in(ngpu),out(ngpu);
  size_t bytes=size_t(mib)<<20, n=bytes/sizeof(float);
  if(rank>=0) {
    CUDA(cudaSetDevice(0));
    ncclUniqueId uid;
    if(rendezvous(&uid,rank,idfile)) return 1;
    NCCL(ncclCommInitRank(&comm[0],world,uid,rank));
  } else {
    NCCL(ncclCommInitAll(comm.data(),ngpu,nullptr));
  }
  for(int i=0;i<ngpu;i++){
    CUDA(cudaSetDevice(i));
    CUDA(cudaStreamCreateWithFlags(&streams[i],cudaStreamNonBlocking));
    CUDA(cudaMalloc(&in[i],bytes));
    CUDA(cudaMalloc(&out[i],bytes));
  }
  for(int it=0;it<iters;++it){
    for(int i=0;i<ngpu;i++){
      CUDA(cudaSetDevice(i));
      int r=rank<0?i:rank;
      fill<<<256,256,0,streams[i]>>>(in[i],n,float(r+1+it%2));
      CUDA(cudaGetLastError());
      CUDA(cudaMemsetAsync(out[i],0,bytes,streams[i]));
      if(delay_ms && it==iters/2 && r==delay_rank) {
        delayedStart<<<1,1,0,streams[i]>>>(1000000ull*delay_ms);
        CUDA(cudaGetLastError());
      }
    }
    NCCL(ncclGroupStart());
    for(int i=0;i<ngpu;i++){
      CUDA(cudaSetDevice(i));
      NCCL(ncclAllReduce(in[i],out[i],n,ncclFloat,ncclSum,comm[i],streams[i]));
    }
    NCCL(ncclGroupEnd());
    for(int i=0;i<ngpu;i++){
      CUDA(cudaSetDevice(i));
      CUDA(cudaStreamSynchronize(streams[i]));
    }
  }
  std::vector<float> result(n);
  for(int i=0;i<ngpu;i++){
    CUDA(cudaSetDevice(i));
    CUDA(cudaMemcpy(result.data(),out[i],bytes,cudaMemcpyDeviceToHost));
    float expected=float(world*(world+1)/2+world*((iters-1)%2));
    for(size_t j=0;j<n;j++) if(result[j]!=expected){
      fprintf(stderr,"wrong sum device %d, element %zu, got %f expected %f\n",
              i,j,result[j],expected);return 1;
    }
    NCCL(ncclCommDestroy(comm[i]));
    CUDA(cudaFree(in[i])); CUDA(cudaFree(out[i]));
    CUDA(cudaStreamDestroy(streams[i]));
  }
  printf("PASS: checked %zu FP32 outputs on %d local GPU(s), %d ranks, %d calls\n",
         n,ngpu,world,iters);
  return 0;
}
