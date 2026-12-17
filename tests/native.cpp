// Drive the very same bookkeeping as the CUDA hook with controlled clock
// reads. This tests record construction and time arithmetic, not GPU ordering.
#include "wt_stream.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <thread>

#define __device__
#define __forceinline__ inline
#define __noinline__ __attribute__((noinline))
#define NCCL_STEPS 8
#define WT_HOST_TEST
static uint64_t clock_ns;
static uint64_t wtTestClock(){return clock_ns;}
static void __threadfence_system(){std::atomic_thread_fence(std::memory_order_seq_cst);}
struct ncclConnInfo {uint64_t step; unsigned wtRoute;};
struct ncclRing {int prev,next;};
struct Peer {ncclConnInfo recv[1],send[1];};
struct Shared {
  WtTrack wt;
  int channelId,aborted;
  struct {int nRanks; WtConfig wt;} comm;
  struct {ncclRing ring; Peer* peers[4];} channel;
} ncclShmem{};
static uint64_t roundUp(uint64_t x,uint64_t n){return (x+n-1)/n*n;}
#include "wt_device.h"

static void testModel(){
  for(unsigned n: {2u,3u,4u,8u,64u}){
    uint64_t progress[2]={16,32};
    for(unsigned a=0;a<8*(2*n-1);a++){
      unsigned dirs=wtDirs(wtPhase(a,n,2));
      for(unsigned s=0;s<2;++s) if(dirs&(1u<<s)){
        progress[s]+=2;
        assert(wtGoal(a,s,n,2,2,s?32:16)==progress[s]);
      }
    }
  }
  WtBaseline bins[WT_BUCKETS]{};
  WtLimits lim{1000,1000000,4,3};
  uint64_t refs[2];
  for (int j=0;j<4;++j) assert(!wtDetect(bins,lim,17,500,700,refs));
  assert(wtDetect(bins,lim,17,3000,500,refs)==WT_CHECK);
  assert(wtDetect(bins,lim,17,500,5000,refs)==(WT_LOCAL|WT_TOTAL));
  assert(wtDetect(bins,lim,17,4000,5000,refs)==7);
  assert(refs[0]==500 && refs[1]==700);
  assert(wtDetect(bins,lim,18,4000,5000,refs)==0); // cold class
  assert(wtDetect(bins,lim,19,1000000,1,refs)==5);
}

static void testStream(){
  WtSlot s{};
  WtEvent e{};
  s.stamp=3; assert(!wtReadSlot(s,0,e));
  wtWriteCPU(s,19,WtEvent{WT_END,7,14,{0}});
  assert(wtReadSlot(s,0,e)==19 && e.work==7);
  assert(wtReadSlot(s,19,e)==0);
  WtSlot ring[4]{};
  for(unsigned i=1;i<=6;i++) wtWriteCPU(ring[(i-1)%4],i,WtEvent{WT_END,i,14,{0}});
  FILE* tmp=tmpfile();
  assert(tmp);
  WtOutput out{tmp,0x123,0,4,0};
  uint64_t last=0;
  out.drain(0,ring,last);
  out.drain(0,ring,last);
  assert(last==6);
  rewind(tmp);
  char buf[1024];
  assert(fgets(buf,sizeof(buf),tmp) && strstr(buf,"gap"));
  fclose(tmp);
  std::atomic<bool> done{false};
  std::thread producer([&](){
    for(uint64_t n=20;n<50020;n++)
      wtWriteCPU(s,n,WtEvent{WT_LIVE,n,n+1,{n,2*n,3*n}});
    done.store(true);
  });
  last=19;
  while(!done.load() || last<50019){
    uint64_t n=wtReadSlot(s,last,e);
    if(n){assert(e.work==n && e.action==n+1 && e.x[2]==3*n);last=n;}
  }
  producer.join();
}

static void testProbe(){
  static WtPage page{};
  static WtDevice dev{};
  Peer up{},down{};
  up.recv[0]={0,WT_P2P};down.send[0]={0,WT_NET};
  ncclShmem.channel.ring={3,1};
  ncclShmem.channel.peers[3]=&up; ncclShmem.channel.peers[1]=&down;
  ncclShmem.comm.nRanks=4;
  ncclShmem.comm.wt=WtConfig{&page,&dev,{20000,100000,5,4}};
  WtOutput out{stdout,0x5a,0,4,0};
  uint64_t last=0;
  wtStart(1,2,2);
  clock_ns=1000;
  for(unsigned i=0;i<42;i++){
    bool empty=(i==4);
    wtEnter(1,i,!empty);
    if(empty){clock_ns+=500000;continue;}
    unsigned dirs=wtDirs(wtPhase(i,4,2));
    for(unsigned s=0;s<2;s++) if(dirs&(1u<<s)){
      ncclShmem.wt.obs[s]={wtGoal(i,s,4,2,2,0),unsigned((i==8 && s==1)||(i==10 && s==0))};
    }
    if(i==8) {
      wtActive(false,1,i,1,18,8,1);
      WtEvent live;
      assert(wtReadSlot(page.live[1],0,live)==1 && live.x[2]==8);
      wtActive(true,1,i,1,18,10,1);
      assert(wtReadSlot(page.live[1],1,live)==2 && live.kind==WT_CLEAR);
    }
    clock_ns+=i==8?200000:500;
    wtGate(4096,dirs);
    clock_ns+=i==10?400000:1000;
  }
  wtStop(1);
  out.drain(0,page.stream,last);
  assert(last==6); // BEGIN, two SLOW events, two segments, END
  assert(page.stream[1].event.action==8 && page.stream[1].event.x[2]==2);
  assert(page.stream[2].event.action==10 && page.stream[2].event.x[5]==6);
  assert(page.stream[3].event.x[1]==0xffffffef);
  assert(page.stream[3].event.x[2]==1024);
  assert(page.stream[3].event.x[3]==256);
  assert(page.stream[4].event.x[0]==10);
  wtStart(2,2,2);
  wtEnter(2,0,true);
  ncclShmem.aborted=1;
  wtGate(2048,2);
  wtStop(2);
  assert(dev.seq==8 && page.stream[7].event.x[0]==1);
  out.drain(0,page.stream,last);
  out.put(-1,"close",WtEvent{});
}
int main(){
  testModel();testStream();testProbe();
}
