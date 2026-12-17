#pragma once
// Included after ncclShmem and NCCL's generic device helpers.
__device__ __forceinline__ uint64_t wtClock() {
#ifdef WT_HOST_TEST
  return wtTestClock();
#else
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  return t;
#endif
}
__device__ __forceinline__ WtDevice& wtDev() {
  return ncclShmem.comm.wt.dev[ncclShmem.channelId];
}
__device__ __forceinline__ WtPage& wtPage() {
  return ncclShmem.comm.wt.host[ncclShmem.channelId];
}
// A single producer per slot. The observer checks both sequence reads.
// Do not use a device-only atomic to synchronize with the CPU.
static __device__ __noinline__ void wtStore(volatile WtSlot* slot, uint64_t seq, const WtEvent& e) {
  slot->stamp=seq*2-1;
  __threadfence_system();
  slot->event.kind=e.kind;
  slot->event.work=e.work;
  slot->event.action=e.action;
  #ifdef __CUDACC__
  #pragma unroll
  #endif
  for (int i=0;i<10;++i) slot->event.x[i]=e.x[i];
  __threadfence_system();
  slot->stamp=seq*2;
}
__device__ __forceinline__ void wtEmit(const WtEvent& e) {
  uint64_t seq=++wtDev().seq;
  wtStore(&wtPage().stream[(seq-1)%WT_SLOTS], seq, e);
}
__device__ __forceinline__ void wtActive(bool clear, uint64_t w, unsigned k, int side,
                                         uint64_t goal, uint64_t seen, uint64_t heartbeat) {
  uint64_t seq=++wtDev().version[side];
  wtStore(&wtPage().live[side],seq,WtEvent{uint64_t(clear?WT_CLEAR:WT_LIVE),w,k,
           {unsigned(side),goal,seen,heartbeat}});
}
__device__ __forceinline__ void wtStart(uint64_t w, unsigned spc, unsigned q) {
  const ncclRing& ring=ncclShmem.channel.ring;
  ncclConnInfo& r=ncclShmem.channel.peers[ring.prev]->recv[0];
  ncclConnInfo& s=ncclShmem.channel.peers[ring.next]->send[0];
  WtTrack& t=ncclShmem.wt;
  // Role lanes may already be entering the first wait. Only worker zero
  // owns these fields. In particular, never clear another lane's obs here.
  t.valid=t.data=t.space=t.count=0;
  t.last.valid=0;
  t.spc=spc; t.quantum=q;
  t.base[0]=roundUp(r.step,spc*q);
  t.base[1]=roundUp(s.step,spc*q);
  t.route=r.wtRoute | (s.wtRoute<<2);
  wtEmit(WtEvent{WT_BEGIN,w,0,{unsigned(ring.prev),unsigned(ring.next),
    r.wtRoute,s.wtRoute,t.base[0],t.base[1],spc,q,NCCL_STEPS}});
}
__device__ __forceinline__ void wtFlush(uint64_t w) {
  WtTrack& t=ncclShmem.wt;
  if (!t.count) return;
  unsigned base=(t.count-1)&~31u;
  wtEmit(WtEvent{WT_BITS,w,base,{t.count-base,t.valid,t.data,t.space}});
  t.valid=t.data=t.space=0;
}
static __device__ __noinline__ void wtSlow(uint64_t w, const WtSample& prev, unsigned route,
                                      uint64_t nextE, unsigned nextPhase) {
  uint64_t ref[2];
  uint64_t key=(prev.bytes<<12) | (uint64_t(route)<<8) | (nextPhase<<4) | (prev.phase+1);
  uint64_t before=prev.g-prev.e, after=nextE-prev.g;
  unsigned reason=wtDetect(wtDev().bins,ncclShmem.comm.wt.limits,key,before,after,ref);
  if (reason)
    wtEmit(WtEvent{WT_SLOW,w,prev.action,{prev.bytes,prev.phase,prev.misses,before,after,
            reason,ref[0],ref[1]}});
}
__device__ __forceinline__ void wtEnter(uint64_t w, unsigned action, bool nonempty) {
  WtTrack& t=ncclShmem.wt;
  if (action && !(action&31)) wtFlush(w);
  t.count=action+1;
  if (!nonempty) { t.last.valid=0; return; }
  t.e=wtClock();
  // Finish the previous interval immediately: this wait might never finish.
  if (t.last.valid && action==t.last.action+1 && t.e>=t.last.g)
    wtSlow(w,t.last,t.route,t.e,wtPhase(action,ncclShmem.comm.nRanks,t.spc));
}
__device__ __forceinline__ void wtGate(unsigned bytes, unsigned dirs) {
  uint64_t g=wtClock();
  WtTrack& t=ncclShmem.wt;
  unsigned action=t.count-1, n=ncclShmem.comm.nRanks;
  unsigned phase=wtPhase(action,n,t.spc);
  bool valid=!ncclShmem.aborted && bytes && wtDirs(phase)==dirs;
  unsigned misses=0;
  #ifdef __CUDACC__
  #pragma unroll
  #endif
  for (unsigned side=0;side<2;side++) if (dirs&(1u<<side)) {
    valid &= (t.obs[side].goal==wtGoal(action,side,n,t.spc,t.quantum,t.base[side]));
    misses |= (t.obs[side].miss<<side);
  }
  if (!valid) { t.last.valid=0; return; }
  wtBit(t,action,misses);
  t.last=WtSample{t.e,g,action,bytes,phase,misses,1};
}
__device__ __forceinline__ void wtStop(uint64_t w) {
  if (!ncclShmem.aborted) wtFlush(w);
  wtEmit(WtEvent{WT_END,w,ncclShmem.wt.count,{unsigned(ncclShmem.aborted!=0)}});
}
