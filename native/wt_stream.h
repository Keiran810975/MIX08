#pragma once
#include "wt_model.h"
#include <time.h>
#include <stdio.h>
#include <inttypes.h>
#include <atomic>

static inline uint64_t wtMonoNs() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return uint64_t(ts.tv_sec)*1000000000ULL+ts.tv_nsec;
}

// Producer for proxy events. Only the progress thread writes this queue.
static inline void wtWriteCPU(WtSlot& slot, uint64_t seq, const WtEvent& e) {
  __atomic_store_n(&slot.stamp,seq*2-1,__ATOMIC_SEQ_CST);
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  __atomic_store_n(&slot.event.kind,e.kind,__ATOMIC_RELAXED);
  __atomic_store_n(&slot.event.work,e.work,__ATOMIC_RELAXED);
  __atomic_store_n(&slot.event.action,e.action,__ATOMIC_RELAXED);
  for (int i=0;i<10;++i) __atomic_store_n(&slot.event.x[i],e.x[i],__ATOMIC_RELAXED);
  __atomic_store_n(&slot.stamp,seq*2,__ATOMIC_RELEASE);
}

static inline uint64_t wtReadSlot(const WtSlot& slot, uint64_t last, WtEvent& e) {
  uint64_t stamp=__atomic_load_n(&slot.stamp,__ATOMIC_ACQUIRE);
  if ((stamp&1) || stamp/2<=last) return 0;
  e.kind=__atomic_load_n(&slot.event.kind,__ATOMIC_RELAXED);
  e.work=__atomic_load_n(&slot.event.work,__ATOMIC_RELAXED);
  e.action=__atomic_load_n(&slot.event.action,__ATOMIC_RELAXED);
  for (int i=0;i<10;++i) e.x[i]=__atomic_load_n(&slot.event.x[i],__ATOMIC_RELAXED);
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  return stamp==__atomic_load_n(&slot.stamp,__ATOMIC_ACQUIRE) ? stamp/2 : 0;
}

struct WtOutput {
  FILE* file;
  uint64_t hash;
  int rank, world;
  uint64_t serial;
  void put(int ch, const char* name, const WtEvent& e, uint64_t version=0) {
    // All string fields are constants. A single writer owns each file.
    fprintf(file,"{\"v\":1,\"comm\":\"%016" PRIx64 "\",\"rank\":%d,\"world\":%d,"
            "\"seq\":%" PRIu64 ",\"ns\":%" PRIu64 ",\"ch\":%d,\"type\":\"%s\","
            "\"work\":%" PRIu64 ",\"action\":%" PRIu64 ",\"version\":%" PRIu64
            ",\"x\":[%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
            ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]}\n",
            hash,rank,world,++serial,wtMonoNs(),ch,name,e.work,e.action,version,
            e.x[0],e.x[1],e.x[2],e.x[3],e.x[4],e.x[5],e.x[6],e.x[7],e.x[8],e.x[9]);
  }
  void event(int channel, const WtEvent& e, uint64_t version) {
    static const char* const names[]={"invalid","begin","bits","slow","end","live","clear","net"};
    if (e.kind==WT_NET_EVENT) channel=int(e.x[0]);
    put(channel, e.kind<=WT_NET_EVENT?names[e.kind]:"invalid",e,version);
  }
  template <unsigned N>
  void drain(int channel, WtSlot (&slots)[N], uint64_t& last) {
    // A final drain after the producer stops must account for up to N
    // overwritten positions AND N intact events. Bound the total work
    // so a continuously busy channel cannot starve the live slots.
    for (unsigned n=0;n<2*N;++n) {
      WtEvent e;
      uint64_t seq=wtReadSlot(slots[last%N],last,e);
      if (!seq) break;
      if (seq!=last+1) {
        // The slot we expected was overwritten. Resume at the oldest
        // potentially intact sequence, never fill a gap with zero bits.
        uint64_t old=last;
        last=seq>N?seq-N:last+1;
        if (last<=old) last=old+1;
        put(channel,"gap",WtEvent{0,0,0,{last-old}});
        continue;
      }
      event(channel,e,seq);
      last=seq;
    }
  }
};
