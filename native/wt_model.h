#pragma once
// Shared by the CUDA probe, host observer and CPU conformance tests. No CUDA
// dependency here. Step counters are absolute and never reduced modulo slots.
#include <stdint.h>
#if defined(__CUDACC__)
#define WT_HD __host__ __device__ __forceinline__
#else
#define WT_HD inline
#endif

enum WtType { WT_BEGIN=1, WT_BITS, WT_SLOW, WT_END, WT_LIVE, WT_CLEAR, WT_NET_EVENT };
enum WtRoute { WT_UNKNOWN=0, WT_P2P=1, WT_NET=2 };
enum WtSlowPart { WT_CHECK=1, WT_LOCAL=2, WT_TOTAL=4 };
enum { WT_SLOTS=512, WT_NET_SLOTS=8192, WT_BUCKETS=256 };
struct WtEvent {
  uint64_t kind, work, action;
  uint64_t x[10];
};
struct alignas(16) WtSlot {
  uint64_t stamp;
  WtEvent event;
};
struct WtPage {
  WtSlot live[2];                // persistent last state, independent of history
  WtSlot stream[WT_SLOTS];       // one writer (worker zero) per GPU channel
};
struct WtNetPage {
  uint64_t written;
  WtSlot stream[WT_NET_SLOTS];   // one writer per proxy progress thread
};
struct WtSample {
  uint64_t e, g, action, bytes;
  uint32_t phase, misses, valid;
};
struct WtBaseline {
  uint64_t key, check, local, count;
};
struct WtLimits {
  uint64_t floorNs, hardNs;
  uint32_t factor, warmup;
};
struct WtDevice {
  uint64_t seq, version[2];
  WtBaseline bins[WT_BUCKETS];
};
// Scratch used only by Ring Simple AllReduce. Role lanes write obs[0/1]
// before the original worker barrier. Only worker zero updates the rest.
struct WtObserved { uint64_t goal; unsigned miss; };
struct WtTrack {
  WtObserved obs[2];
  uint64_t e, base[2];
  WtSample last;
  unsigned valid, data, space, count, route, spc, quantum;
};
struct WtConfig {
  WtPage* host;
  WtDevice* dev;
  WtLimits limits;
};

WT_HD unsigned wtPhase(unsigned action, unsigned ranks, unsigned spc) {
  unsigned op = (action / spc) % (2*ranks-1);
  if (!op) return 0;                     // send
  if (op < ranks-1) return 1;            // recv/reduce/send
  if (op == ranks-1) return 2;           // recv/reduce/copy/send
  return op == 2*ranks-2 ? 4 : 3;        // recv, or recv/copy/send
}
WT_HD unsigned wtDirs(unsigned phase) {
  return phase == 0 ? 2 : phase == 4 ? 1 : 3;
}
WT_HD uint64_t wtGoal(unsigned action, unsigned side, unsigned ranks,
                      unsigned spc, unsigned q, uint64_t base) {
  uint64_t cycle = (2*ranks-1)*spc;
  uint64_t within = action%cycle;
  uint64_t ordinal = (action/cycle)*(cycle-spc)+within-(side ? 0 : spc);
  return base+(ordinal+1)*q;
}
WT_HD uint64_t wtMax(uint64_t a, uint64_t b) { return a>b ? a : b; }
WT_HD uint64_t wtMean(uint64_t current, uint64_t sample, uint64_t count) {
  uint64_t den = count<31 ? count+1 : 32;
  return sample>=current ? current+(sample-current)/den : current-(current-sample)/den;
}
// A direct-mapped miss starts a new baseline. Never compare two different
// sizes/paths. A hard limit also works before the first healthy observation.
WT_HD unsigned wtDetect(WtBaseline* bins, const WtLimits& lim, uint64_t key,
                        uint64_t check, uint64_t local, uint64_t* refs) {
  unsigned i = unsigned((key*11400714819323198485ull)>>56);
  WtBaseline& b=bins[i];
  if (b.key!=key) b=WtBaseline{key,0,0,0};
  const bool trained = b.count>=lim.warmup;
  refs[0]=trained?b.check:0;
  refs[1]=trained?b.local:0;
  unsigned reason=0;
  uint64_t total=check+local;
  if (check>=lim.hardNs || (trained && check>wtMax(lim.floorNs,b.check*lim.factor))) reason|=WT_CHECK;
  if (local>=lim.hardNs || (trained && local>wtMax(lim.floorNs,b.local*lim.factor))) reason|=WT_LOCAL;
  if (total>=lim.hardNs || (trained && total>wtMax(lim.floorNs,(b.check+b.local)*lim.factor))) reason|=WT_TOTAL;
  if (!reason) {
    b.check=wtMean(b.check,check,b.count);
    b.local=wtMean(b.local,local,b.count);
    ++b.count;
  }
  return reason;
}
WT_HD void wtBit(WtTrack& t, unsigned action, unsigned misses) {
  const unsigned bit=1u<<(action&31);
  t.valid |= bit;
  if (misses&1) t.data |= bit;
  if (misses&2) t.space |= bit;
}
#undef WT_HD
