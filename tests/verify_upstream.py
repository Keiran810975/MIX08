"""Compile the actual patched waitPeer polling block with a controlled load.

Only used with a verified, external NCCL checkout. Nothing is written there.
This exercises the upstream comparison and the real checkAbort checkpoint.
"""
import os
from pathlib import Path
import re
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from native.prepare import prepare


def check(upstream, dest):
    src = dest/"nccl"
    prepare(upstream, src)
    simple = (src/"src/device/prims_simple.h").read_text()
    prim = (src/"src/device/primitives.h").read_text()
    macro = re.search(r"^#define NCCL_SPINS_BEFORE_CHECK_ABORT .*", prim, re.M).group()
    start = prim.index("__device__ inline int checkAbort(")
    abort = prim[start:prim.index("\n}", start)+2]
    ref = "    const bool isSendNotRecv = (Send && Recv)"
    start = simple.index(ref, simple.index("void waitPeer("))
    poll = simple[start:simple.index("\n    if (flags & (Recv*RoleWaitRecv | Send*RoleWaitSend))", start)]
    assert "wtActive(true" in poll and "loadStepValue(connStepPtr)" in poll
    assert "wt" not in simple.split("void postPeer(", 1)[1].split("\n  }", 1)[0]
    net = (src/"src/transport/net.cc").read_text()
    for i in range(6):
        assert net.count(f"WT_NET_PUSH({i},") == 1
    code = r"""
#include <cassert>
#include <stdint.h>
#include "wt_model.h"
#define __device__
#define NCCL_STEPS 8
int flag;
struct TestShmem {
  WtTrack wt{};
  int aborted=0;
  struct { int* abortFlag=&flag; } comm;
} ncclShmem;
unsigned loads, targetLoads, live, clear;
uint64_t first, last;
uint64_t loadStepValue(uint64_t*) { return ++loads>=targetLoads ? last : first; }
void wtActive(bool end, unsigned work, unsigned action, bool side, uint64_t goal, uint64_t seen, unsigned n){
  assert(work==7 && action==8 && goal==18);
  if(end) ++clear;
  else { assert(seen==first && n==++live && seen<(side?10u:18u)); }
}
""" + macro + "\n" + abort + r"""
template<int Recv,int Send>
void test(unsigned side, unsigned rounds, bool cancel=false, bool enabled=true) {
  enum { RoleWaitSend=1,RoleWaitRecv=2,Aborted=4,StepPerSlice=2 };
  int flags=side?RoleWaitSend:RoleWaitRecv;
  uint64_t step=16, wtWork=enabled?7:0, wtAction=9;
  uint64_t* connStepPtr=nullptr;
  loads=live=clear=0;
  targetLoads=rounds;
  first=side?8:16;
  last=side?10:18;
  uint64_t connStepCache=rounds?first:last;
  flag=cancel;
  ncclShmem.aborted=0;
  ncclShmem.wt.obs[side]={0,0};
""" + poll + r"""
  if(cancel) {
    assert(ncclShmem.aborted && loads==NCCL_SPINS_BEFORE_CHECK_ABORT);
    return;
  }
  assert(loads==rounds);
  if(!enabled) {
    assert(!live && !clear && !ncclShmem.wt.obs[side].goal);
    return;
  }
  assert(ncclShmem.wt.obs[side].goal==18);
  assert(ncclShmem.wt.obs[side].miss==(rounds>1));
  assert(live==(rounds? (rounds-1)/NCCL_SPINS_BEFORE_CHECK_ABORT:0));
  assert(clear==(live>0));
}
int main(){
  unsigned cases[]={0,1,2,9999,10000,10001,20000,20001};
  for(unsigned n:cases) {
    test<0,1>(1,n); test<1,0>(0,n);
    test<1,1>(1,n); test<1,1>(0,n);
  }
  test<1,1>(1,30000,true);
  test<1,1>(0,30000,false,false);
}
"""
    target = dest/"poll.cpp"
    target.write_text(code)
    exe = dest/"poll"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                    "-I", str(src/"src/include"), str(target), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
    print("PASS: 34 controlled cases in the patched NCCL waitPeer loop, including abort and disabled probes")


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))
