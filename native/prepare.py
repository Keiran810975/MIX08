"""Instrument a fresh, verified copy. Never edit the caller's NCCL sources."""
import argparse
import hashlib
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent


def prepare(upstream, dest):
    if dest.exists() or upstream.resolve() in dest.resolve().parents:
        raise ValueError("Destination must be new and outside the source tree")
    for line in (HERE / "upstream.sha256").read_text().splitlines():
        digest, name = line.split()
        if hashlib.sha256((upstream / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Expected unmodified NCCL v2.28.7-1: {name}")
    shutil.copytree(upstream, dest, ignore=shutil.ignore_patterns(".git", "build", "__pycache__"))
    src = dest / "src"
    for file in HERE.glob("wt_*.h"):
        shutil.copy2(file, src / "include" / file.name)

    def edit(file, needle, change, where="after"):
        p = src / file
        data = p.read_text()
        if data.count(needle) != 1:
            raise ValueError(f"Ambiguous NCCL hook in {file}: {needle}")
        s = {"after": needle+change, "before": change+needle, "replace": change}[where]
        p.write_text(data.replace(needle, s))

    dev = "include/device.h"
    edit(dev, "#define NCCL_STEPS 8\n", '#include "wt_model.h"\n')
    edit(dev, "  int stepSize;       // Step size for the SIMPLE buffer\n", "  uint32_t wtRoute;\n")
    edit(dev, "struct alignas(16) ncclDevWorkColl {\n", "  uint64_t wtId;\n")
    edit(dev, "struct ncclKernelComm {\n", "  WtConfig wt;\n")
    edit("include/comm.h", "  uint64_t startMagic;\n", "  struct WtHost* wtHost;\n  uint64_t wtSeq;\n")
    edit("include/proxy.h", "struct ncclProxyState {\n", "  struct WtNetPage* wtNet;\n")
    edit("init.cc", '#include "env.h"\n', '#include "wt_host.h"\n')
    edit("init.cc", "  tmpCommAndChans.comm.rank = comm->rank;\n",
         "  NCCLCHECKGOTO(wtInit(comm,&tmpCommAndChans.comm,deviceStream),ret,fail);\n")
    edit("init.cc", "  if (comm->memPool) CUDACHECK(cudaMemPoolDestroy(comm->memPool));",
         "  wtFinish(comm);\n", "before")
    edit("enqueue.cc", "      devWork->cbd.countLo = countLo;\n", """
      if (comm->wtHost && !plan->persistent && task->func==ncclFuncAllReduce &&
          task->algorithm==NCCL_ALGO_RING && task->protocol==NCCL_PROTO_SIMPLE &&
          !devWork->regUsed && !devWork->netRegUsed)
        devWork->wtId=++comm->wtSeq;
""")
    # Classify the actual transport. Host location alone cannot tell P2P
    # from SHM or NET. Disable a CUDA-copy-engine relay or remote PXN proxy.
    for direction in ("send", "recv"):
        edit("transport/p2p.cc", f"  {direction}->transportResources = resources;\n",
             f"  {direction}->conn.wtRoute=(!useMemcpy && myInfo->hostHash==peerInfo->hostHash) ? WT_P2P : WT_UNKNOWN;\n")
    net = "transport/net.cc"
    edit(net, "  NCCLCHECK(ncclProxyConnect(comm, TRANSPORT_NET, 1, proxyRank, &send->proxyConn));\n",
         "  send->conn.wtRoute=(!req.shared && proxyRank==myInfo->rank) ? WT_NET : WT_UNKNOWN;\n")
    edit(net, "  NCCLCHECK(ncclProxyConnect(comm, TRANSPORT_NET, 0, myInfo->rank, &recv->proxyConn));\n",
         "  recv->conn.wtRoute=!req.shared ? WT_NET : WT_UNKNOWN;\n")
    edit(net, '#include "register_inline.h"\n', '#include "wt_net.h"\n')
    for stage, (anchor, field) in enumerate([
        ("sub->transmitted += args->sliceSteps;\n              ncclProfilerRecordProxyStepEventState(s, args, transmittedStepId, ncclProfilerProxyStepSendWait);", "transmitted"),
        ("sub->done += args->sliceSteps;\n          ncclProfilerStopProxyStepEvent(s, args, doneStepId);", "done"),
        ("*sendHead = sub->base + sub->done;\n            if (resources->gdcSync) wc_store_fence(); // Flush out WC write", "done"),
        ("sub->posted += args->sliceSteps;\n            ncclProfilerRecordProxyStepEventState(s+i, args, postedStepId, ncclProfilerProxyStepRecvWait);", "posted"),
        ("sub->received += args->sliceSteps;", "received"),
        ("*recvTail = sub->base + sub->transmitted;\n              if (resources->gdcSync) wc_store_fence(); // Flush out WC write", "transmitted"),
    ]):
        edit(net, anchor, f"\n            WT_NET_PUSH({stage},sub->{field});")

    edit("device/common.h", "struct ncclShmemData {\n", "  WtTrack wt;\n")
    edit("device/all_reduce.h", "    runRing<T, RedOp, Proto>(tid, nthreads, work);", """
    if (tid==0 && work->wtId)
      wtStart(work->wtId, ALLREDUCE_CHUNKSTEPS/ALLREDUCE_SLICESTEPS, ALLREDUCE_SLICESTEPS);
    runRing<T, RedOp, Proto>(tid, nthreads, work);
    if (tid==0 && work->wtId) wtStop(work->wtId);""", "replace")
    sim = "device/prims_simple.h"
    edit(sim, "#include <cassert>\n", '#include "wt_device.h"\n')
    edit(sim, "  uint64_t accSize;\n", "  uint64_t wtWork=0;\n  unsigned wtAction=0;\n")
    edit(sim, "    int peer = -1;\n    flags = 0;", """
    if (!P2p && MaxRecv==1 && MaxSend==1 && collWork) wtWork=collWork->wtId;""")
    edit(sim, "void waitPeer(intptr_t srcIx, intptr_t dstIx, int offset, int nelts) {\n", """
    if (wtWork) {
      if (tid==0) wtEnter(wtWork,wtAction,nelts>0);
      ++wtAction; // includes protocol padding, shared numbering for send/recv
    }
""")
    # Preserve the original load, cache, comparison and abort path.
    edit(sim, "      int spins = 0;\n      while (connStepCache + (isSendNotRecv ? NCCL_STEPS : 0) < step + StepPerSlice) {",
         "      unsigned ticks = 0;\n", "before")
    edit(sim, "        if (checkAbort(flags, Aborted, spins)) break;\n        //if (spins == 0)",
         """        if (checkAbort(flags, Aborted, spins)) break;
        if (wtWork && spins==0 && connStepCache+(isSendNotRecv?NCCL_STEPS:0)<step+StepPerSlice) {
          wtActive(false,wtWork,wtAction-1,isSendNotRecv,step+StepPerSlice,connStepCache,++ticks);
        }
        //if (spins == 0)""", "replace")
    edit(sim, "\n    }\n\n    if (flags & (Recv*RoleWaitRecv | Send*RoleWaitSend)) {", """
      if (wtWork) {
        if (ticks) wtActive(true,wtWork,wtAction-1,isSendNotRecv,step+StepPerSlice,connStepCache,ticks);
        // checkAbort resets spins at its periodic checkpoint. A successful
        // last load exactly at the checkpoint has spins==0 and is a miss.
        bool missed=ticks || spins>1 || (spins==0 && wtRefreshed);
        ncclShmem.wt.obs[isSendNotRecv]=WtObserved{step+StepPerSlice,unsigned(missed)};
      }""", "before")
    edit(sim, "      unsigned ticks = 0;", "\n      bool wtRefreshed=false;")
    edit(sim, "        connStepCache = loadStepValue(connStepPtr);\n        if (checkAbort(flags, Aborted, spins)) break;",
         "        wtRefreshed=true;\n", "before")
    edit(sim, "        subBarrier();\n        /* if user abort",
         """        subBarrier();
        if (tid==0 && wtWork) wtGate(unsigned(sliceSize*sizeof(T)),Recv+2*Send);
        /* if user abort""", "replace")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.upstream, args.destination)
