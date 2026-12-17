#!/usr/bin/env python3
"""Test child for process supervision only. Never part of the real launcher."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from waittrail.model import Event, Key


def emit(path, world, rank, iterations, mode, broken="", interactive=False):
    def route(peer):
        return 2 if mode == "socket" or (mode == "mixed" and rank//2 != peer//2) else 1

    seq = 0
    key = Key("f00d", rank, 0, 0)
    prev, nxt = (rank-1) % world, (rank+1) % world
    with (path/f"wt-test-r{rank}.ndjson").open("x") as f:
        def put(kind, x=(), a=0):
            nonlocal seq
            seq += 1
            k = key
            if kind in ("open", "close"):
                k = key._replace(ch=-1, work=0)
            if kind == "net":
                k = key._replace(work=0)
            e = Event(k, world, seq, seq*1000, kind, a, 0, x)
            row = json.dumps(e.record())+"\n"
            if kind == "open" and interactive:
                f.write(row[:19])
                f.flush()
                time.sleep(.05)
                row = row[19:]
            f.write(row)
        put("open", (30000, 1000000, 5, 8, 500))
        for work in range(1, iterations+1):
            key = key._replace(work=work)
            length = (2*world-1)*2
            steps = (length-2)*2
            base = (work-1)*steps
            put("begin", (prev, nxt, route(prev), route(nxt),
                          base+4*int(broken=="peer"), base, 2, 2, 8))
            if broken == "overflow":
                put("gap", (12,))
            for peer, first in ((prev, 3), (nxt, 0)):
                if route(peer) != 2 or broken == "no_net":
                    continue
                for low in range(base, base+steps, 2):
                    for stage in range(first, first+3):
                        if broken == "stage" and stage == first+1:
                            continue
                        put("net", (0, peer, stage, low, low+2, work, seq*1000))
            if broken != "missing":
                put("bits", (length, 0 if broken=="empty" else (1 << length)-1, 0, 0))
            put("end", (0,), length)
        if broken != "truncated":
            put("close")


if __name__ == "__main__":
    if os.environ.get("WT_TEST_LAUNCH") != "yes":
        raise SystemExit("test use only")
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, default=-1)
    p.add_argument("--world", type=int)
    p.add_argument("--gpus", type=int)
    p.add_argument("--iterations", type=int)
    a, _ = p.parse_known_args()
    assert os.environ["NCCL_PROTO"] == "Simple" and os.environ["NCCL_ALGO"] == "Ring"
    if a.rank < 0:
        mode = "socket" if os.getenv("NCCL_NET") == "Socket" else "p2p"
        for r in range(a.gpus):
            emit(Path(os.environ["WT_DIR"]), a.gpus, r, a.iterations, mode, interactive=True)
    else:
        assert os.environ["CUDA_VISIBLE_DEVICES"] == str(a.rank % 2 + 4)
        emit(Path(os.environ["WT_DIR"]), a.world, a.rank, a.iterations, "mixed", interactive=True)
