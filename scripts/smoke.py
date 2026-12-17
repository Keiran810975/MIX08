#!/usr/bin/env python3
"""Run the instrumented example locally or once per node, with bounded cleanup."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from waittrail.validate import validate_capture


def options(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", type=int, default=2, help="GPUs per node")
    p.add_argument("--nodes", type=int, default=1)
    p.add_argument("--node-rank", type=int, default=0, help="zero based")
    p.add_argument("--run-dir", type=Path, help="fresh shared directory for this invocation")
    p.add_argument("--mode", choices=["auto", "p2p", "socket", "mixed"], default="auto")
    p.add_argument("--iterations", type=int, default=12)
    p.add_argument("--mib", type=int, default=16)
    p.add_argument("--delay-rank", type=int, default=0)
    p.add_argument("--delay-ms", type=int, default=0)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--hang-ms", type=int, default=1000)
    p.add_argument("--require-hang", action="store_true")
    p.add_argument("--require-slow", action="store_true")
    a = p.parse_args(argv)
    a.world = a.nodes*a.gpus
    if (min(a.nodes, a.gpus, a.iterations, a.mib, a.timeout, a.hang_ms) < 1 or
            not 2 <= a.world <= 256 or not 0 <= a.delay_rank < a.world or
            not 0 <= a.node_rank < a.nodes or not 0 <= a.delay_ms <= 30000 or
            a.mib > 4096 or a.iterations > 1000000):
        p.error("invalid ranks, message size, iteration count or time")
    if a.nodes > 1 and (not a.run_dir or a.mode in ("socket", "p2p")):
        p.error("multiple nodes require --run-dir and mode auto or mixed")
    if a.mode == "mixed" and (a.nodes < 2 or a.gpus < 2):
        p.error("mixed mode needs multiple nodes and at least two GPUs per node")
    return a


def setup(a, end):
    directory = a.run_dir
    if directory is None:
        (ROOT/"runs").mkdir(exist_ok=True)
        directory = Path(tempfile.mkdtemp(dir=ROOT/"runs", prefix="check-"))
    else:
        directory = directory.resolve()
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    launch = directory/"launch.json"
    config = {name: getattr(a, name) for name in
              ("mode", "nodes", "gpus", "iterations", "mib", "delay_rank", "delay_ms")}
    if a.node_rank == 0:
        if any(directory.iterdir()):
            raise ValueError("choose a new, empty --run-dir for every invocation")
        with (directory/"launch.tmp").open("x") as f:
            json.dump(config, f)
        (directory/"launch.tmp").rename(launch)
    else:
        while not launch.exists():
            if time.monotonic() > end:
                raise TimeoutError("waiting for launch.json from node zero")
            time.sleep(.1)
        if json.loads(launch.read_text()) != config or (directory/"finished.json").exists():
            raise ValueError("mismatched launch settings or stale run directory")
    (directory/f"node-{a.node_rank}.started").touch(exist_ok=False)
    return directory


def env_for(a, directory):
    env = dict(os.environ)
    env.update(WT_DIR=str(directory), NCCL_ALGO="Ring", NCCL_PROTO="Simple",
               NCCL_PXN_DISABLE="1", NCCL_NET_SHARED_BUFFERS="0", NCCL_SHM_DISABLE="1",
               NCCL_P2P_USE_CUDA_MEMCPY="0", NCCL_P2P_DISABLE="0",
               LD_LIBRARY_PATH=str(ROOT/"build/current/lib")+(
                   ":"+env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""))
    if a.mode == "socket":
        # Exercise NET with no fabric credentials or hardware assumptions.
        env.update(NCCL_P2P_DISABLE="1", NCCL_NET="Socket", NCCL_SOCKET_IFNAME="=lo")
    return env


def commands(a, directory, exe):
    env = env_for(a, directory)
    base = [str(exe), "--iterations", str(a.iterations), "--mib", str(a.mib),
            "--delay-ms", str(a.delay_ms), "--delay-rank", str(a.delay_rank)]
    if a.nodes == 1:
        yield base + ["--gpus", str(a.gpus)], env
        return
    ids = (env["CUDA_VISIBLE_DEVICES"].split(",") if "CUDA_VISIBLE_DEVICES" in env
           else [str(i) for i in range(a.gpus)])
    if len(ids) < a.gpus or len(set(ids[:a.gpus])) != a.gpus or not all(ids[:a.gpus]):
        raise ValueError("insufficient distinct visible devices")
    for local in range(a.gpus):
        rank = a.node_rank*a.gpus + local
        yield base + ["--world", str(a.world), "--rank", str(rank),
                      "--id-file", str(directory/"nccl.id")], dict(env, CUDA_VISIBLE_DEVICES=ids[local])


def execute(a, exe):
    end = time.monotonic()+a.timeout
    directory = setup(a, end)
    print(f"Run directory: {directory}", flush=True)
    processes, workers, observer = [], [], None
    reports = directory/"reports.jsonl"
    try:
        if a.node_rank == 0:
            cmd = [sys.executable, "-B", "-m", "waittrail", "monitor", str(directory),
                   "--hang-ms", str(a.hang_ms), "--timeout", str(a.timeout),
                   "--until-closed", str(a.world)]
            with reports.open("x") as output:
                observer = subprocess.Popen(cmd, cwd=ROOT, stdout=output)
                processes.append(observer)
        for cmd, env in commands(a, directory, exe):
            child = subprocess.Popen(cmd, env=env)
            processes.append(child)
            workers.append(child)
        while True:
            if time.monotonic() >= end:
                raise TimeoutError("job deadline reached, see the captured rank streams")
            for p in processes:
                if p.poll() not in (None, 0):
                    raise RuntimeError(f"{p.args[0]} exited with status {p.returncode}")
            if all(p.returncode == 0 for p in workers):
                if not observer:
                    print("Local GPU checks passed. Node zero validates the complete run.")
                    return
                if not list(directory.glob("wt-*.ndjson")):
                    raise ValueError("no rank streams, check that the patched NCCL library was loaded")
                if observer.returncode == 0:
                    break
            time.sleep(.03)
        result = validate_capture(directory, a.world, a.iterations, a.mode, a.gpus)
        with reports.open() as f:
            notices = Counter(json.loads(line)["category"] for line in f)
        if notices["gap"] or notices["aborted"] or notices["unknown"]:
            raise ValueError(f"incomplete observation: {dict(notices)}")
        for category in ("hang", "slow"):
            if getattr(a, "require_"+category) and not notices[category]:
                raise ValueError(f"no {category} alert observed in this run")
        result["alerts"] = dict(notices)
        with (directory/"finished.json").open("x") as f:
            json.dump(result, f, indent=2)
        print("PASS", json.dumps(result), flush=True)
        return result
    finally:
        # Only children launched above. No signals to independent ranks or jobs.
        for p in processes:
            if p.poll() is None:
                p.terminate()
        for p in processes:
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


if __name__ == "__main__":
    try:
        args = options(None)
        binary = ROOT/"build/current/bin/allreduce"
        if not binary.is_file():
            raise ValueError("run bash scripts/build.sh first")
        os.umask(0o077)
        execute(args, binary)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"smoke: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
