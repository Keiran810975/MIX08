#!/usr/bin/env python3
"""Check historical WaitTrail P100 audit CSVs, independent of GPU publication times.

This is an offline correctness test for the Ring index and bitmap decoder.
The monitor never consumes legacy 'P' records or tags them as live data.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from waittrail.model import Action, Event, Key, Work
from waittrail.engine import Engine


def check(directory, net=False):
    traces = sorted(directory.glob("trace.*.csv"))
    world = len(traces)
    if world < 2:
        raise ValueError("expected one CSV for each GPU")
    rings, edges = {}, set()
    for path in directory.glob("topo*.log"):
        text = path.read_text()
        for ch, order in re.findall(r"Channel (\d+)/\d+ : (\d+(?: +\d+)+) *$", text, re.M):
            ranks = list(map(int, order.split()))
            if sorted(ranks) != list(range(world)) or rings.setdefault(int(ch), ranks) != ranks:
                raise ValueError("inconsistent ring")
        for ch, r, nxt in re.findall(r"Channel (\d+)/0 : (\d+)\[\d+\] -> (\d+)\[\d+\] via P2P", text):
            edges.add((int(ch), int(r), int(nxt)))

    wait, posts, stages = defaultdict(dict), {}, []
    for f in traces:
        r = int(f.name.split(".")[1])
        with f.open() as stream:
            for row in csv.DictReader(stream):
                ch, side, w, i, step, flags, peer, tick = (
                    int(row[x]) for x in ("ch", "side", "work", "action", "step", "flags", "seen", "exit"))
                if row["event"] == "W":
                    wait[Key("audit", r, ch, w)][i, side] = step, flags
                elif row["event"] == "P":
                    posts[r, ch, side, step] = w, i
                elif row["event"] == "N" and net:
                    stages.append((tick, r, ch, peer, side, step, w))

    eng = Engine(history=1024, blocks=8192, requests=8192)
    seq = Counter()
    stats = Counter()

    def feed(key, kind, idx, fields):
        seq[key.rank] += 1
        t = seq[key.rank] + (stages[-1][0] if stages else 0)
        eng.feed(Event(key, world, seq[key.rank], t, kind, idx, 0, fields), t)

    stages.sort()
    for tick, r, ch, peer, stage, step, op in stages:
        feed(Key("audit", r, ch, 0), "net", 0, (ch, peer, stage, step-2, step, op, tick))

    for key, records in sorted(wait.items()):
        if net:
            if world != 2:
                raise ValueError("Socket trace checker expects the two-peer audit")
            prev = nxt = 1-key.rank
        else:
            ring = rings[key.ch]
            index = ring.index(key.rank)
            prev, nxt = ring[index-1], ring[(index+1) % world]
            if (key.ch, key.rank, nxt) not in edges:
                raise ValueError("missing P2P route")
        route = 2 if net else 1
        dummy = Work(key, world, (prev, nxt), (route, route), (0, 0), 2, 2, 8, 0)
        bases = [{step-dummy.goal(i, s) for (i, s), (step, _) in records.items() if s == h}
                 for h in (0, 1)]
        if any(len(b) != 1 for b in bases):
            raise ValueError("unexpected step discontinuity")
        feed(key, "begin", 0, (prev, nxt, route, route, *(b.pop() for b in bases), 2, 2, 8))
        count = 1+max(i for i, _ in records)
        for base in range(0, count, 32):
            size = min(32, count-base)
            valid, misses = 0, [0, 0]
            for b in range(size):
                a = base+b
                sides = [h for h in (0, 1) if dummy.dirs(a) & (1 << h)]
                if not all((a, h) in records and not records[a, h][1] & 8 for h in sides):
                    continue
                valid |= 1 << b
                for h in sides:
                    misses[h] |= (records[a, h][1] & 1) << b
            feed(key, "bits", base, (size, valid, *misses))
        feed(key, "end", count, (0,))

    # The two legacy role logs roll independently. A valid target may
    # survive even when the opposite half of its fused action is gone.
    per_role = {(k.rank,k.ch,side,v[0]):(k.work,a)
                for k,rec in wait.items() for (a,side),v in rec.items()}
    for key, records in wait.items():
        for (i, side), (step, flags) in records.items():
            if not flags & 1:
                continue
            stats["failed_checks"] += 1
            stats["space" if side else "data"] += 1
            action = Action(key, i)
            mask, _ = eng.db.observed(action, eng.stale)
            if mask is None or not mask & (1 << side):
                stats["incomplete_local_segment"] += 1
            edge = eng.db.lookup(action, side, eng.stale)
            stats[edge["status"]] += 1
            if not net:
                ident = (edge["peer"], key.ch, 1-side, edge["target"])
                endpoint = per_role.get(ident)
                if endpoint is not None:
                    stats["role_matches"] += 1
                    if posts:
                        if endpoint != posts[ident]:
                            raise ValueError("role match disagrees with held-out update")
                        stats["role_verified"] += 1
                else:
                    stats["outside_history"] += 1
                if edge["status"] == "peer_action":
                    if endpoint != (edge["next_work"], edge["next_action"]):
                        raise ValueError("bitmap decoding selected an unrelated action")
                    if mask is not None:
                        stats["both_actions_complete"] += 1
                elif endpoint is not None:
                    stats["partial_peer_action"] += 1
            if edge["status"] == "peer_action" and posts:
                other = posts[edge["peer"], key.ch, 1-side, edge["target"]]
                if other != (edge["next_work"], edge["next_action"]):
                    raise ValueError("step inversion disagrees with held-out GPU records")
                stats["checked_with_held_out_posts"] += 1
    return dict(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--socket", action="store_true")
    args = p.parse_args()
    print(json.dumps(check(args.directory, args.socket), indent=2))
