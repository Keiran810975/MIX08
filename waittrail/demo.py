"""Deterministic protocol fixtures. No data from a running GPU is synthesized by the monitor."""
from pathlib import Path
import json
from .model import Event, Key


def write_demo(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    # R0 -> R1 P2P; R1 -> R2 NET. The other two ranks have no
    # observations in this excerpt. All actions in the wire format are zero based.
    for r in range(2):
        key = Key("deca", r, 0, 1)
        rows = []

        def put(ms, kind, a=0, x=(), version=0):
            k = key
            if kind in ("pulse", "open", "close"):
                k = k._replace(ch=-1, work=0)
            if kind == "net":
                k = k._replace(work=0)
            ev = Event(k, 4, len(rows)+1, ms*1_000_000, kind, a, version, tuple(x))
            rows.append(json.dumps(ev.record(), separators=(",", ":"))+"\n")

        put(0, "open", x=(30000, 1000000, 5, 8, 500))
        put(1, "begin", x=(((r-1)%4), r+1, 2 if r == 0 else 1, 2 if r == 1 else 1, 0, 0, 2, 2, 8))
        a, goal, seen = (8,18,8) if r == 0 else (6,14,4)
        if r:
            put(2, "net", x=(0,2,0,4,6,23,1500000))
        for i in range(13):
            put(5+100*i, "live", a, (1,goal,seen,100+i), i+1)
        if r:
            put(1250, "net", x=(0,2,1,4,6,23,1249800000))
            put(1251, "net", x=(0,2,2,4,6,23,1250900000))
        put(1260, "clear", a, (1,goal,goal-8,112), 14)
        put(1261, "slow", a, (32768,2 if r else 3,2,1255000000,3500,5,700,3100))
        if not r:
            put(1262, "slow", 10, (32768,3,1,1000,180000,6,800,4000))
        put(1263, "bits", 0, (14,0x3fff,0 if r else 1<<10,1<<a))
        put(1264, "end", 14, (0,))
        put(1265, "close")
        with (path/f"wt-demo-r{r}.ndjson").open("x") as f:
            f.writelines(rows)
