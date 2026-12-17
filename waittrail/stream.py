"""Tail one file per communicator/rank. Only complete newline records count."""
from contextlib import ExitStack
from pathlib import Path
import heapq
import time
from .model import Event

MAX_LINE = 8192


def read_one(f, follow):
    pos = f.tell()
    line = f.readline(MAX_LINE+1)
    if not line:
        return None
    if len(line) > MAX_LINE:
        raise ValueError(f"{f.name}:{pos}: oversized record")
    if not line.endswith(b"\n"):
        if follow:
            f.seek(pos)
            return None
        raise ValueError(f"{f.name}:{pos}: incomplete final event")
    try:
        return Event.parse(line)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{f.name}:{pos}: {exc}") from exc


def files(path):
    p = Path(path)
    if p.is_file():
        return [p]
    if not p.is_dir():
        raise ValueError(f"missing input directory: {p}")
    return sorted(p.glob("wt-*.ndjson"))


def replay(path, engine):
    """Interleave streams by elapsed time for delivery only, never for attribution."""
    paths = files(path)
    if not paths:
        raise ValueError("no wt-*.ndjson files")
    with ExitStack() as stack:
        heap = []
        for i, p in enumerate(paths):
            stream = stack.enter_context(p.open("rb"))
            e = read_one(stream, False)
            if e:
                heapq.heappush(heap, (0, i, e.ns, e, stream))
        if not heap:
            raise ValueError("empty event stream")
        while heap:
            elapsed, i, first, e, f = heapq.heappop(heap)
            engine.feed(e, elapsed)
            engine.tick(elapsed, check_observer=False)
            yield from engine.drain()
            e = read_one(f, False)
            if e:
                heapq.heappush(heap, (e.ns-first, i, first, e, f))
        engine.tick(0, final=True)
        yield from engine.drain()


def monitor(path, engine, until_closed=0, poll_ms=10, timeout=0):
    if poll_ms <= 0 or timeout < 0 or until_closed < 0:
        raise ValueError("invalid monitor configuration")
    start = time.monotonic()
    with ExitStack() as stack:
        readers = {}
        while True:
            for p in files(path):
                if p not in readers:
                    readers[p] = stack.enter_context(p.open("rb"))
            backlog = False
            for f in readers.values():
                for _ in range(1024):
                    e = read_one(f, True)
                    if not e:
                        break
                    engine.feed(e, time.monotonic_ns())
                else:
                    backlog = True
            engine.tick(time.monotonic_ns())
            yield from engine.drain()
            if until_closed and len(engine.closed) >= until_closed and not backlog:
                engine.tick(0, final=True)
                yield from engine.drain()
                return
            if timeout and time.monotonic()-start >= timeout:
                engine.tick(0, final=True)
                yield from engine.drain()
                if until_closed and len(engine.closed) < until_closed:
                    raise TimeoutError("timeout before all requested observers closed")
                return
            if not backlog:
                time.sleep(poll_ms/1000)
