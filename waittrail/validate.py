"""Strict end-to-end checks for a short run of examples/allreduce.cu."""
from collections import Counter
from .model import Work, ROUTES, STAGES, DATA, SPACE
from .stream import files, read_one


def validate_capture(directory, world, iterations, mode, local_size=None):
    """Require real rank streams, paired work boundaries and complete proxy stages.

    Unlike the online monitor, this acceptance check is intentionally strict.
    It is meant for the small, isolated smoke workload, not for partial captures.
    """
    if mode not in ("auto", "p2p", "socket", "mixed") or world < 2 or iterations < 1:
        raise ValueError("invalid capture expectations")
    paths = files(directory)
    if len(paths) != world:
        raise ValueError(f"expected {world} fresh rank files, got {len(paths)}")
    sources, channels, routes, stages = set(), {}, Counter(), Counter()
    cross_net, valid_count, total_count = 0, 0, 0
    for path in paths:
        current, calls, pending, wanted, finished = {}, set(), {}, Counter(), Counter()
        seq, src, closed = 0, None, False
        with path.open("rb") as stream:
            while True:
                e = read_one(stream, False)
                if e is None:
                    break
                seq += 1
                kind, k = e.kind, e.key
                if seq == 1:
                    src = e.source
                    if kind != "open" or src in sources:
                        raise ValueError(f"{path.name}: missing open or duplicate stream")
                    sources.add(src)
                if closed or e.seq != seq or e.source != src or e.world != world:
                    raise ValueError(f"{path.name}: broken rank stream at event {seq}")
                if kind == "gap":
                    raise ValueError(f"{path.name}: overrun, {e.x[0]} events lost")
                if kind == "begin":
                    w = Work.begin(e)
                    if k.ch in current or k in channels or 0 in w.routes:
                        raise ValueError(f"{k}: duplicate work or unsupported route {w.routes}")
                    calls.add(k.work)
                    current[k.ch] = (w, 0, 0)
                    for side, code in enumerate(w.routes):
                        routes[ROUTES[code]] += 1
                        if local_size and w.peers[side]//local_size != k.rank//local_size:
                            if code != 2:
                                raise ValueError(f"{k}: cross-node route was not NET")
                            cross_net += 1
                elif kind in ("bits", "end"):
                    if k.ch not in current or current[k.ch][0].key != k:
                        raise ValueError(f"{k}: no matching begin")
                    w, offset, valid = current[k.ch]
                    if e.action != offset:
                        raise ValueError(f"{k}: discontinuous segment at {e.action}, expected {offset}")
                    if kind == "bits":
                        n, mask, data, space = e.x
                        if (offset % 32 or not 1 <= n <= 32 or mask >> n or (data | space) & ~mask):
                            raise ValueError(f"{k}: invalid bitmap")
                        current[k.ch] = (w, offset+n, valid+bin(mask).count("1"))
                        continue
                    if e.x[0] or not valid or offset % w.cycle:
                        raise ValueError(f"{k}: aborted, empty or incomplete Ring work")
                    current.pop(k.ch)
                    valid_count += valid
                    total_count += offset
                    channels[k] = w, offset
                    steps = (offset//w.cycle)*(w.cycle-w.spc)*w.q
                    for side, code in enumerate(w.routes):
                        if code == 2:
                            wanted[k.ch, w.peers[side], side] += steps
                elif kind == "net":
                    ch, peer, stage, lo, hi, op, tick = e.x
                    side = SPACE if stage < 3 else DATA
                    token = ch, peer, side, lo, hi, op
                    if (ch != k.ch or stage >= 6 or lo >= hi or tick > e.ns or
                            stage % 3 != pending.get(token, 0)):
                        raise ValueError(f"{k}: missing or inconsistent proxy stage")
                    stages[STAGES[stage]] += 1
                    if stage % 3 == 2:
                        pending.pop(token)
                        finished[ch, peer, side] += hi-lo
                    else:
                        pending[token] = stage % 3 + 1
                elif kind == "close":
                    closed = True
        if not closed or current or pending:
            raise ValueError(f"{path.name}: missing close, end or final proxy stage")
        if wanted != finished:
            raise ValueError(f"{path.name}: proxy step coverage differs from the GPU plan")
        if len(calls) != iterations:
            raise ValueError(f"{path.name}: expected {iterations} calls, observed {len(calls)}")
    if len({comm for comm, _ in sources}) != 1 or {r for _, r in sources} != set(range(world)):
        raise ValueError("expected the same communicator and exactly one stream per rank")
    for k, (w, length) in channels.items():
        for side, peer in enumerate(w.peers):
            other = 1-side
            opposite = channels.get(k._replace(rank=peer))
            if not opposite:
                raise ValueError(f"{k}: missing peer work on rank {peer}")
            p, plen = opposite
            if (p.peers[other] != k.rank or p.routes[other] != w.routes[side]
                    or p.bases[other] != w.bases[side] or plen != length
                    or (p.spc, p.q, p.window) != (w.spc, w.q, w.window)):
                raise ValueError(f"{k}: peers disagree on queue identity, geometry or step")
    expected = {"p2p": {"P2P"}, "socket": {"NET"}, "mixed": {"P2P", "NET"}}
    if mode in expected and set(routes) != expected[mode]:
        raise ValueError(f"requested {mode} but observed {dict(routes)}")
    if local_size and world > local_size and not cross_net:
        raise ValueError("no cross-node NET activity found")
    return dict(ranks=world, calls_per_rank=iterations, work_channels=len(channels),
                transport_directions=dict(routes), proxy_stages=dict(stages),
                cross_node_directions=cross_net, valid_actions=valid_count,
                all_actions=total_count)
