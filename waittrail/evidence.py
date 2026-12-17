"""Bounded, per-connection evidence. No timestamp matching across devices."""
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from .model import Action, DATA, SPACE, DIRECTIONS, PHASES, ROUTES, STAGES, Work


@dataclass
class Active:
    action: Action
    side: int
    goal: int
    seen: int
    version: int
    beat: int
    since: int
    last: int
    reported: bool = False
    stale: bool = False


@dataclass
class Request:
    op: int
    low: int
    high: int
    peer: int
    side: int
    times: dict = field(default_factory=dict)

    def describe(self, step):
        base = 0 if self.side == SPACE else 3
        last = max(self.times)
        result = dict(status="proxy", op=self.op, range=[self.low, self.high],
                      stage=STAGES[last], target=step,
                      stages_ns={STAGES[i]: t for i, t in self.times.items()})
        result["elapsed_ns"] = {
            STAGES[i]+"_to_"+STAGES[i+1]: self.times[i+1]-self.times[i]
            for i in (base, base+1) if i in self.times and i+1 in self.times
        }
        result["stage_complete"] = last == base+2
        return result


class Evidence:
    def __init__(self, history=128, blocks=1024, requests=2048):
        if min(history, blocks, requests) <= 0:
            raise ValueError("retention must be positive")
        self.history, self.capacity, self.request_limit = history, blocks, requests
        self.works = defaultdict(OrderedDict)
        self.bits = defaultdict(OrderedDict)
        self.details = defaultdict(OrderedDict)
        self.net = defaultdict(OrderedDict)
        self.active = {}         # (comm, rank, channel, side) -> Active
        self.versions = {}
        self.current = {}
        self.clock = {}
        self.silent = set()

    @staticmethod
    def lane(key):
        return key.comm, key.rank, key.ch

    def get(self, key):
        return self.works.get(self.lane(key), {}).get(key.work)

    def begin(self, e):
        w, lane = Work.begin(e), self.lane(e.key)
        entries = self.works[lane]
        if entries and e.key.work <= next(reversed(entries)):
            raise ValueError("nonmonotone work ID within a channel")
        if lane in self.current:
            # An end was lost. Never re-use its still-active state.
            self.invalidate(lane)
        entries[e.key.work] = w
        self.current[lane] = w
        while len(entries) > self.history:
            entries.popitem(last=False)

    def invalidate(self, lane):
        w = self.current.pop(lane, None)
        if w:
            w.aborted = True
        for side in (DATA, SPACE):
            self.active.pop((*lane, side), None)

    def drop(self, source, ch=None, net_only=False):
        for lane in list(self.current):
            if lane[:2] == source and (ch is None or ch == lane[2]) and not net_only:
                self.invalidate(lane)
        if ch is None:
            for lane in list(self.net):
                if lane[:2] == source:
                    del self.net[lane]

    def add_bits(self, e, w):
        n, valid, data, space = e.x
        if (e.action % 32 or not 1 <= n <= 32 or valid >> n or (data | space) & ~valid):
            raise ValueError("inconsistent segment")
        for i in range(n):
            m = (data >> i & 1) | ((space >> i & 1) << 1)
            if m & ~w.dirs(e.action+i):
                raise ValueError("wait on a nonparticipating side")
        lane = self.lane(w.key)
        table = self.bits[lane]
        key = (w.key.work, e.action)
        if key in table:
            raise ValueError("duplicate bitmap segment")
        table[key] = e.x
        while len(table) > self.capacity:
            table.popitem(last=False)

    def detail(self, e):
        key = Action(e.key, e.action)
        table = self.details[self.lane(e.key)]
        table[key] = e.x
        while len(table) > self.capacity:
            table.popitem(last=False)

    def observed(self, action, fresh_ns):
        """None means unknown. Zero is a real observation of no failed refresh."""
        k, a = action
        w = self.get(k)
        if not w or w.aborted:
            return None, "missing"
        lane, mask = self.lane(k), 0
        if lane[:2] not in self.silent:
            for side in (DATA, SPACE):
                live = self.active.get((*lane, side))
                if (live and live.action == action and not live.stale
                        and self.clock[lane[:2]]-live.last < fresh_ns):
                    mask |= 1 << side
        if mask:
            return mask, "active"
        detail = self.details.get(lane, {}).get(action)
        if detail:
            return detail[2], "slow_record"
        bits = self.bits.get(lane, {}).get((k.work, a & ~31))
        i = a & 31
        if bits and i < bits[0] and (bits[1] >> i) & 1:
            return (bits[2] >> i & 1) | ((bits[3] >> i & 1) << 1), "history"
        return None, "missing"

    def add_net(self, e):
        ch, peer, stage, low, high, op, tick = e.x
        if (ch != e.key.ch or peer == e.key.rank or peer >= e.world or stage >= len(STAGES)
                or low >= high or tick > e.ns):
            raise ValueError("invalid proxy observation")
        side = SPACE if stage < 3 else DATA
        table = self.net[(*self.lane(e.key), peer, side)]
        k = op, low, high
        req = table.setdefault(k, Request(op, low, high, peer, side))
        if req.times and (max(req.times) >= stage or max(req.times.values()) > tick):
            raise ValueError("duplicate or reversed proxy stage")
        req.times[stage] = tick
        table.move_to_end(k)
        while len(table) > self.request_limit:
            table.popitem(last=False)

    def lookup(self, action, side, fresh_ns):
        """Resolve one dependency edge. Endpoints can belong to earlier works."""
        k, idx = action
        w = self.get(k)
        if not w or w.aborted:
            return dict(status="unknown_work")
        step, peer = w.needed(idx, side), w.peers[side]
        base = dict(rank=k.rank, ch=k.ch, work=k.work, action=idx,
                    direction=DIRECTIONS[side], counter="head" if side else "tail",
                    target=step, peer=peer, route=ROUTES[w.routes[side]])
        if step <= 0:
            return dict(base, status="initial_credit")
        if not w.routes[side]:
            return dict(base, status="unsupported_transport")
        if w.routes[side] == 2:
            lane = (*self.lane(k), peer, side)
            hits = [req for req in self.net.get(lane, {}).values() if req.low < step <= req.high]
            if len(hits) != 1:
                return dict(base, status="ambiguous_proxy" if hits else "missing_proxy")
            return {**base, **hits[0].describe(step)}
        other = 1-side
        matches = []
        for v in reversed(self.works.get((k.comm, peer, k.ch), {}).values()):
            if (v.aborted or v.world != w.world or v.peers[other] != k.rank or
                    v.routes[other] != 1 or v.q != w.q or v.window != w.window or v.spc != w.spc):
                continue
            j = v.index_of(step, other)
            if j is None:
                continue
            a = Action(v.key, j)
            evidence, source = self.observed(a, fresh_ns)
            if evidence is not None and v.goal(j, other) == step:
                matches.append((a, evidence, source))
        if len(matches) != 1:
            return dict(base, status="ambiguous_action" if matches else "missing_action")
        a, evidence, source = matches[0]
        edge = dict(base, status="peer_action", next_work=a.key.work, next_action=a.index,
                    evidence=source, insufficient=evidence,
                    phase=PHASES[self.get(a.key).phase(a.index)])
        if source == "slow_record":
            detail = self.details[self.lane(a.key)][a]
            edge["peer_timing"] = dict(check_ns=detail[3], after_ns=detail[4],
                                       check_slow=bool(detail[5] & 1),
                                       after_slow=bool(detail[5] & 2))
        return edge

    def trace(self, action, mask, fresh_ns, max_depth, max_edges=64):
        """Return a bounded tree. Historical edges are candidates, not causal claims."""
        left = [max_edges]

        def walk(act, bits, path):
            if bits is None:
                return [dict(status="unknown")]
            if not bits:
                return []
            if act in path:
                return [dict(status="cycle_candidate")]
            if len(path) >= max_depth:
                return [dict(status="depth_limit")]
            result = []
            for side in (DATA, SPACE):
                if not bits & (1 << side):
                    continue
                if not left[0]:
                    result.append(dict(status="edge_limit"))
                    break
                left[0] -= 1
                edge = self.lookup(act, side, fresh_ns)
                if edge["status"] == "peer_action":
                    k = act.key
                    other = Action(k._replace(rank=edge["peer"], work=edge["next_work"]),
                                   edge["next_action"])
                    # The same rule applies at every hop. A short, real wait
                    # cannot on its own explain a long post-barrier interval.
                    timing = edge.get("peer_timing")
                    if timing and not timing["check_slow"]:
                        edge["dependencies"] = []
                        edge["stop"] = ("after_barrier" if timing["after_slow"]
                                        else "total_only")
                    else:
                        edge["dependencies"] = walk(other, edge["insufficient"], path | {act})
                result.append(edge)
            return result
        return walk(action, mask, set())
