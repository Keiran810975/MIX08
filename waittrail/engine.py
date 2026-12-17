"""Single-pass online diagnostics. All elapsed times use one observer or one GPU."""
from collections import Counter, deque
from .model import Action, DIRECTIONS, PHASES, DATA, SPACE
from .evidence import Active, Evidence


def slow_class(reason, mask):
    if reason & 3 == 3:
        return "mixed"
    if reason & 2:
        return "after_barrier"
    if not reason & 1:
        return "long_interval"
    return ("worker_join_or_check", "data_candidate", "space_candidate", "both_candidates")[mask]


class Engine:
    def __init__(self, hang_ms=1000, stale_ms=None, settle_ms=20, depth=8,
                 history=128, blocks=1024, requests=2048, pending_limit=8192):
        stale_ms = hang_ms if stale_ms is None else stale_ms
        if min(hang_ms, stale_ms) <= 0 or settle_ms < 0 or not 1 <= depth <= 64 or pending_limit <= 0:
            raise ValueError("invalid diagnostic limits")
        self.hang, self.stale, self.settle = [int(ms*1e6) for ms in (hang_ms, stale_ms, settle_ms)]
        self.depth = depth
        self.db = Evidence(history, blocks, requests)
        self.seq, self.world, self.arrivals = {}, {}, {}
        self.closed, self.stalled = set(), set()
        self.pending, self.ready = deque(), []
        self.pending_limit = pending_limit
        self.count = Counter()

    def report(self, category, key, action=None, **details):
        self.ready.append(dict(category=category, **key._asdict(), action=action, **details))
        self.count[category] += 1

    def drain(self):
        out, self.ready = self.ready, []
        return out

    def _activate(self, e, w):
        side, goal, seen, beat = e.x
        if side not in (0, 1):
            raise ValueError("bad active direction")
        lane = self.db.lane(e.key)
        slot = (*lane, side)
        db = self.db
        if e.version <= db.versions.get(slot, 0):
            raise ValueError("stale live version")
        db.versions[slot] = e.version
        # This is a last-value slot. A newer CLEAR also supersedes a
        # previous action whose intervening CLEAR was never sampled.
        old = db.active.get(slot)
        act = Action(e.key, e.action)
        if e.kind == "clear":
            if old:
                del db.active[slot]
                if w and not w.ended:
                    w.progress = e.ns
            return
        if not w or w.ended or w.aborted:
            self.count["unmatched_live"] += 1
            return
        if not beat or goal != w.goal(e.action, side) or seen >= w.needed(e.action, side):
            raise ValueError("live sample does not show the expected deficit")
        w.progress = e.ns
        self.stalled.discard(lane)
        if old and old.action == act and (seen < old.seen or beat <= old.beat):
            raise ValueError("regressive active sample")
        if not old or old.action != act or old.seen != seen or old.stale or e.ns-old.last > self.stale:
            db.active[slot] = Active(act, side, goal, seen, e.version, beat, e.ns, e.ns)
            return
        old.version, old.beat, old.last = e.version, beat, e.ns
        if e.ns-old.since >= self.hang and not old.reported:
            old.reported = True
            self._queue("hang", e, dict(direction=DIRECTIONS[side], seen=seen, goal=goal,
                target=w.needed(e.action, side), heartbeat=beat, version=e.version,
                observed_ns=e.ns-old.since, state="polling_below_target"), 1 << side)

    def _queue(self, category, e, info, mask):
        if len(self.pending) >= self.pending_limit:
            self._finish(self.pending.popleft(), early=True)
        self.pending.append((self.arrivals[e.source]+self.settle, category, e, info, mask))

    def _finish(self, item, early=False):
        _, category, e, info, mask = item
        work = self.db.get(e.key)
        if not work or work.aborted:
            self.report("unknown", e.key, e.action, trigger=category, state="aborted_or_lost")
            return
        state = {}
        if early:
            state["short_settle"] = True
        if category == "hang":
            active = self.db.active.get((*self.db.lane(e.key), e.x[0]))
            if not active or active.action != Action(e.key, e.action) or active.seen != e.x[2]:
                state["state"] = "target_changed_or_cleared"
            elif active.stale or e.source in self.db.silent:
                state["state"] = "stale_at_report"
        deps = self.db.trace(Action(e.key, e.action), mask, self.stale, self.depth)
        self.report(category, e.key, e.action, dependencies=deps, **{**info, **state})

    def _check_stale(self, source):
        db = self.db
        now = db.clock[source]
        for lane, w in list(db.current.items()):
            if lane[:2] != source or lane in self.stalled:
                continue
            active = [db.active[(*lane, i)] for i in (DATA, SPACE) if (*lane, i) in db.active]
            for slot in active:
                if not slot.stale and now-slot.last >= self.stale:
                    slot.stale = True
                    self.report("stalled", w.key, slot.action.index, state="heartbeat_stopped",
                                last_direction=DIRECTIONS[slot.side], last_seen=slot.seen)
            if not active and now-w.progress >= max(self.stale, self.hang):
                self.report("stalled", w.key, state="no_new_slice_or_heartbeat")
                self.stalled.add(lane)

    def feed(self, e, arrival_ns):
        db, source, lane = self.db, e.source, self.db.lane(e.key)
        if self.world.setdefault(e.key.comm, e.world) != e.world:
            raise ValueError("communicator size changed")
        prev = self.seq.get(source, 0)
        if source in self.closed or e.seq <= prev or e.ns < db.clock.get(source, 0):
            raise ValueError("duplicate, reordered, or merged rank stream")
        if e.seq != prev+1:
            db.drop(source)
            self.report("gap", e.key, lost=e.seq-prev-1, state="file_gap")
        self.seq[source], db.clock[source], self.arrivals[source] = e.seq, e.ns, arrival_ns
        db.silent.discard(source)
        self.count["events"] += 1
        kind = e.kind
        w = db.get(e.key)
        if kind == "begin":
            db.begin(e)
            self.stalled.discard(lane)
        elif kind == "gap":
            db.drop(source, e.key.ch if e.key.ch >= 0 else None, net_only=e.key.ch < 0)
            self.report("gap", e.key, lost=e.x[0], state="proxy_overrun" if e.key.ch < 0 else "gpu_overrun")
        elif kind == "net":
            db.add_net(e)
        elif kind in ("live", "clear"):
            self._activate(e, w)
        elif kind in ("bits", "slow", "end"):
            if not w or w.ended or w.aborted:
                self.count["unmatched"] += 1
                return
            w.progress = e.ns
            self.stalled.discard(lane)
            if kind == "bits":
                db.add_bits(e, w)
            elif kind == "slow":
                size, phase, mask, check, local, reason, ref_check, ref_local = e.x
                if (not size or phase != w.phase(e.action) or mask & ~w.dirs(e.action)
                        or not 1 <= reason <= 7):
                    raise ValueError("invalid slow action")
                db.detail(e)
                # A short previous wait does not explain a slow processing phase.
                self._queue("slow", e, dict(phase=PHASES[phase], bytes=size, check_ns=check,
                    after_ns=local, total_ns=check+local, reason=slow_class(reason, mask),
                    insufficient=mask, baseline_ns=[ref_check, ref_local]),
                    mask if reason & 1 else 0)
            else:
                w.length, w.ended, w.aborted = e.action, True, bool(e.x[0])
                db.current.pop(lane, None)
                for side in (DATA, SPACE):
                    db.active.pop((*lane, side), None)
                if w.aborted:
                    self.report("aborted", w.key, state="work_aborted")
        elif kind == "close":
            self.closed.add(source)
            for ln in list(db.current):
                if ln[:2] == source:
                    self.report("unknown", db.current[ln].key, state="unclosed_work")
                    db.invalidate(ln)
        elif kind == "pulse":
            self._check_stale(source)
        elif kind == "open" and prev:
            raise ValueError("duplicate observer start")

    def tick(self, now, final=False, check_observer=True):
        # Receiver time is used only for evidence buffering and observer health.
        # It never establishes ordering between GPUs.
        if check_observer and not final:
            for src, last in self.arrivals.items():
                if src in self.closed or src in self.db.silent:
                    continue
                if now-last > max(500_000_000, self.stale):
                    self.db.silent.add(src)
                    for lane, w in self.db.current.items():
                        if lane[:2] == src:
                            self.report("stalled", w.key, state="observer_silent")
        while self.pending and (final or self.pending[0][0] <= now):
            self._finish(self.pending.popleft())
