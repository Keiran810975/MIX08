"""Ring/Simple step arithmetic and the versioned observation format."""
from dataclasses import dataclass
from typing import NamedTuple
import json

DATA, SPACE = 0, 1
DIRECTIONS = ("DATA", "SPACE")
ROUTES = ("unsupported", "P2P", "NET")
PHASES = ("send", "recv_reduce_send", "recv_reduce_copy_send", "recv_copy_send", "recv")
PHASE_DIRS = (2, 3, 3, 3, 1)
STAGES = ("tx_submitted", "tx_confirmed", "head_returned",
          "rx_posted", "rx_received", "tail_published")
LENGTH = dict(open=5, pulse=0, close=0, begin=9, bits=4, slow=8, end=1,
              live=4, clear=4, gap=1, net=7)


class Key(NamedTuple):
    comm: str
    rank: int
    ch: int
    work: int


class Action(NamedTuple):
    key: Key
    index: int


class Event(NamedTuple):
    key: Key
    world: int
    seq: int
    ns: int
    kind: str
    action: int
    version: int
    x: tuple

    @property
    def source(self):
        return self.key.comm, self.key.rank

    def record(self):
        return dict(v=1, **self.key._asdict(), world=self.world, seq=self.seq, ns=self.ns,
                    type=self.kind, action=self.action, version=self.version, x=list(self.x))

    @classmethod
    def parse(cls, line):
        obj = json.loads(line)
        if not isinstance(obj, dict) or obj.get("v") != 1:
            raise ValueError("unsupported event version")
        kind = obj.get("type")
        if not isinstance(kind, str) or kind not in LENGTH:
            raise ValueError("unknown event type")
        comm = obj.get("comm")
        if not isinstance(comm, str) or not comm.isalnum() or len(comm) > 64:
            raise ValueError("invalid communicator generation")
        x = obj.get("x")
        if not isinstance(x, list) or not LENGTH[kind] <= len(x) <= 10:
            raise ValueError("truncated or oversized payload")
        fields = ("rank", "world", "seq", "ns", "work", "action", "version")
        if any(type(i) is not int or not 0 <= i < 2**64
               for i in [obj.get(f) for f in fields]+x):
            raise ValueError("invalid integer field")
        ch = obj.get("ch")
        if type(ch) is not int or not -1 <= ch < 64:
            raise ValueError("invalid channel")
        if (kind in ("open", "pulse", "close") and ch != -1 or
                kind not in ("open", "pulse", "close", "gap") and ch == -1):
            raise ValueError("inconsistent channel")
        if not (2 <= obj["world"] <= 2**24 and obj["rank"] < obj["world"] and obj["seq"]):
            raise ValueError("invalid rank, world or sequence")
        if kind in ("begin", "live", "bits", "slow", "end", "clear") and not obj["work"]:
            raise ValueError("missing work ID")
        return cls(Key(comm, obj["rank"], ch, obj["work"]), obj["world"],
                   obj["seq"], obj["ns"], kind, obj["action"], obj["version"],
                   tuple(x[:LENGTH[kind]]))


@dataclass
class Work:
    key: Key
    world: int
    peers: tuple
    routes: tuple
    bases: tuple
    spc: int
    q: int
    window: int
    progress: int
    ended: bool = False
    aborted: bool = False
    length: int = -1

    @classmethod
    def begin(cls, e):
        prev, nxt, rx, tx, r0, s0, spc, q, window = e.x
        if (prev >= e.world or nxt >= e.world or e.key.rank in (prev, nxt)
                or rx > 2 or tx > 2 or not 1 <= spc <= 32 or not 1 <= q <= window <= 1024
                or r0 % (spc*q) or s0 % (spc*q)):
            raise ValueError("invalid or misaligned Ring plan")
        return cls(e.key, e.world, (prev, nxt), (rx, tx), (r0, s0), spc, q, window, e.ns)

    @property
    def cycle(self):
        return (2*self.world-1)*self.spc

    def phase(self, action):
        op = (action % self.cycle)//self.spc
        if op == 0:
            return 0
        if op < self.world-1:
            return 1
        if op == self.world-1:
            return 2
        return 4 if op == 2*self.world-2 else 3

    def dirs(self, action):
        return PHASE_DIRS[self.phase(action)]

    def goal(self, action, side):
        """Upper step that this action would publish on this queue."""
        if side not in (DATA, SPACE) or not self.dirs(action) & (1 << side):
            raise ValueError("direction absent from Ring action")
        cycle, pos = divmod(action, self.cycle)
        ordinal = cycle*(self.cycle-self.spc) + pos - (self.spc if side == DATA else 0)
        return self.bases[side] + (ordinal+1)*self.q

    def needed(self, action, side):
        goal = self.goal(action, side)
        return goal-self.window if side == SPACE else goal

    def index_of(self, step, side):
        """Inverse for a contiguous queue, including skipped send/receive phases."""
        delta = step-self.bases[side]
        if delta <= 0 or delta % self.q:
            return None
        loop, pos = divmod(delta//self.q-1, self.cycle-self.spc)
        idx = loop*self.cycle + pos + (self.spc if side == DATA else 0)
        return idx if self.length < 0 or idx < self.length else None
