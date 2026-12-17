import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from waittrail.engine import Engine, slow_class
from waittrail.model import Action, Event, Key, Work
from waittrail.demo import write_demo
from waittrail.report import explain
from waittrail.stream import monitor, read_one, replay


class TestPlan(unittest.TestCase):
    def test_round_trip_all_actions(self):
        for n in (2, 3, 4, 12, 256):
            for spc, q in ((1, 1), (2, 2), (4, 1)):
                w = Work(Key("a", 0, 0, 1), n, (n-1, 1), (1, 1), (16, 32), spc, q, 8, 0)
                last = list(w.bases)
                for a in range(w.cycle*3):
                    for side in (0, 1):
                        if w.dirs(a) & (1 << side):
                            last[side] += q
                            self.assertEqual(w.goal(a, side), last[side])
                            self.assertEqual(w.index_of(last[side], side), a)
                            self.assertEqual(w.needed(a, side), last[side]-side*8)
                        else:
                            with self.assertRaises(ValueError):
                                w.goal(a, side)

    def test_wrap_and_misalignment(self):
        w = Work(Key("a", 0, 0, 1), 4, (3, 1), (1, 1), (0, 0), 2, 2, 8, 0)
        self.assertEqual((w.needed(8, 1), w.index_of(10, 0), w.needed(6, 1)), (10, 6, 6))
        self.assertIsNone(w.index_of(9, 0))
        self.assertIsNone(w.index_of(0, 0))
        w.length = 5
        self.assertIsNone(w.index_of(10, 0))

    def test_classification(self):
        self.assertEqual([slow_class(1, i) for i in range(4)],
                         ["worker_join_or_check", "data_candidate", "space_candidate", "both_candidates"])
        self.assertEqual(slow_class(2, 3), "after_barrier")
        self.assertEqual(slow_class(3, 1), "mixed")
        self.assertEqual(slow_class(4, 0), "long_interval")


class TestEvents(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(hang_ms=10, stale_ms=20, settle_ms=0)
        self.k = Key("ab", 0, 0, 1)
        self.i = 0
        self.now = 0

    def feed(self, kind, x=(), a=0, k=None, ms=1, version=0):
        k = k or self.k
        self.now += ms*1_000_000
        self.i += 1
        seq = self.engine.seq.get((k.comm, k.rank), 0)+1
        e = Event(k, 4, seq, self.now, kind, a, version, tuple(x))
        self.engine.feed(Event.parse(json.dumps(e.record())), self.now)
        self.engine.tick(self.now)

    def begin(self, k=None, base=0, tx=1, rx=1):
        k = k or self.k
        self.feed("begin", ((k.rank-1) % 4, (k.rank+1) % 4, rx, tx, base, base, 2, 2, 8), k=k)

    def pulse(self, ms=1):
        self.feed("pulse", k=self.k._replace(ch=-1, work=0), ms=ms)

    def live(self, v, seen=8, ms=1):
        self.feed("live", (1, 18, seen, v), 8, version=v, ms=ms)

    def test_no_hang_until_heartbeat(self):
        self.begin()
        self.live(1)
        self.pulse(11)
        self.assertEqual(self.engine.drain(), [])
        self.live(2)
        report, = self.engine.drain()
        self.assertEqual((report["category"], report["target"]), ("hang", 10))
        self.live(3)
        self.assertFalse(self.engine.drain())

    def test_advancing_head_restarts_timer(self):
        self.begin()
        self.live(1, 4)
        self.live(2, 6, 11)
        self.live(3, 8, 11)
        self.assertFalse(self.engine.drain())

    def test_stale_is_not_hang(self):
        self.begin()
        self.live(1)
        self.pulse(21)
        self.pulse(21)
        row, = self.engine.drain()
        self.assertEqual(row["state"], "heartbeat_stopped")
        self.assertEqual(self.engine.db.observed(Action(self.k, 8), self.engine.stale)[0], None)

    def test_no_progress_is_not_deadlock(self):
        self.begin()
        self.pulse(25)
        row, = self.engine.drain()
        self.assertEqual(row["state"], "no_new_slice_or_heartbeat")

    def test_observer_timeout(self):
        self.begin()
        self.engine.tick(self.now+1000000000)
        self.engine.tick(self.now+2000000000)
        r, = self.engine.drain()
        self.assertEqual(r["state"], "observer_silent")

    def test_malformed_live(self):
        self.begin()
        with self.assertRaises(ValueError):
            self.live(1, 10)

    def test_clear_and_abort(self):
        self.begin()
        self.live(1)
        self.feed("clear", (1, 18, 10, 1), 8, version=2)
        self.assertFalse(self.engine.db.active)
        self.feed("bits", (14, 0x3fff, 0, 0))
        self.feed("end", (1,), a=14)
        self.assertEqual(self.engine.drain()[0]["category"], "aborted")
        self.assertEqual(self.engine.db.observed(Action(self.k, 8), self.engine.stale)[0], None)

    def test_prior_work_space_and_missing_history(self):
        self.begin(base=24)
        peer = self.k._replace(rank=1)
        self.begin(peer)
        # R0 sends at step 26. It needs peer's receive at step 18,
        # action 10 of a previous work on the same connection.
        self.feed("bits", (14, 0x3fff, 1 << 10, 0), k=peer)
        self.feed("end", (0,), 14, k=peer)
        self.begin(peer._replace(work=2), base=24)
        edge = self.engine.db.lookup(Action(self.k, 0), 1, self.engine.stale)
        self.assertEqual((edge["next_work"], edge["next_action"], edge["insufficient"]), (1, 10, 1))

    def test_data_and_channel_separation(self):
        self.begin()
        peer = self.k._replace(rank=3)
        for p in (peer._replace(ch=1), peer._replace(comm="ff"), peer):
            self.begin(p)
            self.feed("bits", (14, 0x3fff, 0, 0), k=p)
            edge = self.engine.db.lookup(Action(self.k, 2), 0, self.engine.stale)
            if p != peer:
                self.assertEqual(edge["status"], "missing_action")
        self.assertEqual((edge["peer"], edge["next_action"]), (3, 0))

    def test_credit_uninstrumented_and_unknown(self):
        self.begin(tx=0)
        self.assertEqual(self.engine.db.lookup(Action(self.k, 0), 1, 5)["status"], "initial_credit")
        self.assertEqual(self.engine.db.lookup(Action(self.k, 8), 1, 5)["status"], "unsupported_transport")
        self.feed("bits", (14, 0x3ffe, 0, 0))
        self.assertIsNone(self.engine.db.observed(Action(self.k, 0), 5)[0])
        self.assertEqual(self.engine.db.observed(Action(self.k, 1), 5)[0], 0)

    def test_gap_invalidates_incomplete_work(self):
        self.begin()
        self.live(1)
        self.feed("gap", (40,))
        self.assertEqual(self.engine.drain()[0]["lost"], 40)
        self.assertFalse(self.engine.db.active)
        self.assertTrue(self.engine.db.get(self.k).aborted)

    def test_no_cross_phase_false_direction(self):
        self.begin()
        with self.assertRaises(ValueError):
            self.feed("bits", (14, 0x3fff, 1, 0))

    def test_both_directions(self):
        self.begin()
        self.feed("slow", (1024, 3, 3, 99000, 300, 5, 100, 110), 8)
        r, = self.engine.drain()
        self.assertEqual([d["direction"] for d in r["dependencies"]], ["DATA", "SPACE"])

    def test_network_rx_and_tx(self):
        self.begin(tx=2, rx=2)
        key = self.k._replace(work=0)
        for stage in range(6):
            self.feed("net", (0, 1 if stage < 3 else 3, stage, 8, 12, 19, 10000+stage*130), k=key)
        for i, side, step, stage in ((8, 1, 10, "head_returned"), (6, 0, 10, "tail_published")):
            edge = self.engine.db.lookup(Action(self.k, i), side, self.engine.stale)
            self.assertEqual((edge["stage"], edge["target"]), (stage, step))
            self.assertEqual(list(edge["elapsed_ns"].values()), [130, 130])
        self.feed("net", (0, 1, 0, 8, 10, 20, 20000), k=key)
        self.assertEqual(self.engine.db.lookup(Action(self.k, 8), 1, 5)["status"], "ambiguous_proxy")

    def test_peer_after_barrier_stops_recursion(self):
        self.begin()
        peer = self.k._replace(rank=1)
        self.begin(peer, tx=2)
        self.feed("slow", (1024, 2, 2, 1000, 99000, 6, 850, 1100), 6, k=peer)
        self.engine.drain()
        self.feed("slow", (1024, 3, 2, 99000, 300, 5, 100, 110), 8)
        row, = self.engine.drain()
        edge, = row["dependencies"]
        self.assertEqual(edge["insufficient"], 2)
        self.assertEqual(edge["stop"], "after_barrier")
        self.assertEqual(edge["dependencies"], [])
        self.assertFalse(edge["peer_timing"]["check_slow"])

    def test_later_clear_supersedes_old_heartbeat(self):
        self.begin()
        self.live(1)
        self.feed("clear", (1, 20, 12, 1), 9, version=4)
        self.assertFalse(self.engine.db.active)

    def test_bounds(self):
        self.engine = Engine(history=1, blocks=1)
        self.begin()
        self.feed("bits", (32, 0xffffffff, 0, 0))
        self.feed("bits", (10, 1023, 0, 0), 32)
        self.assertIsNone(self.engine.db.observed(Action(self.k, 0), 1)[0])
        self.feed("end", (0,), 42)
        self.begin(self.k._replace(work=2), base=72)
        self.assertIsNone(self.engine.db.get(self.k))


class TestIO(unittest.TestCase):
    def test_partial_line(self):
        f = io.BytesIO(b'{"v":1')
        f.name = "test"
        self.assertIsNone(read_one(f, True))
        self.assertEqual(f.tell(), 0)
        with self.assertRaises(ValueError):
            read_one(f, False)

    def test_malformed(self):
        for line in ["{}", "[]", '{"type":"begin","v":1,"x":[]}']:
            with self.assertRaises(ValueError):
                Event.parse(line)

    def test_replay_and_follow(self):
        with TemporaryDirectory() as d:
            write_demo(d)
            rows = list(replay(d, Engine()))
            self.assertEqual(len(rows), 5)
            r0 = next(x for x in rows if x["category"] == "hang" and x["rank"] == 0)
            edge = r0["dependencies"][0]
            self.assertEqual((edge["next_action"], edge["evidence"]), (6, "active"))
            self.assertEqual(edge["dependencies"][0]["stage"], "tx_submitted")
            self.assertFalse(rows[-1]["dependencies"])
            self.assertEqual(len(list(monitor(d, Engine(), until_closed=2, timeout=2))), 5)

    def test_online_alert_precedes_clear_and_close(self):
        with TemporaryDirectory() as d:
            src, dest = Path(d)/"source", Path(d)/"run"
            write_demo(src)
            dest.mkdir()
            suffix = {}
            for file in src.glob("wt-*.ndjson"):
                rows = file.read_bytes().splitlines(keepends=True)
                received = [line for line in rows if json.loads(line)["ns"] <= 1205000000]
                (dest/file.name).write_bytes(b"".join(received))
                suffix[dest/file.name] = b"".join(rows[len(received):])
            engine = Engine()
            reports = monitor(dest, engine, until_closed=2, timeout=3, poll_ms=1)
            first, second = next(reports), next(reports)
            self.assertFalse(engine.closed)
            self.assertEqual({first["category"], second["category"]}, {"hang"})
            first_r0 = first if first["rank"] == 0 else second
            self.assertEqual(first_r0["state"], "polling_below_target")
            message = explain(first_r0)
            for text in ("R0 SPACE", "head ≥ 10", "R1 SPACE", "请求 23", "未见完成确认"):
                self.assertIn(text, message)
            for path, rest in suffix.items():
                with path.open("ab") as f:
                    f.write(rest)
            recovered = list(reports)
            self.assertEqual(len(recovered), 3)
            self.assertTrue(all(r["category"] == "slow" for r in recovered))
            self.assertTrue(any("已写回 head" in explain(r) for r in recovered))
            self.assertTrue(any("会合后的推进慢" in explain(r) for r in recovered))
            self.assertEqual(len(engine.closed), 2)

    def test_native_records(self):
        if not os.getenv("WT_TEST_RECORDS"):
            self.skipTest("run scripts/test.sh for native probe coverage")
        with Path(os.environ["WT_TEST_RECORDS"]).open() as f:
            self.assertTrue(all(Event.parse(row) for row in f))
        rows = list(replay(os.environ["WT_TEST_RECORDS"], Engine()))
        proxy = next(r for r in rows if r["category"] == "slow")["dependencies"][0]
        self.assertEqual((proxy["op"], proxy["range"], proxy["stage"]),
                         (23, [8, 10], "head_returned"))
        self.assertEqual([e.get("reason") for e in rows if e["category"] == "slow"],
                         ["space_candidate", "after_barrier"])


if __name__ == "__main__":
    unittest.main()
