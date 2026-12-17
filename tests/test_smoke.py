from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from emit_for_launcher import emit
from scripts.smoke import execute, options
from waittrail.validate import validate_capture

EMITTER = Path(__file__).with_name("emit_for_launcher.py").resolve()


class TestSmoke(unittest.TestCase):
    def test_reject_incomplete_capture(self):
        for broken in ("no_net", "stage", "overflow", "empty", "missing", "truncated", "peer"):
            with self.subTest(failure=broken), TemporaryDirectory() as d:
                for r in range(2):
                    emit(Path(d), 2, r, 2, "socket", broken if not r else "")
                with self.assertRaises(ValueError):
                    validate_capture(d, 2, 2, "socket")

    def test_launch_and_follow_partial_stream(self):
        with TemporaryDirectory() as d, patch.dict(os.environ, WT_TEST_LAUNCH="yes"):
            args = options(["--mode", "socket", "--iterations", "2", "--timeout", "8", "--run-dir", d])
            with redirect_stdout(StringIO()):
                result = execute(args, EMITTER)
            self.assertEqual(result["valid_actions"], 24)
            self.assertEqual(result["proxy_stages"]["head_returned"], 16)
            self.assertEqual(result["proxy_stages"]["tail_published"], 16)
            with self.assertRaises(ValueError):
                validate_capture(d, 2, 2, "p2p")
            with self.assertRaises(ValueError):
                execute(args, EMITTER)  # reusing a previous job must fail

    def test_two_node_process_control(self):
        with TemporaryDirectory() as d, patch.dict(
                os.environ, WT_TEST_LAUNCH="yes", CUDA_VISIBLE_DEVICES="4,5"):
            common = ["--mode", "mixed", "--iterations", "2", "--nodes", "2",
                      "--timeout", "8", "--run-dir", d]
            with redirect_stdout(StringIO()), ThreadPoolExecutor(max_workers=2) as pool:
                second = pool.submit(execute, options(common+["--node-rank", "1"]), EMITTER)
                result = execute(options(common), EMITTER)
                second.result()
            self.assertEqual(result["cross_node_directions"], 8)
            self.assertEqual(result["valid_actions"], 112)
            self.assertEqual(result["transport_directions"], {"NET": 8, "P2P": 8})
            self.assertEqual(result["alerts"], {})

    def test_failed_worker_and_no_reports(self):
        with TemporaryDirectory() as d, redirect_stdout(StringIO()):
            with self.assertRaises(RuntimeError):
                execute(options(["--timeout", "4", "--run-dir", d]), "/usr/bin/false")
        with TemporaryDirectory() as d, redirect_stdout(StringIO()):
            with self.assertRaises(ValueError):
                execute(options(["--timeout", "4", "--run-dir", d]), "/usr/bin/true")


if __name__ == "__main__":
    unittest.main()
