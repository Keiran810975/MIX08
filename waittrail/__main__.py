"""Command line for monitoring an active run or reading saved event streams."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from .demo import write_demo
from .engine import Engine
from .stream import monitor, replay
from .report import explain


def main(argv=None):
    p = argparse.ArgumentParser(prog="python3 -m waittrail", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd in ("demo", "replay", "monitor"):
        s = sub.add_parser(cmd)
        if cmd == "demo":
            s.add_argument("--save", type=Path, help="write synthetic events to this directory")
        else:
            s.add_argument("input", type=Path, help="one stream or the directory for this run")
        if cmd == "monitor":
            s.add_argument("--until-closed", type=int, default=0, metavar="N")
            s.add_argument("--poll-ms", type=float, default=10)
            s.add_argument("--timeout", type=float, default=0, help="stop after this many seconds")
        s.add_argument("--hang-ms", type=float, default=1000)
        s.add_argument("--stale-ms", type=float)
        s.add_argument("--settle-ms", type=float, default=20)
        s.add_argument("--depth", type=int, default=8)
        s.add_argument("--history", type=int, default=128, help="work contexts per channel")
        s.add_argument("--blocks", type=int, default=1024, help="bitmap blocks per channel")
        s.add_argument("--requests", type=int, default=2048, help="requests per queue")
        fmt = s.add_mutually_exclusive_group()
        fmt.add_argument("--pretty", action="store_true", help="indent JSON")
        fmt.add_argument("--text", action="store_true", help="explain alerts in Chinese")
    args = p.parse_args(argv)
    try:
        engine = Engine(args.hang_ms, args.stale_ms, args.settle_ms, args.depth,
                        args.history, args.blocks, args.requests)
        with TemporaryDirectory() as tmp:
            if args.cmd == "demo":
                args.input = args.save or Path(tmp)
                print("Synthetic demo: action IDs start at zero.", file=sys.stderr)
                write_demo(args.input)
            if args.cmd == "monitor":
                result = monitor(args.input, engine, args.until_closed, args.poll_ms, args.timeout)
            else:
                result = replay(args.input, engine)
            for report in result:
                message = explain(report) if args.text else json.dumps(
                    report, ensure_ascii=False, indent=2 if args.pretty else None)
                print(message, flush=True)
            print(json.dumps(dict(counts=dict(engine.count), closed=len(engine.closed),
                                  sources=len(engine.seq))), file=sys.stderr)
        return 0
    except BrokenPipeError:
        # The reader may have intentionally closed the pipe after the first alert.
        import os
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
        return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, OverflowError) as exc:
        print(f"waittrail: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
