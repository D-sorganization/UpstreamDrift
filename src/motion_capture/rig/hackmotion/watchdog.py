"""Parent-PID watchdog for the hacking-motion sidecar on POSIX (#16853).

``python -m src.motion_capture.rig.hackmotion.watchdog --parent-pid P
--poll-s S --grace-s G --child-cwd DIR -- COMMAND...`` runs COMMAND (which
inherits this process's stdin, so the token pipe reaches it) and stops it as
soon as the rig process P is gone, however the rig ended. The watchdog exits
with the child's return code.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from types import FrameType

from src.shared.python.core.process_safety import managed_popen


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-pid", type=int, required=True)
    parser.add_argument("--poll-s", type=float, required=True)
    parser.add_argument("--grace-s", type=float, required=True)
    parser.add_argument("--child-cwd", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser


def _exit_on_signal(signum: int, _frame: FrameType | None) -> None:
    raise SystemExit(128 + signum)


def parent_gone(parent_pid: int) -> bool:
    """True once this process has been re-parented away from ``parent_pid``."""
    return os.getppid() != parent_pid


def main(argv: list[str] | None = None) -> int:
    """Run the guarded child; return its exit code."""
    args = _parser().parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise SystemExit("watchdog: no command given after --")
    if not (args.poll_s > 0 and args.grace_s > 0):
        raise SystemExit("watchdog: --poll-s and --grace-s must be > 0")
    signal.signal(signal.SIGTERM, _exit_on_signal)
    with managed_popen(
        command, timeout=args.grace_s, kill_timeout=args.grace_s, cwd=args.child_cwd
    ) as child:
        while child.poll() is None:
            if parent_gone(args.parent_pid):
                child.terminate()
                break
            time.sleep(args.poll_s)
    return 1 if child.returncode is None else child.returncode


if __name__ == "__main__":
    sys.exit(main())
