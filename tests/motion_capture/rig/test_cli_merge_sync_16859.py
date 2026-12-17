"""Merge-sync guard (#16859): ``doctor`` (#16847) and ``record --hackmotion`` (#16853) coexist."""

from __future__ import annotations

import pytest

from src.motion_capture.rig import __main__ as cli
from src.motion_capture.rig.doctor import cmd_doctor

pytestmark = pytest.mark.unit


def _record_argv(*extra: str) -> list[str]:
    return [
        "record",
        "--plan",
        "plan.json",
        "--duration",
        "1",
        "--out",
        "session",
        *extra,
    ]


def test_doctor_is_registered_in_the_shared_parser_and_dispatch() -> None:
    assert cli._COMMANDS["doctor"] is cmd_doctor
    args = cli._parser().parse_args(["doctor", "--out", "D:/caps"])
    assert args.command == "doctor"


def test_record_still_accepts_the_hackmotion_flag_after_the_merge() -> None:
    parser = cli._parser()
    assert parser.parse_args(_record_argv("--hackmotion")).hackmotion is True
    assert parser.parse_args(_record_argv()).hackmotion is False


def test_doctor_and_record_dispatch_tables_share_one_parser() -> None:
    parser = cli._parser()
    doctor_args = parser.parse_args(["doctor", "--out", "D:/caps"])
    record_args = parser.parse_args(_record_argv("--hackmotion", "--dry-run"))
    assert set(cli._COMMANDS) >= {doctor_args.command, record_args.command}
    assert record_args.hackmotion is True
