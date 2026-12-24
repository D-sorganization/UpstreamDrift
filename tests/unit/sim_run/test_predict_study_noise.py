"""``ud-sim predict study``: plausible ranges and noise ceilings (review R5).

Every number here is generated and its measured provenance is FORGED, see
``test_predict_study_command.py``, whose files and fixtures are reused.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.prediction_validation.sealing import UNBLINDING_LOG_NAME
from src.sim_run.cli import main
from tests.unit.prediction_validation.paired_study_fixtures import QUANTITIES, rules
from tests.unit.sim_run import test_predict_study_command as base

pytestmark = pytest.mark.unit

Files = base.Files
# The fixtures of that module, under the names pytest looks for.
files, sealed, sealed_template = base.files, base.sealed, base.sealed_template
_software_rung = base._cached_software_rung
_ledger = base._forged_plant_ledger
_log_handlers = base._no_noise_from_dead_log_handlers

FEATURE = "lead_hand_speed_at_impact"
CEILINGS = "max_noise_sd"
UNSIGNED = {
    "status": "draft",
    "signed_by": None,
    "signed_on": None,
    "pinned_digest": None,
}


def _edit(path: Path, change: Callable[[dict[str, Any]], object]) -> Path:
    document = json.loads(path.read_text(encoding="utf-8"))
    change(document)
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _zero_shot(document: dict[str, Any]) -> None:
    document["measurements"][0]["value"] = 0.0


def _zero_feature(document: dict[str, Any]) -> None:
    next(iter(document["kinematics"].values()))[FEATURE] = 0.0


def _draft(root: Path, open_names: tuple[str, ...]) -> Path:
    """Write the fixture rules unsigned, with these ceilings undecided."""
    document = rules().to_dict() | {"sign_off": UNSIGNED}
    document["paired_study"][CEILINGS] |= dict.fromkeys(open_names)
    path = root / "draft-prereg.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


@pytest.mark.parametrize("change", [_zero_shot, _zero_feature])
def test_an_implausible_json_value_is_refused_with_file_and_shot(
    files: Files,
    change: Callable[[dict[str, Any]], object],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _edit(files.calibration, change)
    assert main(files.seal_args()) == 2
    error = capsys.readouterr().err
    assert "calibration.json: shot " in error
    assert "outside the registered plausible range" in error
    assert not files.seal.exists()


@pytest.mark.parametrize("value", [0.0, 1e6])
@pytest.mark.parametrize("name", ["club_speed", "ball_speed"])
def test_a_gross_repeat_block_entry_is_refused_where_it_is_read(
    files: Files, name: str, value: float, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = json.loads(files.plan.read_text(encoding="utf-8"))
    repeats = [
        block["block_id"]
        for block in plan["blocks"]
        if len(block["shaft_sequence"]) > len(set(block["shaft_sequence"]))
    ]

    def enter(document: dict[str, Any]) -> None:
        """Enter the value for one reference shot of a repeat block."""
        item = next(
            m
            for m in document["measurements"]
            if m["quantity"] == name
            and m["block_id"] in repeats
            and m["condition_id"] == "ref"
        )
        item["value"] = value

    _edit(files.calibration, enter)
    assert main(files.seal_args()) == 2
    refused = capsys.readouterr()
    assert f"{name} {value:g} m/s lies outside the registered" in refused.err
    assert "null change" not in refused.out
    assert not files.seal.exists()


def test_an_implausible_held_out_value_leaves_an_incomplete_reading(
    sealed: Files,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _edit(sealed.held_out, _zero_shot)
    assert main(sealed.score_args()) == 2
    error = capsys.readouterr().err
    assert "held-out.json: shot " in error and "under the same seal" in error
    assert "mark the shot excluded" not in error
    log = json.loads((sealed.seal / UNBLINDING_LOG_NAME).read_text(encoding="utf-8"))
    assert len(log["openings"]) == 1 and log["records"] == []
    assert not sealed.out.exists()


def test_seal_shows_what_the_noise_is_made_of(
    files: Files,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(files.seal_args()) == 0
    out = capsys.readouterr().out
    blocks = files.study.inputs.plan.repeat_blocks
    assert "null change of every repeat block" in out
    assert all(f"| {block.block_id} |" in out for block in blocks)


def test_the_commands_name_the_ceilings_that_are_open(
    files: Files,
    capsys: pytest.CaptureFixture[str],
) -> None:
    draft = _draft(files.root, ("ball_speed", "back_spin"))
    status = [
        "predict",
        "study",
        "plan-status",
        f"--plan={files.plan}",
        f"--preregistration={draft}",
    ]
    main(status)
    shown = capsys.readouterr()
    assert "back_spin" in shown.out and "ball_speed" in shown.out
    assert "open_noise_ceilings" in shown.out
    signed = files.root / "signed.json"
    sign = [
        "predict",
        "preregistration",
        "sign",
        f"--path={draft}",
        f"--out={signed}",
        "--signed-by=Rowan Achterberg",
        "--signed-on=2026-12-24",
    ]
    assert main(sign) == 2
    assert "decide every noise ceiling before signing" in capsys.readouterr().err
    assert not signed.exists()


def _pin(files: Files, draft: Path, out: Path, *ceilings: str) -> list[str]:
    return [
        "predict",
        "study",
        "pin-split",
        f"--plan={files.plan}",
        f"--preregistration={draft}",
        f"--out={out}",
        *(f"--max-noise-sd={item}" for item in ceilings),
    ]


def test_pin_split_enters_the_ceilings_the_owner_decided(
    files: Files,
    capsys: pytest.CaptureFixture[str],
) -> None:
    draft = _draft(files.root, QUANTITIES)
    first, second = files.root / "first.json", files.root / "second.json"
    assert main(_pin(files, draft, first, "club_speed=0.25m/s")) == 0
    out = capsys.readouterr().out
    missing = next(line for line in out.splitlines() if "not ready to be" in line)
    assert "ball_speed" in missing and "club_speed" not in missing
    rest = ("ball_speed=0.4m/s", "launch_angle=0.01rad", "back_spin=8rad/s")
    assert main(_pin(files, first, second, *rest)) == 0
    assert "not ready to be signed" not in capsys.readouterr().out
    entered = json.loads(second.read_text(encoding="utf-8"))["paired_study"][CEILINGS]
    assert entered["club_speed"] == 0.25 and entered["back_spin"] == 8.0


@pytest.mark.parametrize(
    "bad",
    [("club_speed=0m/s",), ("club_speed=1m/s", "club_speed=2m/s")],
)
def test_pin_split_refuses_a_ceiling_that_is_none(
    files: Files,
    bad: tuple[str, ...],
    capsys: pytest.CaptureFixture[str],
) -> None:
    draft, out = _draft(files.root, QUANTITIES), files.root / "out.json"
    assert main(_pin(files, draft, out, *bad)) == 2
    assert CEILINGS.replace("_", "-") in capsys.readouterr().err.replace("_", "-")
    assert not out.exists()


def test_noise_floor_prints_the_noise_of_a_calibration_file(
    files: Files,
    capsys: pytest.CaptureFixture[str],
) -> None:
    draft = _draft(files.root, ("club_speed",))
    before = sorted(files.root.iterdir())
    arguments = [
        "predict",
        "study",
        "noise-floor",
        f"--plan={files.plan}",
        f"--preregistration={draft}",
        f"--data-manifest={files.data_manifest}",
    ]
    assert main([*arguments, f"--calibration={files.calibration}"]) == 0
    out = capsys.readouterr().out
    assert "club_speed: 0.2" in out and "12 degrees of freedom" in out
    assert "ceiling not decided" in out and "| cal-" in out
    assert sorted(files.root.iterdir()) == before
    assert main([*arguments, f"--calibration={files.held_out}"]) == 2
    assert "refused before any value is used" in capsys.readouterr().err


def test_a_refused_collection_log_is_not_repeated(
    files: Files,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "SECRET-HELD-OUT-VALUE"
    offered = files.root / "wrong.csv"
    offered.write_text(f'{{"value": "{secret}"}},{secret}\n', encoding="utf-8")
    arguments = [
        "predict",
        "study",
        "data-manifest",
        f"--plan={files.plan}",
        f"--preregistration={files.preregistration}",
        f"--collection-log={offered}",
        f"--exports={files.exports}",
        f"--out={files.root / 'manifest-again.json'}",
    ]
    for content, words in (
        (offered, "row 1, column number 1"),
        (files.held_out, "not a UTF-8 CSV file"),
    ):
        arguments[5] = f"--collection-log={content}"
        assert main(arguments) == 2
        error = capsys.readouterr().err
        assert words in error and secret not in error
        assert "measurements" not in error and '"value"' not in error
