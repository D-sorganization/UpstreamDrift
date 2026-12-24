"""``ud-sim predict study``: how a noise ceiling is entered, shown and computed.

Every number here is generated and its measured provenance is FORGED, see
``test_predict_study_command.py``, whose files and fixtures are reused.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.prediction_validation.preregistration import (
    PreRegistration,
    load_preregistration,
)
from src.sim_run.cli import main
from tests.unit.prediction_validation.paired_study_fixtures import (
    NULL_CHANGE_SD,
    QUANTITIES,
    forged_study,
    plan_for,
    rules,
)
from tests.unit.prediction_validation.study_fixtures import pilot_edit
from tests.unit.prediction_validation.test_kinematic_columns import (
    SPEED,
    TIME,
    study_with,
)
from tests.unit.sim_run import test_predict_study_command as base

pytestmark = pytest.mark.unit

Files = base.Files
# The fixtures of that module, under the names pytest looks for.
files = base.files
_software_rung = base._cached_software_rung
_ledger = base._forged_plant_ledger
_log_handlers = base._no_noise_from_dead_log_handlers

Capture = pytest.CaptureFixture[str]
STUDY = ["predict", "study"]
UNDECIDED = dict.fromkeys(("factor", "pilot_noise_sd", "pilot_digest")) | {
    "source": "undecided"
}
#: 1.25 times the true noise of the fixture's back spin, in rpm. The unit is the
#: mistake: the ceiling is registered in rad/s.
TYPED_RPM = 80


@pytest.fixture
def draft(tmp_path: Path) -> Path:
    """Write the fixture rules unsigned and without any ceiling."""
    document = rules().to_dict()
    document["sign_off"] = dict.fromkeys(document["sign_off"]) | {"status": "draft"}
    document["paired_study"] |= {
        "max_noise_sd": dict.fromkeys(QUANTITIES),
        "noise_ceiling_basis": UNDECIDED,
    }
    path = tmp_path / "draft-prereg.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _pin(files: Files, draft: Path, out: Path, *more: str) -> list[str]:
    return [
        *STUDY,
        "pin-split",
        f"--plan={files.plan}",
        f"--preregistration={draft}",
        f"--out={out}",
        *more,
    ]


def _sign(source: Path, out: Path) -> list[str]:
    return [
        "predict",
        "preregistration",
        "sign",
        f"--path={source}",
        f"--out={out}",
        "--signed-by=Rowan Achterberg",
        "--signed-on=2026-12-24",
    ]


def _back_spin(text: str) -> str:
    return next(line for line in text.splitlines() if "noise ceiling back_spin" in line)


def _pilot_files(tmp_path: Path) -> Files:
    plan = plan_for(rules(), pilot_edit)
    root = tmp_path / "pilot"
    root.mkdir()
    return base._files(root, forged_study(root / "unused", seed=5, plan=plan))


def _pilot_options(pilot: Files, factor: str = "1.5") -> list[str]:
    return [
        f"--pilot-plan={pilot.plan}",
        f"--pilot-data-manifest={pilot.data_manifest}",
        f"--pilot-calibration={pilot.calibration}",
        f"--ceiling-factor={factor}",
    ]


# --- Entered by hand -----------------------------------------------------------------


def test_a_ceiling_in_rpm_is_shown_in_both_units_before_and_after_signing(
    files: Files, draft: Path, tmp_path: Path, capsys: Capture
) -> None:
    right = {name: 1.25 * sd for name, sd in NULL_CHANGE_SD.items()}
    typed = right | {"back_spin": TYPED_RPM}
    options = [f"--max-noise-sd={name}={value:.6g}" for name, value in typed.items()]
    pinned, signed = tmp_path / "pinned.json", tmp_path / "signed.json"
    shown = "80 rad/s (763.9 rpm), 8.4 % of the width of its plausible range"

    assert main(_pin(files, draft, pinned, *options)) == 0
    out = capsys.readouterr().out
    assert shown in _back_spin(out) and "entered by hand" in out
    assert "Compare every ceiling with your measurement" in out

    status = ["predict", "preregistration", "status", f"--path={pinned}"]
    assert main(status) == 0
    assert shown in _back_spin(capsys.readouterr().out)
    main([*STUDY, "plan-status", f"--plan={files.plan}", f"--preregistration={pinned}"])
    assert shown in _back_spin(capsys.readouterr().out)
    assert main(_sign(pinned, signed)) == 0
    assert shown in _back_spin(capsys.readouterr().out)

    # The seal has data for the first time, and puts their noise beside the ceiling.
    document = PreRegistration.from_dict(json.loads(signed.read_text(encoding="utf-8")))
    study = forged_study(
        tmp_path / "unused", document=document, plan=plan_for(document)
    )
    own = base._files(tmp_path / "study", study)
    assert main(own.seal_args()) == 0
    beside = [
        line
        for line in capsys.readouterr().out.splitlines()
        if "times the noise" in line and "ceiling" in line
    ]
    assert len(beside) == len(QUANTITIES)
    flagged = [line for line in beside if "CHECK THIS CEILING" in line]
    assert len(flagged) == 1 and flagged[0].startswith("back_spin: noise ")
    assert "ceiling 80 rad/s (763.9 rpm)" in flagged[0]


def test_plan_status_gives_the_ceilings_as_json(files: Files, capsys: Capture) -> None:
    assert main(files.status_args("--format=json")) == 0
    report = json.loads(capsys.readouterr().out)
    facts = report["noise_ceilings"]["back_spin"]
    assert facts["unit"] == "rad/s"
    assert facts["share_of_range"] == pytest.approx(facts["ceiling"] / 950.0)
    assert report["noise_ceiling_basis"]["source"] == "entered_by_hand"


def test_a_ceiling_that_bounds_nothing_is_not_even_written(
    files: Files, draft: Path, tmp_path: Path, capsys: Capture
) -> None:
    out = tmp_path / "out.json"
    assert main(_pin(files, draft, out, "--max-noise-sd=launch_angle=1.25")) == 2
    assert "can never be exceeded for launch_angle" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("text", ["1_0", "１０", " 10", "nan", "inf", "0x10", "1,5"])
def test_only_plain_numbers_are_taken_as_a_ceiling(
    files: Files, draft: Path, tmp_path: Path, text: str, capsys: Capture
) -> None:
    out = tmp_path / "out.json"
    with pytest.raises(SystemExit) as stopped:
        main(_pin(files, draft, out, f"--max-noise-sd=back_spin={text}"))
    assert stopped.value.code == 2
    assert "is not QUANTITY=SD" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("text", ["8", "+8", "8.", "0.8e1"])
def test_the_plain_forms_of_a_number_are_the_same(
    files: Files, draft: Path, tmp_path: Path, text: str
) -> None:
    out = tmp_path / "out.json"
    assert main(_pin(files, draft, out, f"--max-noise-sd=back_spin={text}")) == 0
    written = json.loads(out.read_text(encoding="utf-8"))["paired_study"]
    assert written["max_noise_sd"]["back_spin"] == 8.0
    assert written["noise_ceiling_basis"]["source"] == "entered_by_hand"


# --- Computed from a pilot -----------------------------------------------------------


def test_pin_split_computes_the_ceilings_from_a_pilot(
    files: Files, draft: Path, tmp_path: Path, capsys: Capture
) -> None:
    pilot, out = _pilot_files(tmp_path), tmp_path / "pinned.json"
    assert main(_pin(files, draft, out, *_pilot_options(pilot))) == 0
    text = capsys.readouterr().out
    digest = pilot.study.inputs.calibration.digest()
    assert f"1.5 times the noise of pilot repeat blocks (records digest {digest})" in (
        text
    )
    assert "at least 12 null changes" in text and "to about 20 %" in text
    written = json.loads(out.read_text(encoding="utf-8"))["paired_study"]
    basis = written["noise_ceiling_basis"]
    assert basis["pilot_digest"] == digest and basis["factor"] == 1.5
    for name in QUANTITIES:
        noise = basis["pilot_noise_sd"][name]
        assert noise == pytest.approx(NULL_CHANGE_SD[name], rel=0.4)
        assert written["max_noise_sd"][name] == pytest.approx(1.5 * noise)
    # The same digest that noise-floor prints for the same file.
    arguments = [
        *STUDY,
        "noise-floor",
        f"--plan={pilot.plan}",
        f"--preregistration={draft}",
        f"--data-manifest={pilot.data_manifest}",
        f"--calibration={pilot.calibration}",
    ]
    assert main(arguments) == 0
    assert f"records digest: {digest}" in capsys.readouterr().out
    assert main(_sign(out, tmp_path / "signed.json")) == 0

    # Typing one ceiling afterwards ends the statement about the pilot.
    capsys.readouterr()
    typed = tmp_path / "typed.json"
    assert main(_pin(files, out, typed, "--max-noise-sd=club_speed=0.3")) == 0
    assert "no longer refers to its pilot" in capsys.readouterr().out
    after = json.loads(typed.read_text(encoding="utf-8"))["paired_study"]
    assert after["noise_ceiling_basis"]["source"] == "entered_by_hand"
    assert after["noise_ceiling_basis"]["pilot_digest"] is None


def test_a_pilot_is_read_with_the_plausible_ranges(
    files: Files, draft: Path, tmp_path: Path, capsys: Capture
) -> None:
    pilot, out = _pilot_files(tmp_path), tmp_path / "pinned.json"
    document = json.loads(pilot.calibration.read_text(encoding="utf-8"))
    document["measurements"][0]["value"] = 0.0
    pilot.calibration.write_text(json.dumps(document), encoding="utf-8")
    assert main(_pin(files, draft, out, *_pilot_options(pilot))) == 2
    assert "outside the registered plausible range" in capsys.readouterr().err
    assert not out.exists()


def test_a_pilot_and_a_typed_ceiling_are_not_mixed(
    files: Files, draft: Path, tmp_path: Path, capsys: Capture
) -> None:
    pilot, out = _pilot_files(tmp_path), tmp_path / "pinned.json"
    options = _pilot_options(pilot)
    for given in ([*options, "--max-noise-sd=club_speed=0.3"], options[:3]):
        assert main(_pin(files, draft, out, *given)) == 2
        assert "not a mixture" in capsys.readouterr().err
    assert main(_pin(files, draft, out, *_pilot_options(pilot, "15"))) == 2
    assert "ceiling factor must lie between 1 and 3" in capsys.readouterr().err
    assert not out.exists()


def test_the_study_itself_is_no_pilot(
    files: Files, draft: Path, tmp_path: Path, capsys: Capture
) -> None:
    out = tmp_path / "pinned.json"
    assert main(_pin(files, draft, out, *_pilot_options(files))) == 2
    assert "not part of the study" in capsys.readouterr().err
    assert not out.exists()


def test_the_committed_draft_still_has_no_ceiling() -> None:
    draft = load_preregistration()
    assert not draft.is_signed
    assert set(draft.paired_study.max_noise_sd.values()) == {None}


# --- Shot files with a coarse column -------------------------------------------------


def _fill(
    sheet: Path, out: Path, study: base.ForgedStudy, held_out: bool, decimals: int
) -> Path:
    """Fill a shot file as a person would, the downswing time with these decimals."""
    records = study.held_out if held_out else study.inputs.calibration
    values = {(m.shot_id, m.quantity): m.value for m in records.measurements}
    with sheet.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        shot = row["shot_id"]
        if row["warm_up"] == "yes":
            continue
        for column in row:
            name = column.split(" [")[0]
            if (shot, name) in values:
                row[column] = f"{values[shot, name]:.6g}"
            elif name == SPEED:
                row[column] = f"{records.kinematics[shot][SPEED]:.4f}"
            elif name == TIME:
                row[column] = f"{records.kinematics[shot][TIME]:.{decimals}f}"
        row["raw_export"] = "monitor.csv"
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return out


def test_a_downswing_time_typed_with_two_decimals_blocks_nothing(
    tmp_path: Path, capsys: Capture
) -> None:
    study = study_with(tmp_path / "unused", 91000, 0.006, 0.0, 0.25)
    own = base._files(tmp_path / "study", study)
    sheets = tmp_path / "sheets"
    written = [
        *STUDY,
        "shot-files",
        f"--plan={own.plan}",
        f"--preregistration={own.preregistration}",
        "--dataset-id=forged-measured-dataset",
        "--rights-status=test fixture",
        f"--out={sheets}",
    ]
    assert main(written) == 0
    for decimals in (4, 2):
        own.calibration, own.held_out = (
            _fill(sheets / name, tmp_path / f"{decimals}-{name}", study, held, decimals)
            for name, held in (
                ("calibration-shots.csv", False),
                ("held-out-shots.csv", True),
            )
        )
        own.seal = tmp_path / f"seal-{decimals}"
        own.out = tmp_path / f"out-{decimals}"
        assert main(own.seal_args()) == 0
        assert main(own.score_args()) in (0, 1)
        card = json.loads(
            (own.out / "paired-study-scorecard.json").read_text(encoding="utf-8")
        )
        assert card["verdict"] != "blocked" and not card["quantity_blockers"]
    column = np.array(
        [round(row[TIME], 2) for row in study.inputs.calibration.kinematics.values()]
    )
    assert np.mean(column == np.median(column)) > 0.5
    capsys.readouterr()
