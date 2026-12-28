"""``ud-sim predict study``: the commands that write the study's documents.

Every number here is generated and its measured provenance is FORGED, as in
``test_predict_study_command.py``, whose ledger and software-rung fixtures are
reused. Documents are signed with a fictitious name, only in temporary folders.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.prediction_validation.manufactured_plant import (
    HAND_SPEED_FEATURE,
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.sealing import UNBLINDING_LOG_NAME
from src.shared.python.prediction_validation.vocabulary import SCORED_QUANTITIES
from src.sim_run.cli import main
from tests.unit.prediction_validation.paired_study_fixtures import (
    BENCH,
    EXPORT,
    GOLFER,
    HAND_SPEED_NOISE,
    NOISE,
    QUANTITIES,
    SETTINGS,
    rules,
)
from tests.unit.sim_run.test_predict_study_command import (  # noqa: F401
    SCORECARD_FILE,
    SEAL_FILE,
    _cached_software_rung,
    _forged_plant_ledger,
    _no_noise_from_dead_log_handlers,
    opened,
)

pytestmark = pytest.mark.unit

#: Bytes no reader of records can parse.
UNREADABLE = b"\xff\xfe\x00 held-out values that nobody may parse \x00"
SIGNER = "Rowan Achterberg"
STUDY = ["predict", "study"]


@dataclass
class Folder:
    """The folder of one study, which starts with what no command can write."""

    root: Path

    def __truediv__(self, name: str) -> Path:
        return self.root / name

    def plan_draft_args(self, out: str, prereg: str, *extra: str) -> list[str]:
        return [
            *STUDY,
            "plan-draft",
            "--study-id=cli-study",
            "--golfer=G1",
            "--head-id=head-1",
            "--reference-shaft=ref",
            "--calibration-shaft=short",
            "--held-out-shaft",
            "long",
            "longer",
            "--scored-blocks=12",
            "--calibration-blocks=2",
            "--repeat-blocks=12",
            "--scored-shots=10",
            "--spare-shots=2",
            "--warm-up-shots=1",
            "--instrument-id=monitor",
            "--epoch-id=day-1",
            "--derived=none",
            "--seed=17187",
            "--bench",
            *(str(self / f"bench-{r.shaft_id}.json") for r in BENCH),
            f"--preregistration={self / prereg}",
            f"--out={self / out}",
            *extra,
        ]

    def documents(self) -> list[str]:
        return [f"--plan={self / 'signed-plan.json'}", self.prereg_option()]

    def prereg_option(self) -> str:
        return f"--preregistration={self / 'signed-prereg.json'}"

    def shot_file_args(self) -> list[str]:
        return [
            *STUDY,
            "shot-files",
            *self.documents(),
            "--dataset-id=forged-measured-dataset",
            "--rights-status=test fixture",
            f"--out={self / 'sheets'}",
        ]

    def manifest_args(self) -> list[str]:
        return [
            *STUDY,
            "data-manifest",
            *self.documents(),
            f"--collection-log={self / 'sheets' / 'collection-log.csv'}",
            f"--exports={self / 'exports'}",
            f"--out={self / 'data-manifest.json'}",
        ]

    def conditions_args(self) -> list[str]:
        return [
            *STUDY,
            "conditions",
            f"--plan={self / 'signed-plan.json'}",
            "--plant=manufactured",
            "--head-mass-kg=0.2",
            "--static-loft-rad=0.18",
            "--bench",
            *(str(self / f"bench-{r.shaft_id}.json") for r in BENCH),
            f"--out={self / 'conditions.json'}",
        ]

    def fit_args(self) -> list[str]:
        parameters = [
            f"--parameter={name}={SETTINGS.initial_guess[name]},{low},{high}"
            for name, (low, high) in SETTINGS.bounds.items()
        ]
        return [
            *STUDY,
            "fit-settings",
            "--plant=manufactured",
            *parameters,
            f"--out={self / 'fit.json'}",
        ]

    def data_options(self) -> list[str]:
        return [
            *self.documents(),
            f"--data-manifest={self / 'data-manifest.json'}",
            f"--calibration={self / 'sheets' / 'calibration-shots.csv'}",
        ]

    def seal_args(self) -> list[str]:
        return [
            *STUDY,
            "seal",
            *self.data_options(),
            "--bench",
            *(str(self / f"bench-{r.shaft_id}.json") for r in BENCH),
            f"--conditions={self / 'conditions.json'}",
            f"--fit-settings={self / 'fit.json'}",
            "--plant=manufactured",
            "--samples=200",
            f"--out={self / 'seal'}",
        ]

    def score_args(self, *extra: str) -> list[str]:
        return [
            *STUDY,
            "score",
            *self.data_options(),
            f"--seal={self / 'seal'}",
            f"--held-out={self / 'sheets' / 'held-out-shots.csv'}",
            f"--exports={self / 'exports'}",
            f"--out={self / 'result'}",
            *extra,
        ]


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, document: object) -> Path:
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _table(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _save(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _start(root: Path) -> Folder:
    """Bench records, raw exports and the unsigned rules with no split pinned."""
    folder = Folder(root)
    for record in BENCH:
        _write(folder / f"bench-{record.shaft_id}.json", record.to_dict())
    document = rules().to_dict()
    document["rungs"]["paired_study"]["split_digest"] = None
    document["sign_off"] = dict.fromkeys(document["sign_off"]) | {"status": "draft"}
    _write(folder / "prereg.json", document)
    (folder / "exports").mkdir()
    (folder / "exports" / "monitor.csv").write_bytes(EXPORT)
    return folder


def _plan_and_sign(folder: Folder) -> None:
    """Draft, pin the split, sign both documents in the temporary folder."""
    assert main(folder.plan_draft_args("first-draft.json", "prereg.json")) == 1
    pin = [
        *STUDY,
        "pin-split",
        f"--plan={folder / 'first-draft.json'}",
        f"--preregistration={folder / 'prereg.json'}",
        f"--out={folder / 'pinned-prereg.json'}",
    ]
    assert main(pin) == 0
    signer = [f"--signed-by={SIGNER}", "--signed-on=2026-12-24"]
    sign_rules = [
        "predict",
        "preregistration",
        "sign",
        f"--path={folder / 'pinned-prereg.json'}",
        f"--out={folder / 'signed-prereg.json'}",
        *signer,
    ]
    assert main(sign_rules) == 0
    assert main(folder.plan_draft_args("plan.json", "signed-prereg.json")) == 0
    sign = [
        *STUDY,
        "plan-sign",
        f"--plan={folder / 'plan.json'}",
        folder.prereg_option(),
        f"--out={folder / 'signed-plan.json'}",
        *signer,
    ]
    assert main(sign) == 0


def _fill(folder: Folder, name: str, seed: int) -> None:
    """Type generated numbers into a shot file, as a person would measured ones."""
    conditions = _json(folder / "conditions.json")
    rng = np.random.default_rng([17187, seed])
    rows = _table(folder / "sheets" / name)
    for row in rows:
        if row["warm_up"] == "yes":
            continue
        outcomes = ManufacturedPlant().simulate(GOLFER, conditions[row["shaft_id"]])
        row["raw_export"] = "monitor.csv"
        for quantity in QUANTITIES:
            value = outcomes[quantity] + NOISE[quantity] * rng.normal()
            row[f"{quantity} [{SCORED_QUANTITIES[quantity]}]"] = repr(float(value))
        speed = GOLFER["hand_speed_mps"] + HAND_SPEED_NOISE * rng.normal()
        row[f"{HAND_SPEED_FEATURE} [m/s]"] = repr(float(speed))
    _save(folder / "sheets" / name, rows)


@pytest.fixture
def folder(tmp_path: Path) -> Folder:
    return _start(tmp_path)


@pytest.fixture
def planned(folder: Folder) -> Folder:
    _plan_and_sign(folder)
    return folder


def test_from_bench_records_to_a_scored_study_without_writing_json(
    planned: Folder, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(planned.shot_file_args()) == 0
    assert main(planned.conditions_args()) == 0
    assert main(planned.fit_args()) == 0
    assert main(planned.manifest_args()) == 0
    _fill(planned, "calibration-shots.csv", 1)
    assert main(planned.seal_args()) == 0
    _fill(planned, "held-out-shots.csv", 2)
    capsys.readouterr()
    assert main(planned.score_args()) == 0
    assert "evidence use: confirmatory" in capsys.readouterr().out
    assert _json(planned / "result" / SCORECARD_FILE)["verdict"] == "passed"


def test_no_step_before_score_opens_or_parses_the_held_out_file(
    planned: Folder,
    opened: list[str],  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    held = planned / "sheets" / "held-out-shots.csv"
    assert main(planned.shot_file_args()) == 0
    held.write_bytes(UNREADABLE)
    opened.clear()
    for arguments in (
        planned.plan_draft_args("again.json", "signed-prereg.json"),
        planned.conditions_args(),
        planned.fit_args(),
        planned.manifest_args(),
    ):
        assert main(arguments) == 0, arguments
    _fill(planned, "calibration-shots.csv", 1)
    assert main(planned.seal_args()) == 0
    assert str((planned / "exports" / "monitor.csv").resolve()) in opened
    assert str(held.resolve()) not in opened
    assert held.read_bytes() == UNREADABLE
    assert _json(planned / "seal" / UNBLINDING_LOG_NAME)["openings"] == []
    capsys.readouterr()
    assert main(planned.score_args()) == 2
    assert "held-out-shots.csv" in capsys.readouterr().err
    log = _json(planned / "seal" / UNBLINDING_LOG_NAME)
    assert len(log["openings"]) == 1 and log["records"] == []


def test_writing_the_fill_in_files_never_replaces_one(
    planned: Folder, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(planned.shot_file_args()) == 0
    held = planned / "sheets" / "held-out-shots.csv"
    held.write_bytes(UNREADABLE)
    assert main(planned.shot_file_args()) == 2
    assert "exists" in capsys.readouterr().err
    assert held.read_bytes() == UNREADABLE


def test_a_held_out_file_offered_to_seal_is_refused_before_its_values(
    planned: Folder, capsys: pytest.CaptureFixture[str]
) -> None:
    for arguments in (
        planned.shot_file_args(),
        planned.conditions_args(),
        planned.fit_args(),
        planned.manifest_args(),
    ):
        assert main(arguments) == 0
    held = planned / "sheets" / "held-out-shots.csv"
    rows = _table(held)
    for row in rows:
        row["club_speed [m/s]"] = "SECRET"
    _save(held, rows)
    arguments = [a for a in planned.seal_args() if not a.startswith("--calibration")]
    capsys.readouterr()
    assert main([*arguments, f"--calibration={held}"]) == 2
    error = capsys.readouterr().err
    assert "held_out shot" in error and "SECRET" not in error
    assert not (planned / "seal").exists()


def test_the_draft_prints_a_summary_and_is_unsigned(
    folder: Folder, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(folder.plan_draft_args("draft.json", "prereg.json")) == 1
    text = capsys.readouterr().out
    assert "golfer G1: 26 blocks" in text and "registered minimum 12" in text
    assert "does not pin" in text and "split_digest:" in text
    assert _json(folder / "draft.json")["sign_off"]["status"] == "draft"


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--repeat-blocks=9"], "min_null_change_degrees_of_freedom"),
        (["--derived", "none", "back_spin"], "none"),
    ],
)
def test_a_draft_that_cannot_work_writes_nothing(
    folder: Folder,
    extra: list[str],
    message: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(folder.plan_draft_args("draft.json", "prereg.json", *extra)) == 2
    assert message in capsys.readouterr().err
    assert not (folder / "draft.json").exists()


def test_pin_split_refuses_signed_rules_and_the_committed_document(
    planned: Folder, capsys: pytest.CaptureFixture[str]
) -> None:
    from src.shared.python.prediction_validation import preregistration

    base = [*STUDY, "pin-split", f"--plan={planned / 'plan.json'}"]
    signed = [planned.prereg_option(), f"--out={planned / 'other.json'}"]
    assert main([*base, *signed]) == 2
    assert "signed" in capsys.readouterr().err
    committed = preregistration.DEFAULT_PREREGISTRATION_PATH
    before = committed.read_bytes()
    source = f"--preregistration={planned / 'prereg.json'}"
    assert main([*base, source, f"--out={committed}", "--force"]) == 2
    assert committed.read_bytes() == before


def test_a_bench_record_comes_from_its_sheet(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sheet, out = tmp_path / "bench-ref.csv", tmp_path / "bench-ref.json"
    new = [*STUDY, "bench-sheet", "--shaft-id=ref", "--stations=3", f"--out={sheet}"]
    assert main(new) == 0
    assert main(new) == 2  # a filled sheet is never replaced
    (tmp_path / "raw.bin").write_bytes(b"raw")
    read = [
        *STUDY,
        "bench-record",
        f"--sheet={sheet}",
        f"--raw-data={tmp_path / 'raw.bin'}",
        f"--out={out}",
    ]
    capsys.readouterr()
    assert main(read) == 2  # still empty
    assert "bench-ref.csv, row " in capsys.readouterr().err
    assert not out.exists()


def test_fit_settings_names_the_parameters_it_needs(
    folder: Folder, capsys: pytest.CaptureFixture[str]
) -> None:
    arguments = folder.fit_args()
    del arguments[4]
    assert main(arguments) == 2
    assert "hand_speed_mps" in capsys.readouterr().err
    assert not (folder / "fit.json").exists()


@pytest.mark.parametrize(
    "command",
    [
        "bench-sheet",
        "bench-record",
        "plan-draft",
        "pin-split",
        "shot-files",
        "data-manifest",
        "conditions",
        "fit-settings",
    ],
)
def test_help_says_command_line_only_and_nothing_signs(
    command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        main([*STUDY, command, "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "Command line only" in text and "no study has been run" in text
    assert "--signed-by" not in text
