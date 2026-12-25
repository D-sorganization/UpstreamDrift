"""``ud-sim predict study``: the command-line front end of the paired study.

Every study here is generated and its measured provenance is FORGED, as in
``tests/unit/prediction_validation/paired_study_fixtures.py``. Documents are
signed with a fictitious name, only as temporary copies outside the repository.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import random
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.prediction_validation import prerequisites, study_predictions
from src.shared.python.prediction_validation import preregistration as prereg_module
from src.shared.python.prediction_validation.preregistration import PreRegistration
from src.shared.python.prediction_validation.sealing import UNBLINDING_LOG_NAME
from src.shared.python.prediction_validation.study_records import StudyRecords
from src.sim_run.cli import main
from src.sim_run.predict_study_inputs import read_records
from tests.unit.prediction_validation.paired_study_fixtures import (
    CONDITIONS,
    EXPORT,
    SETTINGS,
    ForgedStudy,
    forged_study,
    install_forged_ledger,
)
from tests.unit.prediction_validation.test_bench_record import document as bench

pytestmark = pytest.mark.unit

SEAL_FILE = "prediction-seal.json"
RECEIPTS_FILE = "prediction-receipts.json"
PLANT_FILE = "study-plant.json"
SETUP_FILE = "study-setup.json"
SCORECARD_FILE = "paired-study-scorecard.json"
REPORT_FILE = "paired-study-report.md"

HAND_SPEED = "lead_hand_speed_at_impact"
COMMITTED_LEDGER = prerequisites.DEFAULT_LEDGER_PATH

_SOFTWARE_RUNS: dict[str, Any] = {}
_run_software_rung = study_predictions.run_synthetic_validation
_OPENED: list[str] = []
_AUDITING = [False]


def _audit(event: str, args: tuple[Any, ...]) -> None:
    """Note every path opened while a test is watching."""
    if _AUDITING[0] and event == "open" and isinstance(args[0], str | bytes):
        _OPENED.append(os.path.realpath(os.fsdecode(args[0])))


sys.addaudithook(_audit)


@pytest.fixture
def opened() -> Iterator[list[str]]:
    """Return the list of paths opened during the test."""
    _OPENED.clear()
    _AUDITING[0] = True
    yield _OPENED
    _AUDITING[0] = False


def _software_rung_once(config: Any) -> Any:
    """Run the real self-check once per document; it is deterministic."""
    key = config.preregistration.body_digest()
    if key not in _SOFTWARE_RUNS:
        _SOFTWARE_RUNS[key] = _run_software_rung(config)
    return _SOFTWARE_RUNS[key]


@pytest.fixture(autouse=True)
def _cached_software_rung(monkeypatch: pytest.MonkeyPatch) -> None:
    """Share the self-check between tests."""
    monkeypatch.setattr(
        study_predictions, "run_synthetic_validation", _software_rung_once
    )


@pytest.fixture(autouse=True)
def _forged_plant_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the manufactured plant through, see ``install_forged_ledger``."""
    directory = tmp_path / "ledger"
    directory.mkdir()
    install_forged_ledger(directory, monkeypatch)


def _write(path: Path, document: object) -> Path:
    path.write_text(json.dumps(document, separators=(",", ":")), encoding="utf-8")
    return path


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _records_document(records: StudyRecords) -> dict[str, Any]:
    return {
        "measurements": [item.to_dict() for item in records.measurements],
        "kinematics": {k: dict(v) for k, v in records.kinematics.items()},
        "kinematic_units": dict(records.kinematic_units),
    }


@dataclass
class Files:
    """The input files of one forged study."""

    root: Path
    study: ForgedStudy
    plan: Path
    preregistration: Path
    data_manifest: Path
    calibration: Path
    held_out: Path
    conditions: Path
    fit: Path
    bench: list[Path]
    exports: Path
    seal: Path
    out: Path

    def seal_args(self, *extra: str, plant: str = "manufactured") -> list[str]:
        """Return the argument list of ``study seal``."""
        return [
            "predict",
            "study",
            "seal",
            f"--plan={self.plan}",
            f"--preregistration={self.preregistration}",
            f"--data-manifest={self.data_manifest}",
            f"--calibration={self.calibration}",
            "--bench",
            *map(str, self.bench),
            f"--conditions={self.conditions}",
            f"--fit-settings={self.fit}",
            f"--plant={plant}",
            f"--out={self.seal}",
            "--samples=200",
            *extra,
        ]

    def score_args(self, *extra: str) -> list[str]:
        """Return the argument list of ``study score``."""
        return [
            "predict",
            "study",
            "score",
            f"--plan={self.plan}",
            f"--preregistration={self.preregistration}",
            f"--data-manifest={self.data_manifest}",
            f"--calibration={self.calibration}",
            f"--seal={self.seal}",
            f"--held-out={self.held_out}",
            f"--out={self.out}",
            *extra,
        ]

    def status_args(self, *extra: str) -> list[str]:
        """Return the argument list of ``study plan-status``."""
        return [
            "predict",
            "study",
            "plan-status",
            f"--plan={self.plan}",
            f"--preregistration={self.preregistration}",
            *extra,
        ]

    def sign_args(
        self, out: Path, *extra: str, by: str = "Rowan Achterberg"
    ) -> list[str]:
        """Return the argument list of ``study plan-sign``."""
        return [
            "predict",
            "study",
            "plan-sign",
            f"--plan={self.plan}",
            f"--preregistration={self.preregistration}",
            f"--signed-by={by}",
            "--signed-on=2026-12-24",
            f"--out={out}",
            *extra,
        ]


def _files(root: Path, study: ForgedStudy | None = None) -> Files:
    """Write the input files of ``study``, or of one forged study, into ``root``."""
    root.mkdir(parents=True, exist_ok=True)
    study = forged_study(root / "unused") if study is None else study
    inputs = study.inputs
    exports = root / "exports"
    exports.mkdir()
    (exports / "monitor.csv").write_bytes(EXPORT)
    benches = [
        _write(root / f"bench-{record.shaft_id}.json", record.to_dict())
        for record in study.bench
    ]
    fit = {
        "initial_guess": dict(SETTINGS.initial_guess),
        "bounds": {name: list(pair) for name, pair in SETTINGS.bounds.items()},
    }
    return Files(
        root=root,
        study=study,
        plan=_write(root / "plan.json", inputs.plan.to_dict()),
        preregistration=_write(root / "prereg.json", inputs.preregistration.to_dict()),
        data_manifest=_write(
            root / "data-manifest.json", inputs.data_manifest.to_dict()
        ),
        calibration=_write(
            root / "calibration.json", _records_document(inputs.calibration)
        ),
        held_out=_write(root / "held-out.json", _records_document(study.held_out)),
        conditions=_write(root / "conditions.json", CONDITIONS),
        fit=_write(root / "fit.json", fit),
        bench=benches,
        exports=exports,
        seal=root / "seal",
        out=root / "result",
    )


@pytest.fixture
def files(tmp_path: Path) -> Files:
    """Return the files of one forged study."""
    return _files(tmp_path)


@pytest.fixture(scope="module")
def sealed_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Seal one study once; tests copy its seal directory."""
    made = _files(tmp_path_factory.mktemp("sealed"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            study_predictions, "run_synthetic_validation", _software_rung_once
        )
        install_forged_ledger(made.root, patch)
        assert main(made.seal_args()) == 0
    return made.seal


@pytest.fixture
def sealed(files: Files, sealed_template: Path) -> Files:
    """Return the files with the study already sealed."""
    files.seal.mkdir()
    for item in sealed_template.iterdir():
        (files.seal / item.name).write_bytes(item.read_bytes())
    return files


@pytest.fixture(autouse=True)
def _no_noise_from_dead_log_handlers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep another test's dead log handler from printing a traceback here.

    A handler that an earlier test in the same worker left on the root logger
    writes to a stream that is closed by now. When the library logs a warning,
    the logging module then prints "--- Logging error ---" with a traceback of
    its own to the standard error stream. That traceback is not the command's,
    and it failed the checks below in the shared unit lane.
    """
    monkeypatch.setattr(logging, "raiseExceptions", False)


def _one_line(capsys: pytest.CaptureFixture[str]) -> str:
    error = capsys.readouterr().err
    assert error.count("\n") == 1 and "Traceback" not in error, error
    return error


# --- plan-status --------------------------------------------------------------


def test_plan_status_reports_digests_and_counts_without_writing(
    files: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    before = sorted(files.root.rglob("*"))
    assert main(files.status_args("--format=json")) == 0
    report = json.loads(capsys.readouterr().out)
    plan = files.study.inputs.plan
    assert report["state"] == "signed"
    assert report["plan_digest"] == plan.body_digest()
    assert report["split_digest"] == plan.split.split_digest
    assert report["blocks"] == 24 and report["targets"] == 2
    assert report["verified"] is True and report["problem"] is None
    assert sorted(files.root.rglob("*")) == before


def test_plan_status_gives_the_split_digest_before_it_is_pinned(
    files: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    document = _load(files.preregistration)
    document["rungs"]["paired_study"]["split_digest"] = None
    document["sign_off"] = dict.fromkeys(document["sign_off"]) | {"status": "draft"}
    _write(files.preregistration, document)
    plan = _load(files.plan)
    plan["preregistration_digest"] = PreRegistration.from_dict(document).body_digest()
    plan["sign_off"] = dict.fromkeys(plan["sign_off"]) | {"status": "draft"}
    _write(files.plan, plan)
    assert main(files.status_args()) == 1
    text = capsys.readouterr().out
    assert files.study.inputs.plan.split.split_digest in text
    assert "does not pin" in text


@pytest.mark.parametrize("content", ["{", "[]", "{}", "NaN"])
def test_plan_status_refuses_a_malformed_plan(
    files: Files, content: str, capsys: pytest.CaptureFixture[str]
) -> None:
    files.plan.write_text(content, encoding="utf-8")
    assert main(files.status_args()) == 2
    _one_line(capsys)


def test_plan_status_refuses_a_repeated_key(
    files: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    text = files.plan.read_text(encoding="utf-8")
    files.plan.write_text('{"head_id":"x",' + text[1:], encoding="utf-8")
    assert main(files.status_args()) == 2
    assert "repeated key" in _one_line(capsys)


# --- plan-sign ----------------------------------------------------------------


def _draft(files: Files) -> None:
    document = _load(files.plan)
    document["sign_off"] = dict.fromkeys(document["sign_off"]) | {"status": "draft"}
    _write(files.plan, document)


def test_plan_sign_writes_a_verified_copy_and_keeps_the_source(
    files: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    _draft(files)
    source = files.plan.read_bytes()
    out = files.root / "signed.json"
    assert main(files.sign_args(out)) == 0
    assert files.plan.read_bytes() == source
    signed = _load(out)["sign_off"]
    assert signed["signed_by"] == "Rowan Achterberg" and signed["status"] == "signed"
    files.plan = out
    capsys.readouterr()
    assert main(files.status_args()) == 0
    assert "state: signed" in capsys.readouterr().out


@pytest.mark.parametrize("signer", ["Claude", "codex-bot", "renovate[bot]"])
def test_plan_sign_refuses_an_agent_with_the_library_message(
    files: Files, signer: str, capsys: pytest.CaptureFixture[str]
) -> None:
    _draft(files)
    out = files.root / "signed.json"
    assert main(files.sign_args(out, by=signer)) == 2
    assert "only the repository owner signs" in _one_line(capsys)
    assert not out.exists()


def test_plan_sign_needs_force_to_overwrite(
    files: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    out = _write(files.root / "signed.json", "old")
    assert main(files.sign_args(out)) == 2
    assert "--force" in _one_line(capsys)
    assert _load(out) == "old"
    assert main(files.sign_args(out, "--force")) == 0


def test_plan_sign_refuses_a_plan_the_rules_do_not_register(
    files: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    document = _load(files.plan)
    document["preregistration_digest"] = "cd" * 32
    _write(files.plan, document)
    out = files.root / "signed.json"
    assert main(files.sign_args(out)) == 2
    assert "cites another pre-registration" in _one_line(capsys)
    assert not out.exists()


@pytest.mark.parametrize("name", [UNBLINDING_LOG_NAME, "committed"])
def test_plan_sign_never_replaces_a_log_or_the_committed_rules(
    files: Files, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    if name == "committed":
        out = prereg_module.DEFAULT_PREREGISTRATION_PATH
    else:
        out = _write(files.root / name, "the log")
    before = out.read_bytes()
    assert main(files.sign_args(out, "--force")) == 2
    _one_line(capsys)
    assert out.read_bytes() == before


def test_no_other_study_command_can_sign() -> None:
    for command in ("seal", "score", "plan-status"):
        with pytest.raises(SystemExit):
            main(["predict", "study", command, "--signed-by=Rowan Achterberg"])


@pytest.mark.parametrize("command", ["", "plan-status", "plan-sign", "seal", "score"])
def test_help_says_command_line_only_and_not_validation(
    command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        main(["predict", "study", *([command] if command else []), "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "Command line only" in text and "REST" in text and "MCP" in text
    assert "not physical validation" in text and "no study has been run" in text


# --- seal ---------------------------------------------------------------------


def test_seal_writes_the_manifest_and_receipts_without_held_out_data(
    files: Files, opened: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(files.seal_args()) == 0
    assert str(files.calibration.resolve()) in opened  # the watch works
    assert str(files.held_out.resolve()) not in opened
    assert sorted(p.name for p in files.seal.iterdir()) == sorted(
        [SEAL_FILE, RECEIPTS_FILE, PLANT_FILE, SETUP_FILE, UNBLINDING_LOG_NAME]
    )
    log = _load(files.seal / UNBLINDING_LOG_NAME)
    assert len(log["seals"]) == 1 and log["openings"] == log["records"] == []
    receipts = _load(files.seal / RECEIPTS_FILE)
    assert [r["status"] for r in receipts] == ["predicted", "predicted"]
    manifest = _load(files.seal / SEAL_FILE)
    assert manifest["manifest_digest"] in capsys.readouterr().out


def test_seal_has_no_argument_for_held_out_data(files: Files) -> None:
    with pytest.raises(SystemExit) as refused:
        main(files.seal_args(f"--held-out={files.held_out}"))
    assert refused.value.code == 2
    assert not files.seal.exists()


def test_seal_refuses_held_out_records_offered_as_calibration(
    files: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    files.calibration = files.held_out
    assert main(files.seal_args()) == 2
    assert "calibration data" in _one_line(capsys)
    assert not files.seal.exists()


@pytest.mark.parametrize("which", ["plan", "preregistration"])
def test_unsigned_documents_are_refused_by_seal_and_score(
    sealed: Files, which: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path = getattr(sealed, which)
    document = _load(path)
    document["sign_off"] = dict.fromkeys(document["sign_off"]) | {"status": "draft"}
    _write(path, document)
    before = {p.name: p.read_bytes() for p in sealed.seal.iterdir()}
    for arguments in (sealed.seal_args("--force"), sealed.score_args()):
        assert main(arguments) == 2
        assert "is not signed and pinned" in _one_line(capsys)
    assert {p.name: p.read_bytes() for p in sealed.seal.iterdir()} == before
    assert not sealed.out.exists()


def test_the_committed_ledger_blocks_the_manufactured_plant(
    files: Files, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(prerequisites, "DEFAULT_LEDGER_PATH", COMMITTED_LEDGER)
    assert main(files.seal_args()) == 1
    assert "never support a physical claim" in " ".join(capsys.readouterr())
    assert not files.seal.exists()


def test_a_condition_that_is_not_the_bench_shaft_is_refused(
    files: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    conditions = _load(files.conditions)
    conditions["long"]["club_length_m"] = 3.0
    _write(files.conditions, conditions)
    assert main(files.seal_args()) == 2
    assert "disagree with their bench record" in _one_line(capsys)
    assert not files.seal.exists()


def test_an_open_audit_finding_blocks_with_no_numbers(
    files: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(files.seal_args(plant="grip_driven_shaft")) == 1
    captured = capsys.readouterr()
    assert "blocked" in captured.err and "UD-L-19 is open" in captured.err
    assert captured.out == ""
    assert not files.seal.exists()


def test_only_the_log_is_written_when_no_golfer_can_be_fitted(
    files: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    fit = _load(files.fit)
    fit["bounds"]["hand_speed_mps"] = [6.9, 7.1]
    _write(files.fit, fit)
    assert main(files.seal_args()) == 1
    assert "blocked" in capsys.readouterr().err
    assert [path.name for path in files.seal.iterdir()] == [UNBLINDING_LOG_NAME]
    (entry,) = _load(files.seal / UNBLINDING_LOG_NAME)["seals"]
    assert entry["manifest_digest"] is None


def test_seal_keeps_an_existing_seal_without_force(
    sealed: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    before = (sealed.seal / SEAL_FILE).read_bytes()
    assert main(sealed.seal_args()) == 2
    assert "--force" in _one_line(capsys)
    assert (sealed.seal / SEAL_FILE).read_bytes() == before


def test_records_may_be_split_over_several_files(files: Files) -> None:
    document = _load(files.calibration)
    half = len(document["measurements"]) // 2
    shots = list(document["kinematics"])
    parts = []
    for index, (rows, names) in enumerate(
        (
            (document["measurements"][:half], shots[::2]),
            (document["measurements"][half:], shots[1::2]),
        )
    ):
        kinematics = {name: document["kinematics"][name] for name in names}
        part = {
            "measurements": rows,
            "kinematics": kinematics,
            "kinematic_units": document["kinematic_units"],
        }
        parts.append(_write(files.root / f"part-{index}.json", part))
    assert read_records(parts).digest() == files.study.inputs.calibration.digest()


def test_a_shot_with_kinematics_in_two_files_is_refused(
    files: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    arguments = [a for a in files.seal_args() if not a.startswith("--calibration")]
    assert main([*arguments, "--calibration", *[str(files.calibration)] * 2]) == 2
    assert "two files" in _one_line(capsys)


@pytest.mark.parametrize("samples", ["0", "100001"])
def test_seal_refuses_a_bad_sample_count(
    files: Files, samples: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(files.seal_args(f"--samples={samples}")) == 2
    _one_line(capsys)
    assert not files.seal.exists()


# --- score --------------------------------------------------------------------


def test_score_writes_scorecard_report_and_log(
    sealed: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(sealed.score_args(f"--exports={sealed.exports}")) == 0
    assert "evidence use: confirmatory" in capsys.readouterr().out
    assert _load(sealed.out / SCORECARD_FILE)["verdict"] == "passed"
    report = (sealed.out / REPORT_FILE).read_text(encoding="utf-8")
    assert "**confirmatory**" in report and "hashed again and match" in report
    assert (sealed.seal / UNBLINDING_LOG_NAME).is_file()


def _tamper_receipt(files: Files) -> None:
    receipts = _load(files.seal / RECEIPTS_FILE)
    receipts[0]["seed"] += 1
    _write(files.seal / RECEIPTS_FILE, receipts)


def _tamper_manifest(files: Files) -> None:
    manifest = _load(files.seal / SEAL_FILE)
    manifest["software_rung_digest"] = "ab" * 32
    _write(files.seal / SEAL_FILE, manifest)


def _tamper_calibration(files: Files) -> None:
    document = _load(files.calibration)
    document["measurements"][0]["value"] += 1.0
    _write(files.calibration, document)


def _tamper_plant(files: Files) -> None:
    context = _load(files.seal / PLANT_FILE) | {"plant": "grip_driven_shaft"}
    _write(files.seal / PLANT_FILE, context)


def _tamper_conditions(files: Files) -> None:
    setup = _load(files.seal / SETUP_FILE)
    setup["conditions"]["long"]["club_length_m"] += 0.01
    _write(files.seal / SETUP_FILE, setup)


def _tamper_bounds(files: Files) -> None:
    setup = _load(files.seal / SETUP_FILE)
    setup["fit_settings"]["bounds"]["release_gain"][1] += 0.5
    _write(files.seal / SETUP_FILE, setup)


def _tamper_samples(files: Files) -> None:
    setup = _load(files.seal / SETUP_FILE)
    _write(files.seal / SETUP_FILE, setup | {"samples": setup["samples"] + 1})


def _remove_seal(files: Files) -> None:
    (files.seal / SEAL_FILE).unlink()


def _tamper_export(files: Files) -> None:
    (files.exports / "monitor.csv").write_bytes(b"changed")


@pytest.mark.parametrize(
    "damage",
    [
        _tamper_receipt,
        _tamper_manifest,
        _tamper_calibration,
        _tamper_plant,
        _tamper_conditions,
        _tamper_bounds,
        _tamper_samples,
        _remove_seal,
        _tamper_export,
    ],
)
def test_held_out_data_stays_unread_until_the_seal_verifies(
    sealed: Files,
    damage: Callable[[Files], None],
    opened: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    damage(sealed)
    assert main(sealed.score_args(f"--exports={sealed.exports}")) == 2
    _one_line(capsys)
    assert str(sealed.held_out.resolve()) not in opened
    assert _load(sealed.seal / UNBLINDING_LOG_NAME)["openings"] == []
    assert not sealed.out.exists()


def test_held_out_file_is_opened_only_after_the_seal_and_exports(
    sealed: Files, opened: list[str]
) -> None:
    assert main(sealed.score_args(f"--exports={sealed.exports}")) == 0
    first = opened.index(str(sealed.held_out.resolve()))
    for earlier in (SEAL_FILE, RECEIPTS_FILE):
        assert opened.index(str((sealed.seal / earlier).resolve())) < first
    assert opened.index(str((sealed.exports / "monitor.csv").resolve())) < first


def test_an_unwritable_output_is_refused_before_the_data_is_read(
    sealed: Files, opened: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    sealed.out.mkdir()
    (sealed.out / REPORT_FILE).write_text("old", encoding="utf-8")
    assert main(sealed.score_args()) == 2
    assert "--force" in _one_line(capsys)
    assert str(sealed.held_out.resolve()) not in opened
    assert (sealed.out / REPORT_FILE).read_text(encoding="utf-8") == "old"


# --- verify -------------------------------------------------------------------


def _verify_args(files: Files, *extra: str) -> list[str]:
    """Return the arguments of ``verify`` for what ``score`` wrote."""
    given = files.score_args(*extra)
    given[given.index("score")] = "verify"
    kept = [item for item in given if not item.startswith("--out")]
    return [*kept, f"--scorecard={files.out / SCORECARD_FILE}"]


def _tree(root: Path) -> dict[str, bytes]:
    """Return the content of every file below ``root``."""
    return {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_verify_computes_a_stored_scorecard_again_and_writes_nothing(
    sealed: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(sealed.score_args()) == 0
    before = _tree(sealed.root)
    capsys.readouterr()
    assert main(_verify_args(sealed)) == 0
    out = capsys.readouterr().out
    assert "identical" in out and "recomputed claim tier: validated" in out
    assert _tree(sealed.root) == before


def test_verify_finds_a_scorecard_that_the_files_do_not_give(
    sealed: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(sealed.score_args()) == 0
    path = sealed.out / SCORECARD_FILE
    document = _load(path)
    # Consistent in itself, so that only computing it again can tell.
    document["plant_rules_digest"] = "ab" * 32
    _write(path, document)
    capsys.readouterr()
    assert main(_verify_args(sealed)) == 1
    assert (
        "DIFFERENT" in (out := capsys.readouterr().out) and "plant_rules_digest" in out
    )


def test_verify_refuses_a_seal_made_under_another_ledger(
    sealed: Files, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(sealed.score_args()) == 0
    capsys.readouterr()
    ledger = _load(prerequisites.DEFAULT_LEDGER_PATH)
    (on_path,) = ledger["plant_findings"]["manufactured-test-plant"]
    for entry in ledger["prerequisites"]:
        if entry["finding"] == on_path:
            entry["merge_sha"] = "ab" * 20
    other = _write(sealed.root / "other-ledger.json", ledger)
    monkeypatch.setattr(prerequisites, "DEFAULT_LEDGER_PATH", other)
    assert main(_verify_args(sealed)) == 2
    assert "plant_rules_digest" in _one_line(capsys)


def test_verify_is_never_a_first_reading(
    sealed: Files, opened: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(sealed.score_args()) == 0
    log = sealed.seal / UNBLINDING_LOG_NAME
    kept = log.read_bytes()
    log.unlink()
    capsys.readouterr()
    opened.clear()
    assert main(_verify_args(sealed)) == 2
    assert f"there is no {UNBLINDING_LOG_NAME}" in _one_line(capsys)
    assert str(sealed.held_out.resolve()) not in opened and not log.exists()
    unread = json.loads(kept) | {"openings": [], "records": []}
    log.write_text(json.dumps(unread), encoding="utf-8")
    assert main(_verify_args(sealed)) == 2
    assert "no completed reading" in _one_line(capsys)
    assert str(sealed.held_out.resolve()) not in opened
    log.write_bytes(kept)
    document = _load(sealed.held_out)
    document["measurements"][0]["value"] *= 1.001
    _write(sealed.held_out, document)
    assert main(_verify_args(sealed)) == 2
    assert "no completed reading of this held-out data" in _one_line(capsys)
    assert log.read_bytes() == kept


# --- units, magnitudes, repeated keys and the role of a file ---------------------


@pytest.mark.parametrize("units", [{HAND_SPEED: "mph"}, {}])
def test_kinematics_in_another_unit_are_refused_by_name(
    sealed: Files, units: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    for path in (sealed.calibration, sealed.held_out):
        document = _load(path)
        document["kinematic_units"] = units
        _write(path, document)
        name = "calibration" if path == sealed.calibration else "held_out"
        assert main(_arguments(sealed, name)) == 2
        assert HAND_SPEED in _one_line(capsys)
        if path == sealed.calibration:
            document["kinematic_units"] = {HAND_SPEED: "m/s"}
            _write(path, document)


@pytest.mark.parametrize("value", [1e308, -1e200, 1.1e50, 10**60])
@pytest.mark.parametrize("name", ["calibration", "held_out"])
def test_a_number_no_quantity_can_have_is_refused(
    sealed: Files, name: str, value: float, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _target(sealed, name)
    document = _load(path)
    document["measurements"][0]["value"] = value
    _write(path, document)
    assert main(_arguments(sealed, name)) == 2
    assert "larger than" in _one_line(capsys)


@pytest.mark.parametrize("value", [1e50, -1e49, 1e-300, 5e-324, 0.0])
def test_the_largest_and_smallest_accepted_numbers_give_no_traceback(
    sealed: Files, value: float, capsys: pytest.CaptureFixture[str]
) -> None:
    document = _load(sealed.held_out)
    for part in range(3):
        if part < 2:
            document["measurements"][part * 7]["value"] = value
        else:
            shot = next(iter(document["kinematics"]))
            document["kinematics"][shot][HAND_SPEED] = value
        _write(sealed.held_out, document)
        assert main(sealed.score_args("--force")) in (1, 2)
        assert "Traceback" not in capsys.readouterr().err


@pytest.mark.parametrize("name", ["calibration", "held_out", "bench", "conditions"])
def test_a_repeated_key_is_refused(
    sealed: Files, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _target(sealed, name)
    text = path.read_text(encoding="utf-8")
    key = next(iter(json.loads(text)))
    path.write_text("{" + f'"{key}": null, ' + text.lstrip()[1:], encoding="utf-8")
    assert main(_arguments(sealed, name)) == 2
    assert "repeated key" in _one_line(capsys)


@pytest.mark.parametrize("relabel", [False, True])
def test_held_out_shots_as_calibration_are_refused_before_a_value_is_used(
    files: Files, relabel: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    document = _load(files.held_out)
    for row in document["measurements"]:
        row["value"] = "987.654"  # no number: whoever used it would complain
        if relabel:
            row["split_role"] = "calibration"
    files.calibration = _write(files.root / "wrong.json", document)
    assert main(files.seal_args()) == 2
    error = _one_line(capsys)
    assert "refused before any value is used" in error and "987" not in error
    assert not files.seal.exists()


def test_the_same_reading_again_changes_nothing(sealed: Files) -> None:
    assert main(sealed.score_args()) == 0
    log = (sealed.seal / UNBLINDING_LOG_NAME).read_bytes()
    report = (sealed.out / REPORT_FILE).read_bytes()
    assert main(sealed.score_args("--force")) == 0
    assert (sealed.seal / UNBLINDING_LOG_NAME).read_bytes() == log
    assert (sealed.out / REPORT_FILE).read_bytes() == report


def test_scoring_changed_data_is_exploratory(
    sealed: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(sealed.score_args()) == 0
    document = _load(sealed.held_out)
    document["measurements"][-1]["value"] *= 1.001
    _write(sealed.held_out, document)
    capsys.readouterr()
    assert main(sealed.score_args("--force")) == 1
    assert "evidence use: exploratory" in capsys.readouterr().out
    assert "**exploratory**" in (sealed.out / REPORT_FILE).read_text("utf-8")
    log = _load(sealed.seal / UNBLINDING_LOG_NAME)
    assert [r["evidence_use"] for r in log["records"]] == [
        "confirmatory",
        "exploratory",
    ]


def test_a_held_out_file_that_cannot_be_parsed_is_logged_as_opened(
    sealed: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    good = sealed.held_out.read_bytes()
    sealed.held_out.write_text("{", encoding="utf-8")
    assert main(sealed.score_args()) == 2
    log = _load(sealed.seal / UNBLINDING_LOG_NAME)
    assert len(log["openings"]) == 1 and log["records"] == []
    # Whoever repairs the file has seen it, so a new seal comes too late.
    sealed.held_out.write_bytes(good)
    assert main(sealed.seal_args("--force")) == 0
    capsys.readouterr()
    assert main(sealed.score_args()) == 1
    assert "evidence use: exploratory" in capsys.readouterr().out


def test_scoring_after_a_new_seal_is_exploratory(sealed: Files) -> None:
    assert main(sealed.score_args()) == 0
    log = _load(sealed.seal / UNBLINDING_LOG_NAME)
    assert main(sealed.seal_args("--force")) == 0
    after = _load(sealed.seal / UNBLINDING_LOG_NAME)
    assert len(after["seals"]) == 2 and after["seals"][:1] == log["seals"]
    assert after | {"seals": log["seals"]} == log
    assert main(sealed.score_args("--force")) == 1
    assert "**exploratory**" in (sealed.out / REPORT_FILE).read_text("utf-8")


@pytest.mark.parametrize("text", ["{", "[]", "[" * 100_000])
def test_a_log_that_cannot_be_read_stops_both_phases(
    sealed: Files,
    text: str,
    opened: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = sealed.seal / UNBLINDING_LOG_NAME
    log.write_text(text, encoding="utf-8")
    for arguments in (sealed.score_args(), sealed.seal_args("--force")):
        assert main(arguments) == 2
        _one_line(capsys)
    assert str(sealed.held_out.resolve()) not in opened
    assert log.read_text(encoding="utf-8") == text


def test_an_export_name_that_is_no_file_name_is_refused(
    sealed: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = _load(sealed.data_manifest)
    manifest["exports"][0]["name"] = "monitor\u0000.csv"
    _write(sealed.data_manifest, manifest)
    assert main(sealed.score_args(f"--exports={sealed.exports}")) == 2
    _one_line(capsys)


# --- hostile input --------------------------------------------------------------

_INPUTS = (
    "plan",
    "preregistration",
    "data_manifest",
    "calibration",
    "conditions",
    "fit",
    "bench",
    "held_out",
    "seal/" + SEAL_FILE,
    "seal/" + RECEIPTS_FILE,
    "seal/" + PLANT_FILE,
    "seal/" + SETUP_FILE,
)
_JUNK: tuple[Any, ...] = (None, True, -1, 1e308, 10**400, "", "x\u0000", [], {}, [[]])
_HOSTILE = (
    "",
    "{",
    "[]",
    "{}",
    "null",
    "NaN",
    '"\\ud800"',
    "[" * 100_000,
    '{"a":' * 100 + "1" + "}" * 100,
    " " * 1_000_001,
)


def _target(files: Files, name: str) -> Path:
    if name.startswith("seal/"):
        return files.seal / name.removeprefix("seal/")
    value = getattr(files, name)
    return value[0] if isinstance(value, list) else value


def _arguments(files: Files, name: str) -> list[str]:
    if name == "held_out" or name.startswith("seal/"):
        return files.score_args("--force")
    return files.seal_args("--force")


@pytest.mark.parametrize("name", _INPUTS)
def test_hostile_files_are_refused_in_one_line(
    sealed: Files, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _target(sealed, name)
    for text in _HOSTILE:
        path.write_bytes(text.encode("utf-8"))
        assert main(_arguments(sealed, name)) == 2, text[:40]
        _one_line(capsys)


def _mutate(document: Any, chooser: random.Random) -> Any:
    """Replace, drop or add one node somewhere in ``document``."""
    node, trail = document, []
    while isinstance(node, dict | list) and node and chooser.random() < 0.85:
        key = chooser.choice(list(node) if isinstance(node, dict) else range(len(node)))
        trail.append((node, key))
        node = node[key]
    if not trail:
        return copy.deepcopy(chooser.choice(_JUNK))
    parent, key = trail[-1]
    action = chooser.randrange(3)
    if action == 0:
        del parent[key]
    elif action == 1 and isinstance(parent, dict):
        parent["unexpected"] = 1
    else:
        parent[key] = copy.deepcopy(chooser.choice(_JUNK))
    return document


@pytest.mark.parametrize("name", _INPUTS)
def test_mutated_documents_never_give_a_traceback(
    sealed: Files, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _target(sealed, name)
    original = path.read_text(encoding="utf-8")
    chooser = random.Random(f"mutate {name}")
    for _ in range(25):
        path.write_text(
            json.dumps(_mutate(json.loads(original), chooser)), encoding="utf-8"
        )
        arguments = [*_arguments(sealed, name), f"--out={sealed.root / 'scratch'}"]
        if arguments[2] == "score":
            arguments += [f"--exports={sealed.exports}"]
        assert main(arguments) in (0, 1, 2)
        assert "Traceback" not in capsys.readouterr().err
