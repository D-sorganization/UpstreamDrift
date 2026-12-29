"""``ud-sim predict``: a thin headless surface over prediction validation (#17189)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.shared.python.prediction_validation import preregistration as prereg_module
from src.shared.python.prediction_validation import (
    prerequisites as prerequisites_module,
)
from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.manufactured_plant import (
    REFERENCE_CONDITION,
    SUBJECT_PARAMETERS,
    AdaptingGolferPlant,
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.outcome_chain_stages import (
    FlightModelChoice,
)
from src.shared.python.prediction_validation.plant import (
    ParameterEstimate,
    plant_identity,
)
from src.shared.python.prediction_validation.prerequisites import (
    REQUIRED_FINDINGS,
    Prerequisite,
)
from src.shared.python.prediction_validation.schema_validation import (
    validate_document,
)
from src.sim_run import predict_command, predict_inputs
from src.sim_run.cli import main
from tests.unit.prediction_validation.scoring_fixtures import TYPED_BASIS

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SAMPLES = "40"


def _write(path: Path, document: object) -> Path:
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _spec(
    identifier: str = "longer",
    before: dict[str, float] | None = None,
    after: dict[str, float] | None = None,
    **changes: Any,
) -> dict[str, Any]:
    baseline = dict(REFERENCE_CONDITION if before is None else before)
    document = {
        "schema": "ud-intervention-spec/v1",
        "intervention_id": identifier,
        "kind": "shaft_swap",
        "description": "synthetic what-if",
        "baseline_condition": baseline,
        "intervention_condition": {**baseline, "club_length_m": 1.2}
        if after is None
        else after,
        "adaptation_assumption": "fixed_hand_motion",
    }
    return document | changes


def _estimate() -> dict[str, Any]:
    return ParameterEstimate(
        names=SUBJECT_PARAMETERS,
        mean=(9.5, 4.2, 0.02),
        covariance=np.diag(np.square((0.2, 0.15, 0.01))),
        source="least_squares_fit",
        calibration_digest="ab" * 32,
        n_calibration_units=10,
        plant_identity=plant_identity(ManufacturedPlant()),
    ).to_dict()


@pytest.fixture
def files(tmp_path: Path) -> dict[str, str]:
    """Input files of a valid prediction."""
    return {
        "spec": str(_write(tmp_path / "spec.json", _spec())),
        "estimate": str(_write(tmp_path / "estimate.json", _estimate())),
    }


def _run_args(files: dict[str, str], *extra: str) -> list[str]:
    return [
        "predict",
        "run",
        "--plant",
        "manufactured",
        "--intervention",
        files["spec"],
        "--estimate",
        files["estimate"],
        "--samples",
        _SAMPLES,
        *extra,
    ]


def _assert_one_line_error(capsys: pytest.CaptureFixture[str]) -> str:
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("ud-sim predict")
    assert captured.err.count("\n") == 1
    return captured.err


# --- run ---------------------------------------------------------------------


def test_run_writes_a_canonical_receipt(
    files: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(_run_args(files, "--seed", "3", "--population", "test plant")) == 0
    out = capsys.readouterr().out
    receipt = json.loads(out)
    validate_document("prediction-receipt-v1", receipt)
    assert out == json.dumps(receipt, sort_keys=True, indent=2) + "\n"
    assert receipt["status"] == "predicted"
    assert receipt["seed"] == 3
    assert receipt["n_samples"] == int(_SAMPLES)
    assert receipt["calibration_digest"] == "ab" * 32
    assert {c["tier"] for c in receipt["claims"]} == {"experimental"}
    assert receipt["claims"][0]["population"] == "test plant"


def test_run_out_writes_the_file_and_nothing_to_stdout(
    files: dict[str, str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "new" / "receipt.json"
    assert main(_run_args(files, "--out", str(out))) == 0
    assert capsys.readouterr().out == ""
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "predicted"


def test_run_blocked_receipt_is_written_and_exits_one(
    files: dict[str, str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = _spec(adaptation_assumption="reoptimized")
    files["spec"] = str(_write(tmp_path / "blocked.json", spec))
    assert main(_run_args(files)) == 1
    receipt = json.loads(capsys.readouterr().out)
    validate_document("prediction-receipt-v1", receipt)
    assert receipt["status"] == "blocked"
    assert receipt["changes"] == [] and receipt["claims"] == []
    assert receipt["blockers"]


def test_manufactured_plant_requires_an_estimate(
    files: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["predict", "run", "--plant", "manufactured"]
    assert main([*args, "--intervention", files["spec"]]) == 2
    assert "--estimate" in _assert_one_line_error(capsys)


@pytest.mark.parametrize(
    ("role", "text"),
    [
        ("spec", "not json"),
        ("spec", "[]"),
        ("spec", '{"schema": "ud-intervention-spec/v1"}'),
        ("estimate", "not json"),
        ("estimate", "[1, 2]"),
        ("estimate", '{"names": ["a"]}'),
        ("estimate", json.dumps(_estimate() | {"source": ["declared_prior"]})),
        ("estimate", json.dumps(_estimate() | {"mean": "abc"})),
    ],
)
def test_invalid_input_file_exits_two_without_traceback(
    files: dict[str, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    role: str,
    text: str,
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(text, encoding="utf-8")
    files[role] = str(bad)
    assert main(_run_args(files)) == 2
    _assert_one_line_error(capsys)


def test_missing_file_and_too_few_samples_exit_two(
    files: dict[str, str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(_run_args(files, "--samples", "2")) == 2
    assert "n_samples" in _assert_one_line_error(capsys)
    files["spec"] = str(tmp_path / "absent.json")
    assert main(_run_args(files)) == 2
    _assert_one_line_error(capsys)


# --- grip-driven shaft -------------------------------------------------------


@pytest.mark.parametrize("club", ["driver", "iron_7"])
def test_grip_driven_receipt_is_blocked_without_simulating(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    club: str,
) -> None:
    from src.shared.python.prediction_validation.outcome_chain import (
        GripDrivenShaftPlant,
    )

    def refuse(*_: object) -> None:
        raise AssertionError("a blocked prediction must not simulate")

    monkeypatch.setattr(GripDrivenShaftPlant, "simulate", refuse)
    condition = {"shaft_stiffness_scale": 1.0, "shaft_mass_kg": 0.065}
    spec = _spec(before=condition, after=condition | {"shaft_stiffness_scale": 0.8})
    path = _write(tmp_path / "shaft.json", spec)
    args = ["predict", "run", "--plant", "grip_driven_shaft", "--club", club]
    assert main([*args, "--intervention", str(path)]) == 1
    receipt = json.loads(capsys.readouterr().out)
    validate_document("prediction-receipt-v1", receipt)
    assert receipt["status"] == "blocked"
    assert receipt["parameter_source"] == "declared_prior"
    assert receipt["changes"] == [] and receipt["claims"] == []
    assert receipt["seed"] is None and receipt["n_samples"] is None
    assert any("UD-L-19" in blocker for blocker in receipt["blockers"])


def test_flight_model_choices_match_the_package() -> None:
    assert set(predict_command.FLIGHT_MODELS) == {m.value for m in FlightModelChoice}
    assert predict_command.FLIGHT_MODELS[0] == "waterloo_penner"


def test_help_says_the_grip_track_is_synthetic(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["predict", "run", "--help"])
    assert exit_info.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "synthetic demonstration input, not a measured swing" in text
    assert "blocked" in text


# --- sweep -------------------------------------------------------------------


def _sweep_args(files: dict[str, str], path: Path) -> list[str]:
    args = ["predict", "sweep", "--plant", "manufactured", "--samples", _SAMPLES]
    return [*args, "--estimate", files["estimate"], "--interventions", str(path)]


def test_sweep_has_one_receipt_per_point_and_one_calibration(
    files: dict[str, str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    second = {**REFERENCE_CONDITION, "club_length_m": 1.25}
    path = _write(tmp_path / "s.json", [_spec("a"), _spec("b", after=second)])
    assert main(_sweep_args(files, path)) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["schema"] == "ud-prediction-sweep/v1"
    assert document["calibration_digest"] == "ab" * 32
    assert document["parameter_source"] == "least_squares_fit"
    receipts = document["receipts"]
    assert [r["intervention"]["intervention_id"] for r in receipts] == ["a", "b"]
    for receipt in receipts:
        validate_document("prediction-receipt-v1", receipt)
        assert receipt["calibration_digest"] == document["calibration_digest"]


def test_sweep_with_a_blocked_point_exits_one(
    files: dict[str, str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocked = _spec("b", adaptation_assumption="reoptimized")
    path = _write(tmp_path / "s.json", [_spec("a"), blocked])
    assert main(_sweep_args(files, path)) == 1
    receipts = json.loads(capsys.readouterr().out)["receipts"]
    assert [r["status"] for r in receipts] == ["predicted", "blocked"]


@pytest.mark.parametrize("document", [{}, [], [_spec("a"), _spec("a")], [1]])
def test_sweep_refuses_bad_lists(
    files: dict[str, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    document: object,
) -> None:
    path = _write(tmp_path / "s.json", document)
    assert main(_sweep_args(files, path)) == 2
    _assert_one_line_error(capsys)


@pytest.mark.parametrize(
    "odd",
    [
        {"calibration_digest": "cd" * 32, "parameter_source": "least_squares_fit"},
        {"calibration_digest": "ab" * 32, "parameter_source": "declared_prior"},
    ],
)
def test_sweep_refuses_receipts_that_do_not_share_the_estimate(
    odd: dict[str, str],
) -> None:
    estimate = ParameterEstimate.from_dict(_estimate())
    good = SimpleNamespace(
        calibration_digest=estimate.calibration_digest,
        parameter_source=estimate.source,
    )
    with pytest.raises(ContractError):
        predict_command.require_one_estimate((good, SimpleNamespace(**odd)), estimate)


# --- self-check --------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["markdown", "json"])
def test_self_check_prints_the_scorecard(
    capsys: pytest.CaptureFixture[str], fmt: str
) -> None:
    assert main(["predict", "self-check", "--format", fmt]) == 0
    captured = capsys.readouterr()
    if fmt == "json":
        assert json.loads(captured.out)["evidence_rung"] == "synthetic"
    else:
        assert captured.out.startswith("# Prediction Scorecard")
        assert "Synthetic data" in captured.out
    assert "not tested here" in captured.err


def test_self_check_exits_one_when_the_rung_is_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from src.shared.python.prediction_validation import synthetic_validation

    def refuse(_: object) -> None:
        raise ScoringRefusedError("the software rung is failed")

    monkeypatch.setattr(synthetic_validation, "require_software_rung_passed", refuse)
    assert main(["predict", "self-check"]) == 1
    captured = capsys.readouterr()
    assert captured.out.startswith("# Prediction Scorecard")
    assert "the software rung is failed" in captured.err


# --- pre-registration --------------------------------------------------------
# Every signing test works on copies in ``tmp_path``. The committed path is
# redirected first, so a broken guard could not touch the committed document.


@pytest.fixture
def committed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect the committed pre-registration to a draft copy."""
    path = tmp_path / "committed.json"
    path.write_bytes(prereg_module.DEFAULT_PREREGISTRATION_PATH.read_bytes())
    document = json.loads(path.read_text(encoding="utf-8"))
    document["sign_off"] = {
        "status": "draft",
        "signed_by": None,
        "signed_on": None,
        "pinned_digest": None,
    }
    # The owner decides the noise ceilings; without them nothing can be signed.
    ceilings = document["paired_study"]["max_noise_sd"]
    document["paired_study"]["max_noise_sd"] = dict.fromkeys(ceilings, 0.5)
    document["paired_study"]["noise_ceiling_basis"] = dict(TYPED_BASIS)
    _write(path, document)
    monkeypatch.setattr(prereg_module, "DEFAULT_PREREGISTRATION_PATH", path)
    return path


def _sign_args(out: Path, *extra: str) -> list[str]:
    args = ["predict", "preregistration", "sign", "--signed-by", "Rowan Achterberg"]
    return [*args, "--signed-on", "2026-01-02", "--out", str(out), *extra]


def test_status_of_a_draft(committed: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["predict", "preregistration", "status"]) == 0
    out = capsys.readouterr().out
    assert "state: draft\n" in out
    assert "body_digest: " in out and "protocol_id: " in out
    assert "signed_by" not in out


def test_sign_writes_a_verified_copy_and_leaves_the_source(
    committed: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = committed.read_bytes()
    out = tmp_path / "signed.json"
    assert main(_sign_args(out)) == 0
    assert committed.read_bytes() == before
    capsys.readouterr()
    assert main(["predict", "preregistration", "status", "--path", str(out)]) == 0
    text = capsys.readouterr().out
    assert "state: signed\n" in text and "pin: verified\n" in text
    assert "signed_by: Rowan Achterberg\n" in text
    assert "signed_on: 2026-01-02\n" in text


def test_status_of_an_edited_signed_document_exits_one(
    committed: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "signed.json"
    assert main(_sign_args(out)) == 0
    document = json.loads(out.read_text(encoding="utf-8"))
    document["interval_level"] /= 2.0
    _write(out, document)
    capsys.readouterr()
    assert main(["predict", "preregistration", "status", "--path", str(out)]) == 1
    assert "pin: NOT verified" in capsys.readouterr().out


@pytest.mark.parametrize("spelling", ["plain", "dotted", "symlink"])
def test_sign_refuses_the_committed_path_without_in_place(
    committed: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    spelling: str,
) -> None:
    before = committed.read_bytes()
    target = committed
    if spelling == "dotted":
        (tmp_path / "sub").mkdir()
        target = tmp_path / "sub" / ".." / committed.name
    elif spelling == "symlink":
        target = tmp_path / "link.json"
        target.symlink_to(committed)
    assert main(_sign_args(target)) == 2
    assert "--in-place" in _assert_one_line_error(capsys)
    assert committed.read_bytes() == before


def test_sign_in_place_is_explicit(committed: Path) -> None:
    assert main(_sign_args(committed, "--in-place")) == 0
    assert prereg_module.load_preregistration().is_signed


@pytest.mark.parametrize("text", ["[]", "not json"])
def test_sign_and_status_refuse_a_malformed_document(
    committed: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(text, encoding="utf-8")
    out = tmp_path / "out.json"
    assert main(_sign_args(out, "--path", str(bad))) == 2
    _assert_one_line_error(capsys)
    assert not out.exists()
    assert main(["predict", "preregistration", "status", "--path", str(bad)]) == 2
    _assert_one_line_error(capsys)


def test_sign_refuses_a_bad_date(
    committed: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out.json"
    args = _sign_args(out)
    args[args.index("2026-01-02")] = "2 January"
    assert main(args) == 2
    _assert_one_line_error(capsys)
    assert not out.exists()


def test_sign_help_reserves_signing_for_the_owner(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        main(["predict", "preregistration", "sign", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "repository owner's act" in text
    assert "no automated agent may run it" in text


# --- import boundary ---------------------------------------------------------


@pytest.mark.headless_safe
def test_importing_the_cli_loads_no_prediction_or_physics_module() -> None:
    program = (
        "import sys; import src.sim_run.cli; "
        "bad = [m for m in sys.modules if 'prediction_validation' in m or "
        "m.partition('.')[0] in ('PyQt6', 'matplotlib', 'mujoco')]; "
        "sys.stdout.write(repr(bad))"
    )
    result = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        timeout=50,
        check=True,
        cwd=str(_REPO_ROOT),
    )
    assert result.stdout.splitlines()[-1] == "[]"


# --- MCP ---------------------------------------------------------------------


def test_mcp_tool_returns_the_receipt_and_refuses_bad_input(
    tmp_path: Path,
) -> None:
    from src.sim_run.mcp import SimulationMcpServer
    from src.sim_run.store import SimulationRunStore

    server = SimulationMcpServer(store=SimulationRunStore(tmp_path / "runs"))
    request = {
        "plant": "manufactured",
        "intervention": _spec(),
        "estimate": _estimate(),
        "samples": int(_SAMPLES),
    }

    def call(body: dict[str, Any]) -> dict[str, Any]:
        envelope = server.invoke_tool("predict_intervention", {"request": body})
        return json.loads(envelope["content"][0]["text"])

    record = call(request)
    assert record["status"] == "succeeded"
    assert "predicted" in json.dumps(record["delivery"])
    refused = call(request | {"samples": 10**9})
    assert refused["status"] == "failed"
    assert "samples" in refused["error"]["message"]


# --- hostile documents (review R2, finding 6) --------------------------------

_HOSTILE = {
    "nest": '{"kind": ' + "[" * 3000 + "]" * 3000 + "}",
    "nest-unclosed": "[" * 5000,
    "bigint": '{"seed": ' + "9" * 5000 + "}",
    "overflowing-int": '{"seed": ' + "9" * 400 + "}",
    "oversized": '{"a": "' + "x" * 2_000_000 + '"}',
    "surrogate": '{"a": "\\ud800"}',
    "quotes": '"' + '\\"' * 200_000,
}


@pytest.mark.parametrize("role", ["spec", "estimate", "noise", "sweep"])
@pytest.mark.parametrize("case", sorted(_HOSTILE))
def test_hostile_document_exits_two(
    files: dict[str, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    case: str,
    role: str,
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(_HOSTILE[case], encoding="utf-8")
    if role == "sweep":
        args = _sweep_args(files, bad)
    elif role == "noise":
        args = _run_args(files, "--noise-model", str(bad))
    else:
        args = _run_args(files | {role: str(bad)})
    assert main(args) == 2
    _assert_one_line_error(capsys)


@pytest.mark.parametrize("case", sorted(_HOSTILE))
def test_hostile_preregistration_exits_two(
    committed: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    case: str,
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(_HOSTILE[case], encoding="utf-8")
    out = tmp_path / "out.json"
    assert main(["predict", "preregistration", "status", "--path", str(bad)]) == 2
    _assert_one_line_error(capsys)
    assert main(_sign_args(out, "--path", str(bad))) == 2
    _assert_one_line_error(capsys)
    assert not out.exists()


def test_too_many_samples_exit_two(
    files: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(_run_args(files, "--samples", str(10**15))) == 2
    assert "samples" in _assert_one_line_error(capsys)


# --- output paths (review R2, finding 8) -------------------------------------


def test_out_refuses_an_existing_file_without_force(
    files: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    out = Path(files["spec"])
    before = out.read_bytes()
    assert main(_run_args(files, "--out", str(out))) == 2
    assert "--force" in _assert_one_line_error(capsys)
    assert out.read_bytes() == before
    assert main(_run_args(files, "--out", str(out), "--force")) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "predicted"
    assert not list(out.parent.glob("*.tmp"))


def test_sweep_out_refuses_an_existing_file_without_force(
    files: dict[str, str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path / "s.json", [_spec("a")])
    args = [*_sweep_args(files, path), "--out", str(path)]
    assert main(args) == 2
    assert "--force" in _assert_one_line_error(capsys)
    assert main([*args, "--force"]) == 0


def test_force_never_replaces_a_device(
    files: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(_run_args(files, "--out", "/dev/null", "--force")) == 2
    assert "regular file" in _assert_one_line_error(capsys)


@pytest.mark.parametrize("spelling", ["plain", "dotted", "symlink", "hardlink"])
@pytest.mark.parametrize("command", ["run", "sweep"])
def test_predictions_never_write_the_committed_document(
    files: dict[str, str],
    committed: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
    spelling: str,
) -> None:
    before = committed.read_bytes()
    target = committed
    if spelling == "dotted":
        (tmp_path / "sub").mkdir()
        target = tmp_path / "sub" / ".." / committed.name
    elif spelling == "symlink":
        target = tmp_path / "link.json"
        target.symlink_to(committed)
    elif spelling == "hardlink":
        target = tmp_path / "hard.json"
        target.hardlink_to(committed)
    args = _run_args(files)
    if command == "sweep":
        args = _sweep_args(files, _write(tmp_path / "s.json", [_spec("a")]))
    assert main([*args, "--out", str(target), "--force"]) == 2
    assert "committed" in _assert_one_line_error(capsys)
    assert committed.read_bytes() == before


def test_sign_out_needs_force_for_an_existing_file(
    committed: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "existing.json"
    out.write_text("keep", encoding="utf-8")
    assert main(_sign_args(out)) == 2
    assert "--force" in _assert_one_line_error(capsys)
    assert out.read_text(encoding="utf-8") == "keep"
    assert main(_sign_args(out, "--force")) == 0


def test_force_does_not_sign_the_committed_document(
    committed: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = committed.read_bytes()
    assert main(_sign_args(committed, "--force")) == 2
    _assert_one_line_error(capsys)
    assert committed.read_bytes() == before


def test_sign_in_place_requires_the_committed_source(
    committed: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = committed.read_bytes()
    other = tmp_path / "other.json"
    other.write_bytes(before)
    assert main(_sign_args(committed, "--in-place", "--path", str(other))) == 2
    assert "committed" in _assert_one_line_error(capsys)
    assert committed.read_bytes() == before


def test_sign_in_place_through_a_symlink_keeps_the_link(
    committed: Path, tmp_path: Path
) -> None:
    link = tmp_path / "link.json"
    link.symlink_to(committed)
    assert main(_sign_args(link, "--in-place")) == 0
    assert link.is_symlink()
    assert prereg_module.load_preregistration().is_signed


def test_a_failed_write_leaves_the_old_file_and_no_temporary(
    files: dict[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "receipt.json"
    out.write_text("old", encoding="utf-8")

    def fail(*_: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("os.replace", fail)
    assert main(_run_args(files, "--out", str(out), "--force")) == 2
    _assert_one_line_error(capsys)
    assert out.read_text(encoding="utf-8") == "old"
    assert not list(tmp_path.glob("*.tmp"))


# --- noise model -------------------------------------------------------------

_NOISE = {
    "shots_baseline": 3,
    "shots_intervention": 5,
    "repeatability_sd": {"club_speed": 0.5},
}


def _intervals(receipt: dict[str, Any]) -> dict[str, Any]:
    return {c["quantity"]: c["predictive_interval"] for c in receipt["changes"]}


@pytest.mark.parametrize("command", ["run", "sweep"])
def test_noise_model_gives_predictive_intervals(
    files: dict[str, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    noise = str(_write(tmp_path / "noise.json", _NOISE))
    args = _run_args(files)
    if command == "sweep":
        args = _sweep_args(files, _write(tmp_path / "s.json", [_spec("a")]))
    assert main([*args, "--noise-model", noise]) == 0
    document = json.loads(capsys.readouterr().out)
    receipt = document["receipts"][0] if command == "sweep" else document
    validate_document("prediction-receipt-v1", receipt)
    assert receipt["noise_model"] == _NOISE
    intervals = _intervals(receipt)
    assert intervals.pop("club_speed") is not None
    assert set(intervals.values()) == {None}


_BAD_NOISE: list[object] = [
    [],
    {},
    _NOISE | {"extra": 1},
    _NOISE | {"shots_baseline": 0},
    _NOISE | {"shots_baseline": 1.5},
    _NOISE | {"shots_intervention": True},
    _NOISE | {"repeatability_sd": {}},
    _NOISE | {"repeatability_sd": []},
    _NOISE | {"repeatability_sd": {"club_speed": -1.0}},
    _NOISE | {"repeatability_sd": {"club_speed": "1"}},
    _NOISE | {"repeatability_sd": {"side_spin": 1.0}},
    _NOISE | {"repeatability_sd": {"hip_torque": 1.0}},
]


@pytest.mark.parametrize("document", _BAD_NOISE)
def test_bad_noise_model_exits_two(
    files: dict[str, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    document: object,
) -> None:
    noise = str(_write(tmp_path / "noise.json", document))
    assert main(_run_args(files, "--noise-model", noise)) == 2
    _assert_one_line_error(capsys)


def test_mcp_accepts_a_noise_model_and_refuses_hostile_requests(
    tmp_path: Path,
) -> None:
    from src.sim_run.mcp import SimulationMcpServer
    from src.sim_run.store import SimulationRunStore

    server = SimulationMcpServer(store=SimulationRunStore(tmp_path / "runs"))
    request = {
        "plant": "manufactured",
        "intervention": _spec(),
        "estimate": _estimate(),
        "samples": int(_SAMPLES),
    }

    def call(body: object) -> dict[str, Any]:
        envelope = server.invoke_tool("predict_intervention", {"request": body})
        return json.loads(envelope["content"][0]["text"])

    record = call(request | {"noise_model": _NOISE})
    assert record["delivery"]["value"]["noise_model"] == _NOISE
    deep: object = []
    for _ in range(3000):
        deep = [deep]
    for hostile in (
        request | {"population": deep},
        request | {"seed": 10**5000},
        request | {"seed": float("nan")},
        request | {"population": "x" * 2_000_000},
        request | {"population": "\ud800"},
        "not an object",
        [1],
    ):
        refused = call(hostile)
        assert refused["status"] == "failed", refused
        assert "\n" not in refused["error"]["message"]


# --- synchronous plants (review R2, finding 5) -------------------------------


def _resolved_prerequisites() -> tuple[Prerequisite, ...]:
    return tuple(
        Prerequisite(
            finding=finding,
            title="resolved in this test only",
            status="resolved",
            fix_reference="#1",
            merge_sha="a" * 40,
            tests=("tests/test_fixture.py",),
            note="test fixture",
        )
        for finding in REQUIRED_FINDINGS
    )


def _shaft_request() -> dict[str, Any]:
    condition = {"shaft_stiffness_scale": 1.0, "shaft_mass_kg": 0.065}
    after = condition | {"shaft_stiffness_scale": 0.8}
    return {
        "plant": "grip_driven_shaft",
        "intervention": _spec(before=condition, after=after),
    }


@pytest.fixture
def no_simulation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail if the slow plant is ever simulated."""
    from src.shared.python.prediction_validation.outcome_chain import (
        GripDrivenShaftPlant,
    )

    def refuse(*_: object) -> None:
        raise AssertionError("no simulation may start inside a request")

    monkeypatch.setattr(GripDrivenShaftPlant, "simulate", refuse)


def test_slow_plant_is_refused_in_a_request_once_unblocked(
    no_simulation: None,
) -> None:
    assert predict_inputs.SYNCHRONOUS_PLANTS == ("manufactured",)
    with pytest.raises(ContractError, match="ud-sim predict run"):
        predict_inputs.receipt_from_request(
            _shaft_request(), prerequisites=_resolved_prerequisites()
        )


def test_slow_plant_is_still_answered_when_blocked(no_simulation: None) -> None:
    receipt = predict_inputs.receipt_from_request(_shaft_request())
    assert receipt["status"] == "blocked"


def test_mcp_refuses_the_unblocked_slow_plant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_simulation: None
) -> None:
    from src.sim_run.mcp import SimulationMcpServer
    from src.sim_run.store import SimulationRunStore

    resolved = _resolved_prerequisites()
    monkeypatch.setattr(prerequisites_module, "load_prerequisites", lambda: resolved)
    server = SimulationMcpServer(store=SimulationRunStore(tmp_path / "runs"))
    envelope = server.invoke_tool("predict_intervention", {"request": _shaft_request()})
    record = json.loads(envelope["content"][0]["text"])
    assert record["status"] == "failed"
    assert "ud-sim predict run" in record["error"]["message"]


# --- server faults (review R2, finding 9) ------------------------------------


@pytest.mark.parametrize(
    ("module", "attribute", "plant"),
    [
        (prerequisites_module, "DEFAULT_LEDGER_PATH", "grip_driven_shaft"),
        (prereg_module, "DEFAULT_PREREGISTRATION_PATH", "manufactured"),
    ],
)
def test_mcp_does_not_leak_server_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    module: object,
    attribute: str,
    plant: str,
) -> None:
    from src.sim_run.mcp import SimulationMcpServer
    from src.sim_run.store import SimulationRunStore

    monkeypatch.setattr(module, attribute, tmp_path / "secret" / "missing.json")
    request = _shaft_request()
    if plant == "manufactured":
        request = {"plant": plant, "intervention": _spec(), "estimate": _estimate()}
    server = SimulationMcpServer(store=SimulationRunStore(tmp_path / "runs"))
    envelope = server.invoke_tool("predict_intervention", {"request": request})
    record = json.loads(envelope["content"][0]["text"])
    assert record["status"] == "failed"
    text = record["error"]["message"]
    assert "secret" not in text and str(tmp_path) not in text
    assert "server" in text


def _other_plant_estimate() -> dict[str, Any]:
    """A fit that belongs to another configuration of the manufactured plant."""
    other = AdaptingGolferPlant(length_sensitivity=1.0, head_mass_sensitivity=0.0)
    estimate = _estimate() | {"plant_identity": plant_identity(other)}
    return estimate


@pytest.mark.parametrize("command", ["run", "sweep"])
def test_estimate_of_another_plant_is_blocked(
    files: dict[str, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    other = _write(tmp_path / "other.json", _other_plant_estimate())
    files["estimate"] = str(other)
    args = _run_args(files)
    if command == "sweep":
        args = _sweep_args(files, _write(tmp_path / "s.json", [_spec("a")]))
    assert main(args) == 1
    document = json.loads(capsys.readouterr().out)
    receipt = document["receipts"][0] if command == "sweep" else document
    assert receipt["status"] == "blocked" and receipt["changes"] == []
    assert "fitted on plant" in receipt["blockers"][0]


def test_mcp_blocks_an_estimate_of_another_plant(tmp_path: Path) -> None:
    from src.sim_run.mcp import SimulationMcpServer
    from src.sim_run.store import SimulationRunStore

    server = SimulationMcpServer(store=SimulationRunStore(tmp_path / "runs"))
    request = {
        "plant": "manufactured",
        "intervention": _spec(),
        "estimate": _other_plant_estimate(),
    }
    envelope = server.invoke_tool("predict_intervention", {"request": request})
    receipt = json.loads(envelope["content"][0]["text"])["delivery"]["value"]
    assert receipt["status"] == "blocked" and receipt["changes"] == []
    assert "fitted on plant" in receipt["blockers"][0]


# --- envelope outside the delivery (M14, #17189) -----------------------------


def _mcp_predict(tmp_path: Path, request: dict[str, Any]) -> dict[str, Any]:
    from src.sim_run.mcp import SimulationMcpServer
    from src.sim_run.store import SimulationRunStore

    server = SimulationMcpServer(store=SimulationRunStore(tmp_path / "runs"))
    envelope = server.invoke_tool("predict_intervention", {"request": request})
    return json.loads(envelope["content"][0]["text"])


def _blocked_request(**spec_changes: Any) -> dict[str, Any]:
    return {
        "plant": "manufactured",
        "intervention": _spec(**spec_changes),
        "estimate": _other_plant_estimate(),
    }


def test_mcp_envelope_says_a_prediction_is_blocked(tmp_path: Path) -> None:
    record = _mcp_predict(tmp_path, _blocked_request())
    receipt = record["delivery"]["value"]
    assert record["status"] == "succeeded"
    assert receipt["blockers"]
    assert record["prediction"] == {
        "status": "blocked",
        "blockers": receipt["blockers"],
        "blockers_truncated": False,
    }


def test_mcp_envelope_says_a_spilled_prediction_is_blocked(tmp_path: Path) -> None:
    record = _mcp_predict(tmp_path, _blocked_request(description="x" * 70_000))
    assert record["status"] == "succeeded"
    assert record["delivery"]["encoding"] == "artifact"
    assert record["prediction"]["status"] == "blocked"
    assert "fitted on plant" in record["prediction"]["blockers"][0]


def test_mcp_envelope_says_a_prediction_is_predicted(tmp_path: Path) -> None:
    request = {
        "plant": "manufactured",
        "intervention": _spec(),
        "estimate": _estimate(),
        "samples": int(_SAMPLES),
    }
    record = _mcp_predict(tmp_path, request)
    assert record["prediction"] == {
        "status": "predicted",
        "blockers": [],
        "blockers_truncated": False,
    }


def test_envelope_summary_of_blockers_is_bounded() -> None:
    # Requests are validated, so no public route yields an over-long blocker;
    # the bound guards the envelope against a later one that echoes free text.
    from src.sim_run import agent_capabilities as capabilities

    limit = capabilities._SUMMARY_BLOCKER_CHARS
    many = [f"blocker {n}" for n in range(capabilities._SUMMARY_BLOCKERS + 1)]
    for blockers in (["b" * (limit + 1)], many):
        fields = capabilities._prediction_fields(
            {"status": "blocked", "blockers": blockers}
        )
        summary = fields["prediction"]
        assert summary["blockers_truncated"] is True
        assert len(summary["blockers"]) <= capabilities._SUMMARY_BLOCKERS
        assert all(len(text) <= limit for text in summary["blockers"])
        assert summary["blockers"][0] == blockers[0][:limit]


def test_other_and_failed_envelopes_have_no_prediction_block(tmp_path: Path) -> None:
    from src.sim_run.agent_capabilities import run_agent_capability

    common = {
        "schema",
        "schema_version",
        "run_id",
        "capability_id",
        "status",
        "input_sha256",
        "created_at",
        "completed_at",
        "provenance",
    }
    other = run_agent_capability("native_export_describe", {})
    assert set(other) == common | {"delivery"}
    failed = _mcp_predict(tmp_path, {"plant": "manufactured"})
    assert failed["status"] == "failed"
    assert set(failed) == common | {"error"}
