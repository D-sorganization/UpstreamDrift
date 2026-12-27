"""Cross-engine parity scorecard gate, UD#15794 slice B5/B6 (zero mocks)."""

from __future__ import annotations

import copy
import importlib
import json
import re
import socket
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.physics import parity_scorecard_gate as gate

pytestmark = pytest.mark.unit

CODEOWNERS = Path(__file__).resolve().parents[3] / ".github" / "CODEOWNERS"
WAIVER = {"waiver_issue": 15794, "expires_on_utc": "2027-01-31"}
WAIVER["approved_by_codeowner"] = "@D-sorganization/core-maintainers"
SCHEMA, DANGLING = gate.ScorecardSchemaError, gate.DanglingToleranceRefError
BAD = [True, np.bool_(True), np.nan, np.inf, -np.inf, "1e-9", None, 10**400, 0.0]


def _registry(gravity: object = (0.0, 0.0, -9.80665), **over: object) -> dict:
    rnea = dict.fromkeys(("atol", "rtol", "baseline_atol", "baseline_rtol"), 1e-9)
    cop = {"unit": "m", "atol": 1e-2, "rtol": 0.0, "baseline_atol": 1e-2}
    cop["baseline_rtol"] = 0.0
    tolerances = {"rnea_torque": {"unit": "N*m", **rnea, **over}, "cop": cop}
    return {"frame_id": "z_up_rh", "gravity_m_s2": gravity, "tolerances": tolerances}


def _live(registry: dict | None = None, date: str = "2026-12-16") -> dict:
    reg = _registry() if registry is None else registry
    return gate.validate_tolerance_registry(reg, reference_date_utc=date)


def _matrix(**ground: dict | None) -> dict:
    ok = {"status": "supported", "tolerance_key": "rnea_torque"}
    row = dict.fromkeys(gate.SCORECARD_ENGINES, ok)
    off = {"status": "unsupported"}
    cells = {"drake": {"status": "partial", "tolerance_key": "cop"}, "opensim": off}
    merged: dict = {**row, **cells, "simscape": off, **ground}
    contact = {e: c for e, c in merged.items() if c is not None}
    capabilities = {"instantaneous_dynamics": row, "ground_contact": contact}
    return {"schema_version": "2", "capabilities": capabilities}


@pytest.mark.parametrize(
    "registry",
    [_registry(atol=bad) for bad in BAD]
    + [_registry(unit="mm"), _registry(rtol=-1e-12), _registry(baseline_atol=0.0)]
    + [_registry((0.0, 0.0, -9.80665 + 1e-11)), _registry((0.0, 0.0, True))]
    + [_registry((0.0, -9.80665)), {**_registry(), "frame_id": "y_up_rh"}],
)
def test_registry_contract_breaches_are_rejected(registry: dict) -> None:
    with pytest.raises(gate.ToleranceRegistryContractError):
        _live(registry)


@pytest.mark.parametrize("missing", ["no-waiver", *WAIVER])
@pytest.mark.parametrize("widened", [{"atol": 2e-9}, {"rtol": 2e-9}])
def test_widening_without_a_complete_waiver_is_refused(
    missing: str, widened: dict
) -> None:
    waiver = {k: v for k, v in WAIVER.items() if k != missing}
    extra = {} if missing == "no-waiver" else {"waiver": waiver}
    with pytest.raises(gate.ToleranceWideningError):
        _live(_registry(**widened, **extra))


def test_waived_widening_is_accepted_until_it_expires() -> None:
    live = _live()
    assert type(live["rnea_torque"].atol) is float and live["cop"].rtol == 0.0
    registry = _registry(atol=2e-9, waiver=WAIVER)
    assert _live(registry, "2027-01-31")["rnea_torque"].atol == 2e-9
    with pytest.raises(gate.ExpiredToleranceWaiverError):
        _live(registry, "2027-02-01")


@pytest.mark.parametrize(
    ("text", "ok"),
    [
        ("# c\n\n/src/config/ @org/physics # x\n*.md @org/docs\n", True),
        ("# only comments\n\n", False),
        ("src/config/parity_tolerances.yaml @org/physics\n", False),
        ("/src/ @org/core\nsrc/config/engine_capability_matrix.json\n", False),
    ],
)
def test_codeowners_must_protect_both_configs(
    tmp_path: Path, text: str, ok: bool
) -> None:
    gate.verify_codeowners_protection(CODEOWNERS)
    (tmp_path / "CODEOWNERS").write_text(text, encoding="utf-8")
    if ok:
        owners = gate.verify_codeowners_protection(tmp_path / "CODEOWNERS")
        assert set(owners.values()) == {("@org/physics",)}
        return
    with pytest.raises(gate.MissingCodeownersProtectionError):
        gate.verify_codeowners_protection(tmp_path / "CODEOWNERS")


@pytest.mark.parametrize(
    ("matrix", "error"),
    [
        ({**_matrix(), "schema_version": "2.0.0"}, SCHEMA),
        ({**_matrix(), "schema_version": 2}, SCHEMA),
        (_matrix(simscape=None), SCHEMA),
        (_matrix(drake={"status": "partial"}), DANGLING),
        (_matrix(mujoco={"status": "supported", "tolerance_key": "x"}), DANGLING),
    ],
)
def test_bad_matrix_is_refused(matrix: dict, error: type[Exception]) -> None:
    with pytest.raises(error):
        gate.build_parity_scorecard(matrix, _live())


def test_scorecard_markdown_digest_and_freshness() -> None:
    card = gate.build_parity_scorecard(_matrix(), _live())
    coverage = card["coverage"]
    assert (coverage["mujoco"], coverage["drake"], coverage["opensim"]) == (1, 0.5, 0.5)
    assert all(type(value) is float for value in coverage.values())
    text = gate.render_scorecard_markdown(card)
    assert re.match(r"<!-- scorecard_sha256: [0-9a-f]{64} -->\n", text)
    assert "| ground_contact | supported | partial |" in text
    gate.verify_scorecard_freshness(text, card)
    for drifted in (text + "\n", text.replace("partial", "Partial", 1)):
        with pytest.raises(gate.StaleScorecardDriftError):
            gate.verify_scorecard_freshness(drifted, card)
    flipped = copy.deepcopy(card)
    flipped["coverage"] = dict(reversed(list(coverage.items())))
    coverage["opensim"], flipped["coverage"]["opensim"] = 0.0, -0.0
    render = gate.render_scorecard_markdown
    assert render(card) == render(flipped) != text
    coverage["mujoco"] = np.nan
    with pytest.raises(gate.ScorecardSchemaError):
        render(card)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


def _init_baseline_registry_repo(repo: Path, baseline: dict) -> None:
    (repo / "parity_registry.json").write_text(json.dumps(baseline), encoding="utf-8")
    for cmd in (
        ("init",),
        ("config", "user.email", "test@example.com"),
        ("config", "user.name", "Test"),
        ("add", "parity_registry.json"),
        ("commit", "-m", "baseline"),
        ("update-ref", "refs/remotes/origin/main", "HEAD"),
    ):
        _git(repo, *cmd)


def _validate_git(reg: dict, date: str, repo: Path) -> dict[str, gate.ToleranceEntry]:
    return gate.validate_tolerance_registry(
        reg,
        reference_date_utc=date,
        baseline_git_ref="origin/main",
        registry_rel_path="parity_registry.json",
        repo_root=repo,
    )


@pytest.mark.parametrize(
    "over",
    [
        {"atol": 1e6, "baseline_atol": 1e6},
        {"rtol": 1e6, "baseline_rtol": 1e6},
        {"baseline_atol": 1e6},
    ],
)
def test_raising_both_tolerance_and_ceiling_fails_against_origin_main_baseline(
    tmp_path: Path, over: dict
) -> None:
    """FC-032: PR cannot relax tolerance and ceiling together above origin/main."""
    base_reg = _registry()
    _init_baseline_registry_repo(tmp_path, base_reg)
    pr_reg = _registry(**over)
    with pytest.raises(gate.ToleranceWideningError):
        gate.validate_tolerance_registry(
            pr_reg, reference_date_utc="2026-12-25", baseline_registry=base_reg
        )
    with pytest.raises(gate.ToleranceWideningError):
        _validate_git(pr_reg, "2026-12-25", tmp_path)


def test_baseline_waiver_tightening_and_deletion_rules(tmp_path: Path) -> None:
    """Waived relaxation works until expiry; tightening passes; deletion fails."""
    _init_baseline_registry_repo(tmp_path, _registry())
    waived = _registry(atol=1e6, baseline_atol=1e6, waiver=WAIVER)
    assert _validate_git(waived, "2027-01-31", tmp_path)["rnea_torque"].atol == 1e6
    with pytest.raises(gate.ExpiredToleranceWaiverError):
        _validate_git(waived, "2027-02-01", tmp_path)
    tight = _registry(atol=5e-10, baseline_atol=5e-10)
    assert _validate_git(tight, "2026-12-25", tmp_path)["rnea_torque"].atol == 5e-10
    deleted = _registry()
    del deleted["tolerances"]["rnea_torque"]
    with pytest.raises(gate.ToleranceWideningError):
        _validate_git(deleted, "2026-12-25", tmp_path)


def test_import_makes_no_subprocess_or_network_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Importing parity_scorecard_gate performs zero subprocess or network calls."""

    def _forbid(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"unexpected call at import time: {args} {kwargs}")

    monkeypatch.setattr(subprocess, "run", _forbid)
    monkeypatch.setattr(socket, "create_connection", _forbid)
    importlib.reload(gate)
