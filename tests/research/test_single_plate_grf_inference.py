"""Single-force-plate GRF prerequisites (#15776).

The inference recovers the unmeasured foot's ground wrench by Newton-Euler
subtraction from whole-body momentum. Every test builds a manufactured
solution whose true unmeasured wrench is known, so the tolerances check the
algebra and the filter, never a replay of the module's own output.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts.research.proximal_distal_energy.single_plate_grf_inference import (
    cop_pressure_trace,
    external_evidence_boundary,
    infer_unmeasured_foot_wrench,
    plate_identifiability,
    position_noise_force_gain,
)

pytestmark = pytest.mark.scientific

REPO_ROOT = Path(__file__).resolve().parents[2]
G = 9.80665
MASS = 80.0
FS = 500.0
ORIGIN = (0.3, -0.1, 0.0)


def _times(n: int = 501) -> np.ndarray:
    return np.arange(n) / FS


def _manufactured(t: np.ndarray, plate_share: float = 0.6) -> dict[str, np.ndarray]:
    """Smooth CoM and angular momentum, true feet wrenches and the plate signal."""
    w = 2.0 * np.pi * 1.5
    com = np.column_stack(
        (0.05 * np.sin(w * t), 0.02 * np.cos(w * t), 0.95 + 0.01 * np.sin(2 * w * t))
    )
    acc = np.column_stack(
        (
            -0.05 * w**2 * np.sin(w * t),
            -0.02 * w**2 * np.cos(w * t),
            -0.01 * (2 * w) ** 2 * np.sin(2 * w * t),
        )
    )
    h_g = np.column_stack((0.4 * np.sin(w * t), 0.0 * t, 1.2 * np.sin(w * t)))
    dh_g = np.column_stack((0.4 * w * np.cos(w * t), 0.0 * t, 1.2 * w * np.cos(w * t)))
    gravity = np.array((0.0, 0.0, -G))
    total_f = MASS * (acc - gravity)
    arm = com - np.asarray(ORIGIN)
    total_m = np.cross(arm, MASS * (acc - gravity)) + dh_g
    plate = np.hstack((plate_share * total_f, plate_share * total_m))
    plate[:, 3:] += np.cross(np.array((0.0, 0.08, 0.0)), plate[:, :3])
    unmeasured = np.hstack((total_f, total_m)) - plate
    return {"com": com, "h_g": h_g, "plate": plate, "unmeasured": unmeasured}


def test_newton_euler_subtraction_recovers_the_unmeasured_foot_wrench() -> None:
    t = _times()
    case = _manufactured(t)
    result = infer_unmeasured_foot_wrench(
        t,
        case["com"],
        case["plate"],
        MASS,
        angular_momentum_com=case["h_g"],
        origin=ORIGIN,
    )
    inner = slice(25, -25)
    err = np.abs(result.unmeasured_wrench_o[inner] - case["unmeasured"][inner])
    assert err[:, :3].max() < 1e-2 * MASS * G
    assert err[:, 3:].max() < 1e-2 * MASS * G * 0.5
    assert result.filter_provenance.applied
    assert result.plate_filter_provenance == result.filter_provenance


def test_quiet_standing_splits_body_weight_between_the_plate_and_the_other_foot() -> (
    None
):
    t = _times()
    com = np.tile((0.0, 0.0, 0.95), (t.size, 1))
    plate = np.zeros((t.size, 6))
    plate[:, 2] = 0.3 * MASS * G
    foot = np.array((0.1, 0.12, 0.0))
    plate[:, 3:] = np.cross(foot, plate[:, :3])
    result = infer_unmeasured_foot_wrench(t, com, plate, MASS)
    np.testing.assert_allclose(result.unmeasured_wrench_o[:, 2], 0.7 * MASS * G)
    cop = result.unmeasured_cop.cop_m[t.size // 2]
    assert cop is not None
    np.testing.assert_allclose(cop[:2], (-0.1 * 0.3 / 0.7, -0.12 * 0.3 / 0.7))


def test_zero_phase_smoothing_does_not_delay_the_inferred_force_peak() -> None:
    t = _times()
    com = np.tile((0.0, 0.0, 0.95), (t.size, 1))
    com[:, 0] += 0.02 * np.exp(-(((t - 0.5) / 0.04) ** 2))
    plate = np.zeros((t.size, 6))
    plate[:, 2] = 0.5 * MASS * G
    result = infer_unmeasured_foot_wrench(t, com, plate, MASS)
    exact = MASS * np.gradient(np.gradient(com[:, 0], t), t)
    assert np.argmin(result.unmeasured_wrench_o[:, 0]) == np.argmin(exact)


def test_position_noise_gain_matches_a_monte_carlo_propagation() -> None:
    t = _times()
    gain = position_noise_force_gain(t, MASS)
    rng = np.random.default_rng(15776)
    sigma = 1e-3
    base = np.tile((0.0, 0.0, 0.95), (t.size, 1))
    plate = np.zeros((t.size, 6))
    plate[:, 2] = 0.5 * MASS * G
    samples = []
    for _ in range(300):
        com = base + rng.normal(0.0, sigma, base.shape)
        out = infer_unmeasured_foot_wrench(t, com, plate, MASS)
        samples.append(out.unmeasured_wrench_o[t.size // 2, 0])
    observed = float(np.std(samples))
    assert observed == pytest.approx(gain[t.size // 2] * sigma, rel=0.15)
    assert gain.shape == t.shape and np.all(gain > 0.0)


def test_noise_gain_falls_when_the_cutoff_is_lowered() -> None:
    t = _times()
    mid = t.size // 2
    assert (
        position_noise_force_gain(t, MASS, cutoff_hz=6.0)[mid]
        < position_noise_force_gain(t, MASS, cutoff_hz=18.0)[mid]
    )


def test_cop_trace_breaks_when_the_unmeasured_foot_is_unloaded() -> None:
    t = _times()
    com = np.tile((0.0, 0.0, 0.95), (t.size, 1))
    plate = np.zeros((t.size, 6))
    share = np.where((t > 0.4) & (t < 0.6), 1.0, 0.5)
    plate[:, 2] = share * MASS * G
    result = infer_unmeasured_foot_wrench(t, com, plate, MASS)
    trace = result.unmeasured_cop
    assert trace.cop_m[t.size // 2] is None
    assert not trace.in_contact[t.size // 2]
    assert trace.cop_m[10] is not None
    assert trace.cop_segment_id[-1] > trace.cop_segment_id[0]
    assert result.measured_cop.cop_m[t.size // 2] is not None


def test_cop_pressure_trace_reports_the_plate_centre_of_pressure() -> None:
    t = _times(50)
    wrench = np.zeros((t.size, 6))
    wrench[:, 2] = 400.0
    point = np.array((0.2, -0.05, 0.0))
    wrench[:, 3:] = np.cross(point, wrench[:, :3])
    trace = cop_pressure_trace(t, wrench)
    first = trace.cop_m[0]
    assert first is not None
    np.testing.assert_allclose(first, point, atol=1e-12)
    assert set(trace.cop_segment_id) == {0}


def test_one_foot_plate_with_newton_euler_identifies_both_feet() -> None:
    feet = np.array(((0.0, 0.15, 0.0), (0.0, -0.15, 0.0)))
    full = plate_identifiability("one_foot_on_plate", feet)
    point = plate_identifiability(
        "one_foot_on_plate", feet, contact_model="point_force"
    )
    assert (full.rank, full.nullity) == (12, 0)
    assert (point.rank, point.nullity) == (6, 0)


def test_both_feet_on_one_plate_leave_the_split_unidentifiable() -> None:
    feet = np.array(((0.0, 0.15, 0.0), (0.0, -0.15, 0.0)))
    full = plate_identifiability("both_feet_on_plate", feet)
    point = plate_identifiability(
        "both_feet_on_plate", feet, contact_model="point_force"
    )
    assert (full.rank, full.nullity) == (6, 6)
    assert (point.rank, point.nullity) == (5, 1)
    squeeze = np.array((0.0, 1.0, 0.0, 0.0, -1.0, 0.0)) / np.sqrt(2.0)
    assert abs(float(point.right_null_basis[:, 0] @ squeeze)) > 1.0 - 1e-12


def test_external_evidence_boundary_marks_inferred_grf_and_cop_model_internal() -> None:
    boundary = external_evidence_boundary(REPO_ROOT)
    assert boundary["inferred_wrench_evidence"] == "model_internal"
    for topic in ("center_of_pressure", "ground_reaction_force"):
        assert boundary["topics"][topic]["resolution"] != "unsupported_open_gap"
        assert boundary["topics"][topic]["gaps"]


def test_external_evidence_boundary_fails_closed_on_a_tampered_register(
    tmp_path: Path,
) -> None:
    article = "docs/research/proximal_distal_energy_transfer"
    for rel in (
        f"{article}/data/grf_source_reconciliation.json",
        f"{article}/data/external_source_review.json",
        f"{article}/data/claim_audit_registry.json",
        f"{article}/references.bib",
    ):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, target)
    registry = (
        tmp_path
        / "docs/research/proximal_distal_energy_transfer/data/"
        / "grf_source_reconciliation.json"
    )
    record = json.loads(registry.read_text(encoding="utf-8"))
    record["coverage"]["open_gap_count"] += 1
    registry.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="coverage"):
        external_evidence_boundary(tmp_path)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"total_mass_kg": 0.0}, "total_mass_kg"),
        ({"total_mass_kg": float("nan")}, "total_mass_kg"),
        ({"com_position_m": np.zeros((5, 3))}, "com_position_m"),
        ({"plate_wrench_o": np.zeros((501, 5))}, "plate_wrench_o"),
        ({"angular_momentum_com": np.zeros((501, 2))}, "angular_momentum_com"),
        ({"boundary_wrench_o": np.full((501, 6), np.inf)}, "boundary_wrench_o"),
    ],
)
def test_inference_rejects_malformed_inputs(
    kwargs: dict[str, Any], message: str
) -> None:
    t = _times()
    args: dict[str, Any] = {
        "times_s": t,
        "com_position_m": np.zeros((t.size, 3)),
        "plate_wrench_o": np.zeros((t.size, 6)),
        "total_mass_kg": MASS,
    }
    args.update(kwargs)
    with pytest.raises(ValueError, match=message):
        infer_unmeasured_foot_wrench(**args)


def test_identifiability_rejects_unknown_configuration_or_contact_model() -> None:
    feet = np.array(((0.0, 0.15, 0.0), (0.0, -0.15, 0.0)))
    with pytest.raises(ValueError, match="configuration"):
        plate_identifiability("three_plates", feet)
    with pytest.raises(ValueError, match="contact_model"):
        plate_identifiability("one_foot_on_plate", feet, contact_model="soft")
