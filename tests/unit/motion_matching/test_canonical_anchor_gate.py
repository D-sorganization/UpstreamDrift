"""Tests for E1 Frozen Canonical Anchor & Tolerance Contract (Gate 0, #17921)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching.canonical_anchor_gate import (
    CANONICAL_ANCHOR_RELPATH,
    CANONICAL_ANCHOR_SHA256,
    CANONICAL_SPEC_SHA256,
    DEFAULT_BANDED_TOLERANCES,
    DEFAULT_REPLAY_CHECKPOINTS,
    SWING_EVENT_NAMES,
    VARIANT_SCHEMA_VERSION,
    AnchorOverwriteError,
    BandTolerance,
    BandedToleranceProfile,
    CanonicalAnchorError,
    array_sha256,
    detect_canonical_swing_events,
    evaluate_variant_against_anchor,
    validate_variant_output_path,
    verify_canonical_anchor_integrity,
    verify_canonical_anchor_replay,
    verify_mujoco_limits_off,
    verify_variant_artifact_dict,
)

pytestmark = pytest.mark.unit
ANCHOR_PATH = Path(__file__).resolve().parents[3] / CANONICAL_ANCHOR_RELPATH
VALID_EVENTS = dict(zip(SWING_EVENT_NAMES, DEFAULT_REPLAY_CHECKPOINTS, strict=True))


def _synthetic_swing(n: int = 201) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    t = np.linspace(0.0, 2.0, n)
    theta = np.zeros(n)
    theta[20:110] = -70.0 * (
        1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, 90, endpoint=False))
    )
    theta[110:140] = -140.0 * (1.0 - np.linspace(0.0, 1.0, 30, endpoint=False) ** 2)
    theta[140:] = 80.0 * np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, n - 140))
    rad = np.radians(theta)
    ch = np.column_stack([np.sin(rad), np.zeros(n), -np.cos(rad) + 1.0])
    arm_z = np.interp(
        t, [0.0, 0.2, 0.70, 1.10, 1.40, 2.0], [-0.8, -0.7, 0.0, 0.5, -0.7, 0.4]
    )
    sh = np.tile([0.0, 0.0, 1.4], (n, 1))
    wr = sh + 0.6 * np.column_stack([np.sqrt(1.0 - arm_z**2), np.zeros(n), arm_z])
    return t, {"clubhead": ch, "lead_shoulder": sh, "lead_wrist": wr}


def _passing_deltas() -> dict[str, float]:
    return {
        b.metric: (0.0 if b.is_hard_zero_gate else 0.5 * b.max_abs_delta)
        for b in DEFAULT_BANDED_TOLERANCES.bands
    }


def test_canonical_anchor_integrity_and_tamper_rejection(tmp_path: Path) -> None:
    rec = verify_canonical_anchor_integrity(ANCHOR_PATH)
    assert (rec.bundle_sha256, rec.spec_sha256) == (
        CANONICAL_ANCHOR_SHA256,
        CANONICAL_SPEC_SHA256,
    )
    assert (rec.reference_engine, rec.steps, rec.nv) == ("mujoco", 1650, 47)
    bad = tmp_path / "tampered.npz"
    bad.write_bytes(ANCHOR_PATH.read_bytes() + b"\x00")
    with pytest.raises(CanonicalAnchorError, match="sha256"):
        verify_canonical_anchor_integrity(bad)


def test_array_sha256_normalizes_zero_and_rejects_bad_inputs() -> None:
    assert array_sha256(np.array([0.0, 1.5])) == array_sha256(np.array([-0.0, 1.5]))
    for bad in (
        True,
        np.array([True, False]),
        np.array([np.nan]),
        np.array([np.inf]),
        "x",
    ):
        with pytest.raises(CanonicalAnchorError):
            array_sha256(bad)


def test_detect_canonical_swing_events_order_determinism_and_dbc() -> None:
    t, pts = _synthetic_swing()
    ev1 = detect_canonical_swing_events(
        t,
        clubhead=pts["clubhead"],
        lead_shoulder=pts["lead_shoulder"],
        lead_wrist=pts["lead_wrist"],
    )
    assert ev1 == detect_canonical_swing_events(
        t,
        clubhead=pts["clubhead"],
        lead_shoulder=pts["lead_shoulder"],
        lead_wrist=pts["lead_wrist"],
    )
    assert tuple(ev1.by_name()) == SWING_EVENT_NAMES
    assert 0 == ev1.address.index < ev1.takeaway.index < ev1.lead_arm_parallel.index
    assert ev1.lead_arm_parallel.index < ev1.top.index < ev1.impact.index
    assert abs(ev1.lead_arm_parallel.index - 70) <= 1
    assert abs(ev1.top.index - 110) <= 2 and abs(ev1.impact.index - 140) <= 2
    for kw in (
        {"takeaway_displacement_m": True},
        {"takeaway_displacement_m": float("nan")},
        {"takeaway_displacement_m": -0.01},
        {"height_tol_m": float("inf")},
        {"ball_radius_m": 0.0},
    ):
        with pytest.raises(CanonicalAnchorError):
            detect_canonical_swing_events(
                t,
                clubhead=pts["clubhead"],
                lead_shoulder=pts["lead_shoulder"],
                lead_wrist=pts["lead_wrist"],
                **kw,  # type: ignore[arg-type]
            )
    flat_wrist = pts["lead_shoulder"] + np.array([0.0, 0.0, -0.6])
    with pytest.raises(CanonicalAnchorError, match="lead_arm_parallel"):
        detect_canonical_swing_events(
            t,
            clubhead=pts["clubhead"],
            lead_shoulder=pts["lead_shoulder"],
            lead_wrist=flat_wrist,
        )


@pytest.mark.parametrize(
    "kw",
    [
        {"metric": "", "unit": "rad", "max_abs_delta": 0.1},
        {"metric": "x", "unit": "", "max_abs_delta": 0.1},
        {"metric": "x", "unit": "rad", "max_abs_delta": True},
        {"metric": "x", "unit": "rad", "max_abs_delta": float("nan")},
        {"metric": "x", "unit": "rad", "max_abs_delta": float("inf")},
        {"metric": "x", "unit": "rad", "max_abs_delta": -1e-6},
        {
            "metric": "x",
            "unit": "rad",
            "max_abs_delta": 0.01,
            "is_hard_zero_gate": True,
        },
        {"metric": "x", "unit": "rad", "max_abs_delta": 0.0, "is_hard_zero_gate": 1},
    ],
)
def test_band_tolerance_and_profile_dbc(kw: dict[str, Any]) -> None:
    with pytest.raises(CanonicalAnchorError):
        BandTolerance(**kw)
    with pytest.raises(CanonicalAnchorError):
        BandedToleranceProfile(bands=())
    dup = BandTolerance("m", "rad", 0.1)
    with pytest.raises(CanonicalAnchorError):
        BandedToleranceProfile(bands=(dup, dup))


def test_variant_schema_never_overwrites_anchor_and_fails_closed(
    tmp_path: Path,
) -> None:
    with pytest.raises(AnchorOverwriteError):
        validate_variant_output_path(ANCHOR_PATH, ANCHOR_PATH)
    with pytest.raises(CanonicalAnchorError):
        validate_variant_output_path("", ANCHOR_PATH)
    art = evaluate_variant_against_anchor(
        variant_id="e2-rom-capped-v1",
        controller_mode="rom_capped",
        limits_enabled=True,
        output_path=tmp_path / "e2_rom_v1.json",
        event_indices=VALID_EVENTS,
        measured_deltas=_passing_deltas(),
        anchor_path=ANCHOR_PATH,
    )
    assert (
        art.schema_version == VARIANT_SCHEMA_VERSION
        and art.passed
        and not art.violations
    )
    payload = art.to_dict()
    verify_variant_artifact_dict(payload, anchor_path=ANCHOR_PATH)
    with pytest.raises(CanonicalAnchorError, match="artifact_sha256"):
        verify_variant_artifact_dict(
            {**payload, "artifact_sha256": "0" * 64}, anchor_path=ANCHOR_PATH
        )
    missing_key = {k: v for k, v in payload.items() if k != "variant_id"}
    with pytest.raises(CanonicalAnchorError, match="variant_id"):
        verify_variant_artifact_dict(missing_key, anchor_path=ANCHOR_PATH)
    bad_deltas = {
        **_passing_deltas(),
        "max_rom_violation_rad": 1e-4,
        "clubhead_speed_delta_ms": 2.5,
    }
    bad_art = evaluate_variant_against_anchor(
        variant_id="e2-rom-bad-v1",
        controller_mode="rom_capped",
        limits_enabled=True,
        output_path=tmp_path / "e2_bad.json",
        event_indices=VALID_EVENTS,
        measured_deltas=bad_deltas,
        anchor_path=ANCHOR_PATH,
    )
    assert not bad_art.passed and len(bad_art.violations) == 2
    with pytest.raises(CanonicalAnchorError):
        verify_variant_artifact_dict(
            {**bad_art.to_dict(), "passed": True}, anchor_path=ANCHOR_PATH
        )
    for bad_val in (True, float("nan"), float("inf"), "0.1"):
        with pytest.raises(CanonicalAnchorError):
            evaluate_variant_against_anchor(
                variant_id="e2-bad-delta",
                controller_mode="rom_capped",
                limits_enabled=True,
                output_path=tmp_path / "bad.json",
                event_indices=VALID_EVENTS,
                measured_deltas={**_passing_deltas(), "face_angle_delta_deg": bad_val},
                anchor_path=ANCHOR_PATH,
            )
    with pytest.raises(CanonicalAnchorError, match="limits_enabled"):
        evaluate_variant_against_anchor(
            variant_id="e2-limits-off",
            controller_mode="rom_capped",
            limits_enabled=False,
            output_path=tmp_path / "bad2.json",
            event_indices=VALID_EVENTS,
            measured_deltas=_passing_deltas(),
            anchor_path=ANCHOR_PATH,
        )


def test_mujoco_canonical_anchor_bit_exact_replay_and_events_gate() -> None:
    mj = pytest.importorskip("mujoco")
    if not isinstance(getattr(mj, "MjModel", None), type):
        pytest.skip("MuJoCo stub has no MjModel")
    replay = verify_canonical_anchor_replay(ANCHOR_PATH)
    assert replay.limits_off_verified and replay.bit_exact
    assert replay.max_abs_dq == 0.0 and replay.max_abs_dv == 0.0
    assert replay.bundle_sha256 == CANONICAL_ANCHOR_SHA256

    from src.shared.python.motion_matching.same_input.bundle import InputBundle
    from src.shared.python.motion_matching.same_input.plant import VectorPlant
    from src.tools.swing_report_package.bundle_phases import _body_tracks
    from src.tools.swing_report_package.runner import load_runner_settings

    bundle = InputBundle.load(ANCHOR_PATH)
    plant = VectorPlant("mujoco", bundle.spec_bytes)
    verify_mujoco_limits_off(plant)
    plant._adapter.model.joint(bundle.coordinate_order[6]).limited[0] = 1
    with pytest.raises(CanonicalAnchorError, match="anatomical limits"):
        verify_mujoco_limits_off(plant)

    times, pts, _ = _body_tracks(
        ANCHOR_PATH, "swing", "Driver", dict(load_runner_settings()["phase_bodies"])
    )
    events = detect_canonical_swing_events(
        times,
        clubhead=pts["clubhead"],
        lead_shoulder=pts["lead_shoulder"],
        lead_wrist=pts["lead_wrist"],
    )
    assert events.indices() == VALID_EVENTS
