"""Tests for E1 Frozen Canonical Anchor & Tolerance Contract (Gate 0, #17921)."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching.canonical_anchor_gate import (
    CANONICAL_ANCHOR_RELPATH,
    CANONICAL_ANCHOR_SHA256,
    CANONICAL_REPLAY_REL_TOL_Q,
    CANONICAL_REPLAY_REL_TOL_V,
    CANONICAL_SPEC_SHA256,
    DEFAULT_BANDED_TOLERANCES,
    DEFAULT_REPLAY_CHECKPOINTS,
    SWING_EVENT_NAMES,
    VARIANT_SCHEMA_VERSION,
    AnchorOverwriteError,
    AnchorReplayReceipt,
    BandTolerance,
    BandedToleranceProfile,
    CanonicalAnchorError,
    VariantEvaluationContext,
    _arrays_bit_identical,
    _artifact_digest,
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
        b.metric: (
            0.0
            if b.is_hard_zero_gate or b.metric == "event_time_delta_s"
            else 0.5 * b.max_abs_delta
        )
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


def test_array_sha256_preserves_signbit_and_rejects_bad_inputs() -> None:
    pos_zero = np.array([0.0, 1.5])
    neg_zero = np.array([-0.0, 1.5])
    assert array_sha256(pos_zero) == array_sha256(np.array([0.0, 1.5]))
    assert array_sha256(pos_zero) != array_sha256(neg_zero)
    assert _arrays_bit_identical(pos_zero, np.array([0.0, 1.5]))
    assert not _arrays_bit_identical(pos_zero, neg_zero)
    for bad in (
        True,
        np.array([True, False]),
        [1.0, True],
        [[0.0, np.bool_(False)]],
        [10**400],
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
        context=VariantEvaluationContext(anchor_path=ANCHOR_PATH),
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
        context=VariantEvaluationContext(anchor_path=ANCHOR_PATH),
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
                context=VariantEvaluationContext(anchor_path=ANCHOR_PATH),
            )
    with pytest.raises(CanonicalAnchorError, match="limits_enabled"):
        evaluate_variant_against_anchor(
            variant_id="e2-limits-off",
            controller_mode="rom_capped",
            limits_enabled=False,
            output_path=tmp_path / "bad2.json",
            event_indices=VALID_EVENTS,
            measured_deltas=_passing_deltas(),
            context=VariantEvaluationContext(anchor_path=ANCHOR_PATH),
        )


def test_mujoco_canonical_anchor_bit_exact_replay_and_events_gate() -> None:
    mj = pytest.importorskip("mujoco")
    if not isinstance(getattr(mj, "MjModel", None), type):
        pytest.skip("MuJoCo stub has no MjModel")
    replay = verify_canonical_anchor_replay(ANCHOR_PATH)
    assert replay.limits_off_verified and replay.repeat_bit_exact
    assert replay.bit_exact == replay.reference_bit_exact
    assert replay.max_rel_dq <= CANONICAL_REPLAY_REL_TOL_Q
    assert replay.max_rel_dv <= CANONICAL_REPLAY_REL_TOL_V
    assert replay.bundle_sha256 == CANONICAL_ANCHOR_SHA256

    from src.shared.python.motion_matching.same_input.bundle import InputBundle
    from src.shared.python.motion_matching.same_input.plant import VectorPlant
    from src.tools.swing_report_package.bundle_phases import _body_tracks
    from src.tools.swing_report_package.runner import load_runner_settings

    bundle = InputBundle.load(ANCHOR_PATH)
    plant = VectorPlant("mujoco", bundle.spec_bytes)
    verify_mujoco_limits_off(plant)
    plant._adapter.model.joint(bundle.coordinate_order[6]).limited[0] = 1
    with pytest.raises(CanonicalAnchorError, match="limits"):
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


def test_p0_1_artifact_key_smuggling_non_rfc_dos_and_resigned_forgery(
    tmp_path: Path,
) -> None:
    art = evaluate_variant_against_anchor(
        variant_id="e2-rom-capped-v1",
        controller_mode="rom_capped",
        limits_enabled=True,
        output_path=tmp_path / "e2_rom_v1.json",
        event_indices=VALID_EVENTS,
        measured_deltas=_passing_deltas(),
        context=VariantEvaluationContext(anchor_path=ANCHOR_PATH),
    )
    payload = art.to_dict()

    # Smuggled extra key even with recomputed digest must fail closed.
    smuggled = {**payload, "extra_smuggled": "evil"}
    smuggled["artifact_sha256"] = _artifact_digest(smuggled)
    with pytest.raises(CanonicalAnchorError):
        verify_variant_artifact_dict(smuggled, anchor_path=ANCHOR_PATH)

    # Non-RFC NaN/Inf must fail closed with CanonicalAnchorError.
    nan_payload = {
        **payload,
        "measured_deltas": {**_passing_deltas(), "face_angle_delta_deg": float("nan")},
    }
    with pytest.raises(CanonicalAnchorError):
        verify_variant_artifact_dict(nan_payload, anchor_path=ANCHOR_PATH)

    # Cyclic structure must raise CanonicalAnchorError (not ValueError/RecursionError).
    cyclic: dict[str, Any] = dict(payload)
    cyc_list: list[Any] = []
    cyc_list.append(cyc_list)
    cyclic["violations"] = cyc_list
    with pytest.raises(CanonicalAnchorError):
        verify_variant_artifact_dict(cyclic, anchor_path=ANCHOR_PATH)

    # Deeply nested payload (> 32) must raise CanonicalAnchorError (not RecursionError).
    deep: Any = "leaf"
    for _ in range(40):
        deep = [deep]
    deep_payload = {**payload, "violations": deep}
    with pytest.raises(CanonicalAnchorError):
        verify_variant_artifact_dict(deep_payload, anchor_path=ANCHOR_PATH)

    # Re-signed forged record: valid SHA-256 over forged passed=True despite violation.
    forged_deltas = {**_passing_deltas(), "max_rom_violation_rad": 0.05}
    forged = {
        **payload,
        "measured_deltas": forged_deltas,
        "passed": True,
        "violations": [],
    }
    forged["artifact_sha256"] = _artifact_digest(forged)
    with pytest.raises(CanonicalAnchorError):
        verify_variant_artifact_dict(forged, anchor_path=ANCHOR_PATH)


def test_p0_2_mode_limit_biconditional_and_unknown_metric_rejection(
    tmp_path: Path,
) -> None:
    # limits_off_anchor with limits_enabled=True is contradictory and must fail.
    with pytest.raises(CanonicalAnchorError, match="limits_enabled"):
        evaluate_variant_against_anchor(
            variant_id="e1-anchor-contradict",
            controller_mode="limits_off_anchor",
            limits_enabled=True,
            output_path=tmp_path / "contradict.json",
            event_indices=VALID_EVENTS,
            measured_deltas=_passing_deltas(),
            context=VariantEvaluationContext(anchor_path=ANCHOR_PATH),
        )

    # limits_off_anchor with limits_enabled=False is valid.
    anchor_art = evaluate_variant_against_anchor(
        variant_id="e1-anchor-valid",
        controller_mode="limits_off_anchor",
        limits_enabled=False,
        output_path=tmp_path / "anchor_ok.json",
        event_indices=VALID_EVENTS,
        measured_deltas=_passing_deltas(),
        context=VariantEvaluationContext(anchor_path=ANCHOR_PATH),
    )
    assert anchor_art.passed and not anchor_art.limits_enabled

    # Unknown metric key in measured_deltas must fail closed instead of dropping.
    with pytest.raises(CanonicalAnchorError, match="unknown"):
        evaluate_variant_against_anchor(
            variant_id="e2-unknown-metric",
            controller_mode="rom_capped",
            limits_enabled=True,
            output_path=tmp_path / "unknown.json",
            event_indices=VALID_EVENTS,
            measured_deltas={**_passing_deltas(), "mystery_metric": 0.0},
            context=VariantEvaluationContext(anchor_path=ANCHOR_PATH),
        )


def test_p0_3_path_confinement_ancestor_traversal_unc_nul_and_symlink(
    tmp_path: Path,
) -> None:
    # Ancestor and descendant overlap with anchor must raise AnchorOverwriteError.
    with pytest.raises(AnchorOverwriteError):
        validate_variant_output_path(ANCHOR_PATH.parent, ANCHOR_PATH)
    with pytest.raises(AnchorOverwriteError):
        validate_variant_output_path(ANCHOR_PATH.parent.parent, ANCHOR_PATH)
    with pytest.raises(AnchorOverwriteError):
        validate_variant_output_path(ANCHOR_PATH / "nested.json", ANCHOR_PATH)

    # Traversal, UNC/device prefixes, NUL bytes, drive-relative, ADS, reserved names.
    for bad_path in (
        tmp_path / ".." / "escape.json",
        "../outside.json",
        r"..\outside.json",
        r"\\server\share\out.json",
        "//server/share/out.json",
        r"\\?\C:\temp\out.json",
        "variant\x00.json",
        "C:relative.json",
        str(tmp_path / "out.json:stream"),
        tmp_path / "CON.json",
        tmp_path / "NUL",
    ):
        with pytest.raises(CanonicalAnchorError):
            validate_variant_output_path(bad_path, ANCHOR_PATH)

    # Explicit allowed_root confines output path strictly.
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    ok = validate_variant_output_path(
        workspace / "variant.json", ANCHOR_PATH, allowed_root=workspace
    )
    assert ok == (workspace / "variant.json").resolve()
    with pytest.raises(CanonicalAnchorError):
        validate_variant_output_path(
            outside / "escape.json", ANCHOR_PATH, allowed_root=workspace
        )

    # Symlink escape outside workspace root (skip only if OS denies symlink creation).
    link_path = workspace / "link_escape.json"
    try:
        link_path.symlink_to(outside / "target.json")
    except OSError:
        return
    with pytest.raises(CanonicalAnchorError):
        validate_variant_output_path(link_path, ANCHOR_PATH, allowed_root=workspace)


def _mock_mujoco_plant(
    *,
    names: tuple[str, ...] = ("j0", "j1"),
    order: tuple[str, ...] | None = None,
    jnt_limited: list[int] | None = None,
    tendon_limited: list[int] | None = None,
    actuator_forcelimited: list[int] | None = None,
    actuator_ctrllimited: list[int] | None = None,
    actuator_actlimited: list[int] | None = None,
) -> Any:
    j_lim = list(jnt_limited if jnt_limited is not None else [0] * len(names))
    t_lim = list(tendon_limited if tendon_limited is not None else [])
    af_lim = list(actuator_forcelimited if actuator_forcelimited is not None else [])
    ac_lim = list(actuator_ctrllimited if actuator_ctrllimited is not None else [])
    aa_lim = list(
        actuator_actlimited
        if actuator_actlimited is not None
        else [0] * max(len(af_lim), len(ac_lim))
    )
    nu = max(len(af_lim), len(ac_lim), len(aa_lim))
    af_lim = af_lim + [0] * (nu - len(af_lim))
    ac_lim = ac_lim + [0] * (nu - len(ac_lim))
    aa_lim = aa_lim + [0] * (nu - len(aa_lim))
    by_name = {
        n: SimpleNamespace(id=i, limited=np.array([j_lim[i]]))
        for i, n in enumerate(names)
    }

    def joint(name: str) -> Any:
        if name not in by_name:
            raise KeyError(name)
        return by_name[name]

    model = SimpleNamespace(
        njnt=len(j_lim),
        jnt_limited=np.array(j_lim),
        ntendon=len(t_lim),
        tendon_limited=np.array(t_lim),
        nu=nu,
        actuator_forcelimited=np.array(af_lim),
        actuator_ctrllimited=np.array(ac_lim),
        actuator_actlimited=np.array(aa_lim),
        joint=joint,
    )
    return SimpleNamespace(
        model=model,
        coordinate_order=names if order is None else order,
    )


def test_p0_4_mujoco_limits_off_audits_full_model() -> None:
    verify_mujoco_limits_off(_mock_mujoco_plant())

    # Unlisted joint with limited=1 across 0..njnt-1.
    with pytest.raises(CanonicalAnchorError):
        verify_mujoco_limits_off(
            _mock_mujoco_plant(
                names=("j0", "j1", "j2"),
                order=("j0", "j1"),
                jnt_limited=[0, 0, 1],
            )
        )
    # Missing / unlisted joint even with all 0 limits.
    with pytest.raises(CanonicalAnchorError):
        verify_mujoco_limits_off(_mock_mujoco_plant(names=("j0", "j1"), order=("j0",)))
    # Duplicate coordinate_order entries.
    with pytest.raises(CanonicalAnchorError):
        verify_mujoco_limits_off(
            _mock_mujoco_plant(names=("j0", "j1"), order=("j0", "j0"))
        )
    # Tendon limit enabled.
    with pytest.raises(CanonicalAnchorError, match="tendon"):
        verify_mujoco_limits_off(_mock_mujoco_plant(tendon_limited=[1]))
    # Actuator force limit enabled.
    with pytest.raises(CanonicalAnchorError, match="actuator"):
        verify_mujoco_limits_off(_mock_mujoco_plant(actuator_forcelimited=[1]))
    # Actuator ctrl limit enabled.
    with pytest.raises(CanonicalAnchorError, match="actuator"):
        verify_mujoco_limits_off(_mock_mujoco_plant(actuator_ctrllimited=[1]))
    # Actuator act limit enabled.
    with pytest.raises(CanonicalAnchorError, match="actuator"):
        verify_mujoco_limits_off(_mock_mujoco_plant(actuator_actlimited=[1]))


def test_p1_overflow_swing_events_zero_at_takeaway_and_frozen_artifact(
    tmp_path: Path,
) -> None:
    # P1-2: huge int OverflowError in _req_float -> CanonicalAnchorError.
    with pytest.raises(CanonicalAnchorError):
        BandTolerance("x", "rad", 10**400)

    # P1-3a: np.diff(t) float64 overflow -> CanonicalAnchorError.
    t_overflow = np.array([-1e308, 1e308, 1.1e308, 1.2e308, 1.3e308])
    pts_5 = np.zeros((5, 3))
    with pytest.raises(CanonicalAnchorError):
        detect_canonical_swing_events(
            t_overflow,
            clubhead=pts_5,
            lead_shoulder=pts_5,
            lead_wrist=pts_5 + np.array([0.0, 0.0, 1.0]),
        )

    # P1-3b: arm_z[tk_i] == 0.0 followed by negative dip then upward crossing at k > tk_i.
    t, pts_full = _synthetic_swing()
    ev_ref = detect_canonical_swing_events(
        t,
        clubhead=pts_full["clubhead"],
        lead_shoulder=pts_full["lead_shoulder"],
        lead_wrist=pts_full["lead_wrist"],
    )
    wr_mod = pts_full["lead_wrist"].copy()
    tk_i = ev_ref.takeaway.index
    wr_mod[tk_i, 2] = pts_full["lead_shoulder"][tk_i, 2]  # arm_z[tk_i] == 0.0
    ev_zero_tk = detect_canonical_swing_events(
        t,
        clubhead=pts_full["clubhead"],
        lead_shoulder=pts_full["lead_shoulder"],
        lead_wrist=wr_mod,
    )
    assert tk_i < ev_zero_tk.lead_arm_parallel.index < ev_zero_tk.top.index

    # P1-4: VariantArtifact mappings are frozen MappingProxyType.
    art = evaluate_variant_against_anchor(
        variant_id="e2-frozen-map",
        controller_mode="rom_capped",
        limits_enabled=True,
        output_path=tmp_path / "frozen.json",
        event_indices=VALID_EVENTS,
        measured_deltas=_passing_deltas(),
        context=VariantEvaluationContext(anchor_path=ANCHOR_PATH),
    )
    assert isinstance(art.event_indices, MappingProxyType)
    assert isinstance(art.measured_deltas, MappingProxyType)
    with pytest.raises(TypeError):
        art.event_indices["address"] = 99  # type: ignore[index]
    with pytest.raises(TypeError):
        art.measured_deltas["face_angle_delta_deg"] = 99.0  # type: ignore[index]
    d = art.to_dict()
    d["measured_deltas"]["face_angle_delta_deg"] = 99.0
    assert art.measured_deltas["face_angle_delta_deg"] != 99.0


def test_replay_rejects_tolerances_looser_than_frozen_constants() -> None:
    for kw in (
        {"rel_tol_q": 1e6},
        {"rel_tol_v": 1e6},
        {"rel_tol_q": True},
        {"rel_tol_v": float("nan")},
        {"rel_tol_q": float("inf")},
        {"rel_tol_v": -1.0},
    ):
        with pytest.raises(CanonicalAnchorError):
            verify_canonical_anchor_replay(ANCHOR_PATH, **kw)  # type: ignore[arg-type]


def test_replay_receipt_bit_exact_is_derived_from_repeat_and_reference() -> None:
    base: dict[str, Any] = {
        "bundle_sha256": CANONICAL_ANCHOR_SHA256,
        "checkpoints": (0,),
        "steps_per_checkpoint": 3,
        "limits_off_verified": True,
        "max_abs_dq": 0.69,
        "max_abs_dv": 0.69,
        "checkpoint_q_sha256": {0: "0" * 64},
        "checkpoint_v_sha256": {0: "0" * 64},
    }
    with pytest.raises(CanonicalAnchorError, match="bit_exact"):
        AnchorReplayReceipt(
            **base, bit_exact=True, repeat_bit_exact=True, reference_bit_exact=False
        )  # type: ignore[arg-type]
    ok = AnchorReplayReceipt(
        **base, bit_exact=False, repeat_bit_exact=True, reference_bit_exact=False
    )  # type: ignore[arg-type]
    assert ok.repeat_bit_exact and not ok.reference_bit_exact and not ok.bit_exact


def test_variant_event_indices_bounded_and_time_delta_derived(tmp_path: Path) -> None:
    shifted = dict(zip(SWING_EVENT_NAMES, (0, 10, 20, 30, 40), strict=True))
    with pytest.raises(CanonicalAnchorError, match="event_time_delta_s"):
        evaluate_variant_against_anchor(
            variant_id="e2-shifted-events",
            controller_mode="rom_capped",
            limits_enabled=True,
            output_path=tmp_path / "shifted.json",
            event_indices=shifted,
            measured_deltas=_passing_deltas(),
            context=VariantEvaluationContext(anchor_path=ANCHOR_PATH),
        )
    too_far = {**VALID_EVENTS, "impact": 999999}
    with pytest.raises(CanonicalAnchorError):
        evaluate_variant_against_anchor(
            variant_id="e2-far-impact",
            controller_mode="rom_capped",
            limits_enabled=True,
            output_path=tmp_path / "far.json",
            event_indices=too_far,
            measured_deltas=_passing_deltas(),
            context=VariantEvaluationContext(anchor_path=ANCHOR_PATH),
        )


def test_variant_receipt_seals_and_verifies_with_repo_subfolder_allowed_root(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    repo_subroot = repo_root / "output"
    for allowed_root, out_path, expected_sealed in (
        (repo_subroot, repo_subroot / "v.json", "v.json"),
        (repo_subroot, repo_subroot / "nested" / "v.json", "nested/v.json"),
        (repo_subroot, "nested/v.json", "nested/v.json"),
        (repo_root, repo_root / "output" / "v.json", "output/v.json"),
        (None, repo_root / "output" / "v.json", "output/v.json"),
        (tmp_path / "ws", tmp_path / "ws" / "sub" / "v.json", "sub/v.json"),
    ):
        art = evaluate_variant_against_anchor(
            variant_id="e2-subroot-ok",
            controller_mode="rom_capped",
            limits_enabled=True,
            output_path=out_path,
            event_indices=VALID_EVENTS,
            measured_deltas=_passing_deltas(),
            context=VariantEvaluationContext(
                anchor_path=ANCHOR_PATH, allowed_root=allowed_root
            ),
        )
        assert art.output_path == expected_sealed
        verify_variant_artifact_dict(
            art.to_dict(), anchor_path=ANCHOR_PATH, allowed_root=allowed_root
        )

    # Re-signed non-canonical relative path under repo_subroot must still fail closed.
    art = evaluate_variant_against_anchor(
        variant_id="e2-subroot-canon",
        controller_mode="rom_capped",
        limits_enabled=True,
        output_path=repo_subroot / "v.json",
        event_indices=VALID_EVENTS,
        measured_deltas=_passing_deltas(),
        context=VariantEvaluationContext(
            anchor_path=ANCHOR_PATH, allowed_root=repo_subroot
        ),
    )
    non_canon = {**art.to_dict(), "output_path": "./v.json"}
    non_canon["artifact_sha256"] = _artifact_digest(non_canon)
    with pytest.raises(CanonicalAnchorError, match="non-canonical"):
        verify_variant_artifact_dict(
            non_canon, anchor_path=ANCHOR_PATH, allowed_root=repo_subroot
        )
