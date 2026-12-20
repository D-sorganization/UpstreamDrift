"""Offline, mock-free TDD tests for WP-3 markerless publication projection (#16390)."""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_capture.markerless_publication_projection import (
    CANONICAL_FRAME_ID,
    CANONICAL_UNITS,
    EMPTY_SHA256,
    SCHEMA_ID,
    WP3_TIER_ID,
    MarkerlessPublicationProjectionV1,
    ProjectionChannelV1,
    PublicationContractError,
    PublicationProjectionRequest,
    PublicationProvenanceError,
    PublicationSanitizationError,
    PublicationTierGateError,
    PublicationTrajectoryError,
    build_publication_projection,
    validate_publication_projection,
    verify_publication_projection_digest,
)

pytestmark = pytest.mark.unit

MODULE_PATH = (
    Path(__file__).resolve().parents[3]
    / "src"
    / "shared"
    / "python"
    / "motion_capture"
    / "markerless_publication_projection.py"
)

ANON_ID_RE = re.compile(r"^anon_[0-9a-f]{64}$")


def _build(**kwargs: object) -> MarkerlessPublicationProjectionV1:
    return build_publication_projection(
        PublicationProjectionRequest(**kwargs)  # type: ignore[arg-type]
    )


def _baseline_kwargs() -> dict[str, object]:
    return {
        "tier": WP3_TIER_ID,
        "calibration_verified": True,
        "camera_count": 6,
        "fps_hz": 200.0,
        "subject_raw_id": "subj-001",
        "salt": "ud-16390-salt",
        "source_model_id": "rtmpose-wholebody-coco-clean",
        "backend_id": "opencap-core-mujoco-ik",
        "timestamps_s": np.array([10.0, 10.005, 10.010], dtype=np.float64),
        "channels": [
            {
                "name": "pelvis_marker",
                "provenance_badge": "observed",
                "unit": "m",
                "values": np.array(
                    [[0.1, 0.2, 0.9], [0.11, 0.21, 0.91], [0.12, 0.22, 0.92]],
                    dtype=np.float64,
                ),
            },
            {
                "name": "trunk_angles",
                "provenance_badge": "derived",
                "unit": "rad",
                "values": np.array(
                    [[0.0, 0.1], [0.05, 0.12], [0.10, 0.14]],
                    dtype=np.float64,
                ),
            },
        ],
        "canonical_frame_id": CANONICAL_FRAME_ID,
        "units": CANONICAL_UNITS,
    }


def test_ac01_wp3_tier_and_adr0041_badge_gate() -> None:
    """Only verified WP-3 streams (4..8 cams, >=164 Hz) and observed/derived badges pass."""
    proj = _build(**_baseline_kwargs())  # type: ignore[arg-type]
    assert isinstance(proj, MarkerlessPublicationProjectionV1)
    assert proj.schema_id == SCHEMA_ID
    assert tuple(ch.provenance_badge for ch in proj.channels) == ("observed", "derived")

    bad_tier = _baseline_kwargs()
    bad_tier["tier"] = "wp2_l4_monocular_seed"
    with pytest.raises(PublicationTierGateError):
        _build(**bad_tier)  # type: ignore[arg-type]

    unverified = _baseline_kwargs()
    unverified["calibration_verified"] = False
    with pytest.raises(PublicationTierGateError):
        _build(**unverified)  # type: ignore[arg-type]

    too_few_cams = _baseline_kwargs()
    too_few_cams["camera_count"] = 3
    with pytest.raises(PublicationTierGateError):
        _build(**too_few_cams)  # type: ignore[arg-type]

    too_many_cams = _baseline_kwargs()
    too_many_cams["camera_count"] = 9
    with pytest.raises(PublicationTierGateError):
        _build(**too_many_cams)  # type: ignore[arg-type]

    sub_fps = _baseline_kwargs()
    sub_fps["fps_hz"] = 120.0
    with pytest.raises(PublicationTierGateError):
        _build(**sub_fps)  # type: ignore[arg-type]

    bad_badge = _baseline_kwargs()
    bad_badge["channels"] = [
        {
            "name": "preview_pose",
            "provenance_badge": "model_scenario",
            "unit": "m",
            "values": np.zeros((3, 3), dtype=np.float64),
        }
    ]
    with pytest.raises(PublicationTierGateError):
        _build(**bad_badge)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("token_value", "expected_match"),
    [
        ("SMPL-X_fit", "smpl"),
        ("wham_v1", "wham"),
        ("zju3dv/GVHMR", "gvhmr"),
        ("amass_clean", "amass"),
        ("Human3.6M_subset", "human3.6m"),
    ],
)
def test_ac02_banned_mesh_and_dataset_tokens_rejected(
    token_value: str,
    expected_match: str,
) -> None:
    """Banned non-commercial mesh/dataset tokens fail closed in model or metadata."""
    by_model = _baseline_kwargs()
    by_model["source_model_id"] = token_value
    with pytest.raises(PublicationProvenanceError, match=expected_match):
        _build(**by_model)  # type: ignore[arg-type]

    by_metadata = _baseline_kwargs()
    by_metadata["metadata"] = {"training_datasets": [token_value]}
    with pytest.raises(PublicationProvenanceError, match=expected_match):
        _build(**by_metadata)  # type: ignore[arg-type]


def test_ac03_pii_raw_media_local_path_and_credential_rejection() -> None:
    """Subject identity is pseudonymized and PII/media/path/secret inputs are rejected."""
    proj = _build(**_baseline_kwargs())  # type: ignore[arg-type]
    assert ANON_ID_RE.fullmatch(proj.subject_anon_id) is not None
    assert "subj-001" not in proj.to_canonical_json()

    forbidden_payloads = [
        {"subject_name": "Jane Doe"},
        {"video_frames": [1]},
        {"px": [[1.0, 2.0]]},
        {"api_key": "sk-live"},
        {"clip_uri": "/Users/coach/swing.mp4"},
        {"linux_path": "/home/user/swing.mp4"},
        {"win_path": "C:\\mocap\\a.mp4"},
        {"uri": "file:///tmp/swing.mp4"},
        {"epoch_s": 1700000000.0},
    ]
    for extra in forbidden_payloads:
        kwargs = _baseline_kwargs()
        kwargs["metadata"] = extra
        with pytest.raises(PublicationSanitizationError):
            _build(**kwargs)  # type: ignore[arg-type]


def test_ac04_relative_timebase_and_finite_si_trajectories() -> None:
    """Relative swing clock starts at 0.0, -0.0 normalizes, and caller arrays stay untouched."""
    ts = np.array([12.5, 12.505, 12.510], dtype=np.float64)
    vals = np.array([[-0.0, 0.25], [0.10, 0.30], [0.20, 0.35]], dtype=np.float64)
    ts_orig = ts.tobytes()
    vals_orig = vals.tobytes()

    kwargs = _baseline_kwargs()
    kwargs["timestamps_s"] = ts
    kwargs["channels"] = [
        {
            "name": "trunk_angles",
            "provenance_badge": "derived",
            "unit": "rad",
            "values": vals,
        }
    ]
    proj = _build(**kwargs)  # type: ignore[arg-type]
    scale_tol = float(np.max(np.abs(ts))) * 1e-14
    np.testing.assert_allclose(
        proj.timestamps_s, (0.0, 0.005, 0.01), rtol=1e-12, atol=scale_tol
    )
    assert ts.tobytes() == ts_orig
    assert vals.tobytes() == vals_orig
    assert "-0.0" not in proj.to_canonical_json()

    non_monotonic = _baseline_kwargs()
    non_monotonic["timestamps_s"] = np.array([0.0, 0.01, 0.01], dtype=np.float64)
    with pytest.raises(PublicationTrajectoryError):
        _build(**non_monotonic)  # type: ignore[arg-type]

    bad_frame = _baseline_kwargs()
    bad_frame["canonical_frame_id"] = "y_up_rh"
    with pytest.raises(PublicationTrajectoryError):
        _build(**bad_frame)  # type: ignore[arg-type]

    bad_units = _baseline_kwargs()
    bad_units["units"] = "deg"
    with pytest.raises(PublicationTrajectoryError):
        _build(**bad_units)  # type: ignore[arg-type]

    bad_shape = _baseline_kwargs()
    bad_shape["channels"] = [
        {
            "name": "short_channel",
            "provenance_badge": "observed",
            "unit": "m",
            "values": np.zeros((2, 2), dtype=np.float64),
        }
    ]
    with pytest.raises(PublicationTrajectoryError):
        _build(**bad_shape)  # type: ignore[arg-type]


def test_ac05_canonical_rfc8259_digest_and_tamper_detection() -> None:
    """Identical inputs yield deterministic SHA-256; tampering breaks verification."""
    p1 = _build(**_baseline_kwargs())  # type: ignore[arg-type]
    p2 = _build(**_baseline_kwargs())  # type: ignore[arg-type]
    assert p1.projection_sha256 == p2.projection_sha256
    assert len(p1.projection_sha256) == 64
    assert p1.projection_sha256 != EMPTY_SHA256
    assert verify_publication_projection_digest(p1) is True
    validate_publication_projection(p1)

    tampered = dataclasses.replace(p1, fps_hz=240.0)
    assert verify_publication_projection_digest(tampered) is False
    with pytest.raises(PublicationContractError):
        validate_publication_projection(tampered)


def test_ac06_precoercion_bool_nan_inf_and_ast_hygiene() -> None:
    """Pre-coercion rejects bool/NaN/Inf even under -O; module has zero assert/print."""
    bool_fps = _baseline_kwargs()
    bool_fps["fps_hz"] = True
    with pytest.raises(PublicationContractError):
        _build(**bool_fps)  # type: ignore[arg-type]

    bool_arr = _baseline_kwargs()
    bool_arr["channels"] = [
        {
            "name": "bool_channel",
            "provenance_badge": "observed",
            "unit": "m",
            "values": np.array([[np.bool_(False)], [True], [False]]),
        }
    ]
    with pytest.raises(PublicationContractError):
        _build(**bool_arr)  # type: ignore[arg-type]

    nan_ts = _baseline_kwargs()
    nan_ts["timestamps_s"] = np.array([0.0, np.nan, 0.01], dtype=np.float64)
    with pytest.raises(PublicationContractError):
        _build(**nan_ts)  # type: ignore[arg-type]

    inf_vals = _baseline_kwargs()
    inf_vals["channels"] = [
        {
            "name": "inf_channel",
            "provenance_badge": "observed",
            "unit": "m",
            "values": np.array([[0.0], [np.inf], [1.0]], dtype=np.float64),
        }
    ]
    with pytest.raises(PublicationContractError):
        _build(**inf_vals)  # type: ignore[arg-type]

    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    prints = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "print"
    ]
    assert asserts == []
    assert prints == []


def test_cr_regression_oversized_int_and_ragged_arrays_raise_contract_errors() -> None:
    """Oversized integers and ragged arrays must raise PublicationContractError."""
    big_fps = _baseline_kwargs()
    big_fps["fps_hz"] = 10**400
    with pytest.raises(PublicationTierGateError):
        _build(**big_fps)

    ragged_ts = _baseline_kwargs()
    ragged_ts["timestamps_s"] = [[10.0, 10.005], [10.01]]
    with pytest.raises(PublicationTrajectoryError):
        _build(**ragged_ts)

    ragged_vals = _baseline_kwargs()
    ragged_vals["channels"] = [
        {
            "name": "ragged_channel",
            "provenance_badge": "observed",
            "unit": "m",
            "values": [[0.1, 0.2], [0.3]],
        }
    ]
    with pytest.raises(PublicationTrajectoryError):
        _build(**ragged_vals)

    big_val = _baseline_kwargs()
    big_val["channels"] = [
        {
            "name": "huge_int_channel",
            "provenance_badge": "observed",
            "unit": "m",
            "values": [[10**400], [1], [2]],
        }
    ]
    with pytest.raises(PublicationTrajectoryError):
        _build(**big_val)


def test_cr_regression_forged_sealed_projection_fails_closed() -> None:
    """Forged/non-string/malformed fields must raise PublicationContractError or return False."""
    proj = _build(**_baseline_kwargs())

    with pytest.raises(PublicationSanitizationError):
        validate_publication_projection(
            dataclasses.replace(proj, subject_anon_id=None)  # type: ignore[arg-type]
        )

    with pytest.raises(PublicationProvenanceError):
        validate_publication_projection(
            dataclasses.replace(proj, source_model_id=None)  # type: ignore[arg-type]
        )

    with pytest.raises(PublicationProvenanceError):
        validate_publication_projection(
            dataclasses.replace(proj, backend_id=None)  # type: ignore[arg-type]
        )

    bad_channel_proj = dataclasses.replace(
        proj,
        channels=(("x",),),  # type: ignore[arg-type]
    )
    assert verify_publication_projection_digest(bad_channel_proj) is False
    with pytest.raises(PublicationTrajectoryError):
        validate_publication_projection(bad_channel_proj)

    with pytest.raises(PublicationContractError):
        build_publication_projection(None)  # type: ignore[arg-type]

    assert verify_publication_projection_digest(None) is False  # type: ignore[arg-type]


def _forge_with_recomputed_digest(
    proj: MarkerlessPublicationProjectionV1,
    **overrides: object,
) -> MarkerlessPublicationProjectionV1:
    """Create a forged projection whose SHA-256 matches its raw payload fields."""
    forged = dataclasses.replace(proj, **overrides)  # type: ignore[arg-type]
    payload = {
        "schema_id": forged.schema_id,
        "tier": forged.tier,
        "canonical_frame_id": forged.canonical_frame_id,
        "units": forged.units,
        "subject_anon_id": forged.subject_anon_id,
        "camera_count": forged.camera_count,
        "fps_hz": float(forged.fps_hz),
        "source_model_id": forged.source_model_id,
        "backend_id": forged.backend_id,
        "timestamps_s": [float(t) for t in forged.timestamps_s],
        "channels": [
            {
                "name": ch.name,
                "provenance_badge": ch.provenance_badge,
                "unit": ch.unit,
                "values": [[float(v) for v in row] for row in ch.values],
            }
            for ch in forged.channels
        ],
    }
    raw_json = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    digest = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()
    return dataclasses.replace(forged, projection_sha256=digest)


def test_forged_sealed_timestamps_with_recomputed_digest_rejected() -> None:
    """Gate validator must reject forged timestamps even when digest is recomputed."""
    proj = _build(**_baseline_kwargs())

    for bad_ts in (
        (0.0, 0.0, 0.01),
        (0.0, -0.005, 0.01),
        (False, 0.005, 0.01),
        (0.0, True, 2.0),
        (-0.0, 0.005, 0.01),
    ):
        forged = _forge_with_recomputed_digest(proj, timestamps_s=bad_ts)
        with pytest.raises(PublicationTrajectoryError):
            validate_publication_projection(forged)

    bool_sub = dataclasses.replace(
        proj,
        timestamps_s=(False, 0.005, 0.01),  # type: ignore[arg-type]
    )
    assert verify_publication_projection_digest(bool_sub) is False

    neg_zero_sub = dataclasses.replace(proj, timestamps_s=(-0.0, 0.005, 0.01))
    assert verify_publication_projection_digest(neg_zero_sub) is False


def test_forged_sealed_channels_with_recomputed_digest_rejected() -> None:
    """Gate validator must reject forged channel values/units even with valid digest."""
    proj = _build(**_baseline_kwargs())
    base_ch = proj.channels[0]

    bad_value_cases = (
        (),
        ((0.1, 0.2, 0.9), (0.11, 0.21, 0.91)),
        ((), (), ()),
        ((0.1, 0.2), (0.3,), (0.4, 0.5)),
        ((False, 0.2, 0.9), (0.11, 0.21, 0.91), (0.12, 0.22, 0.92)),
        ((-0.0, 0.2, 0.9), (0.11, 0.21, 0.91), (0.12, 0.22, 0.92)),
    )
    for bad_vals in bad_value_cases:
        forged_ch = dataclasses.replace(
            base_ch,
            values=bad_vals,  # type: ignore[arg-type]
        )
        forged = _forge_with_recomputed_digest(proj, channels=(forged_ch,))
        with pytest.raises(PublicationTrajectoryError):
            validate_publication_projection(forged)

    bool_ch = dataclasses.replace(
        proj.channels[1],
        values=((False, 0.1), (0.05, 0.12), (0.10, 0.14)),  # type: ignore[arg-type]
    )
    bool_tampered = dataclasses.replace(proj, channels=(proj.channels[0], bool_ch))
    assert verify_publication_projection_digest(bool_tampered) is False

    banned_unit_ch = ProjectionChannelV1(
        name="pelvis_marker",
        provenance_badge="observed",
        unit="smpl_m",
        values=base_ch.values,
    )
    forged_banned_unit = _forge_with_recomputed_digest(proj, channels=(banned_unit_ch,))
    with pytest.raises(PublicationProvenanceError):
        validate_publication_projection(forged_banned_unit)

    path_unit_ch = ProjectionChannelV1(
        name="pelvis_marker",
        provenance_badge="observed",
        unit="/Users/coach/m",
        values=base_ch.values,
    )
    forged_path_unit = _forge_with_recomputed_digest(proj, channels=(path_unit_ch,))
    with pytest.raises(PublicationSanitizationError):
        validate_publication_projection(forged_path_unit)


def test_recursive_sanitization_covers_sets_ndarrays_and_channel_metadata() -> None:
    """Recursive sanitization must scan sets, frozensets, ndarrays, and channel extras."""
    for meta, exc_type in (
        ({"datasets": {"amass"}}, PublicationProvenanceError),
        ({"datasets": frozenset({"Human3.6M"})}, PublicationProvenanceError),
        ({"paths": {"/Users/coach/clip.mp4"}}, PublicationSanitizationError),
        ({"raw": {b"raw-jpeg"}}, PublicationSanitizationError),
        ({"arr": np.array(["smplx"])}, PublicationProvenanceError),
    ):
        kwargs = _baseline_kwargs()
        kwargs["metadata"] = meta
        with pytest.raises(exc_type):
            _build(**kwargs)

    banned_unit = _baseline_kwargs()
    banned_unit["channels"] = [
        {
            "name": "pelvis_marker",
            "provenance_badge": "observed",
            "unit": "smpl_m",
            "values": np.zeros((3, 3), dtype=np.float64),
        }
    ]
    with pytest.raises(PublicationProvenanceError):
        _build(**banned_unit)

    extra_path = _baseline_kwargs()
    extra_path["channels"] = [
        {
            "name": "pelvis_marker",
            "provenance_badge": "observed",
            "unit": "m",
            "values": np.zeros((3, 3), dtype=np.float64),
            "clip_source": "/Users/coach/clip.mp4",
        }
    ]
    with pytest.raises(PublicationSanitizationError):
        _build(**extra_path)


def test_validation_edge_cases_bool_nan_inf_range_and_wrong_types() -> None:
    """Standard validation edge cases: bool, NaN, inf, out-of-range, wrong types."""
    for field, bad_val, exc_type in (
        ("camera_count", True, PublicationTierGateError),
        ("camera_count", np.bool_(True), PublicationTierGateError),
        ("camera_count", 6.0, PublicationTierGateError),
        ("camera_count", "6", PublicationTierGateError),
        ("calibration_verified", 1, PublicationTierGateError),
        ("calibration_verified", "true", PublicationTierGateError),
        ("fps_hz", np.bool_(True), PublicationTierGateError),
        ("fps_hz", float("nan"), PublicationTierGateError),
        ("fps_hz", float("inf"), PublicationTierGateError),
        ("fps_hz", float("-inf"), PublicationTierGateError),
        ("fps_hz", "200.0", PublicationTierGateError),
        ("timestamps_s", [False, 0.01], PublicationTrajectoryError),
        ("timestamps_s", "0,1", PublicationTrajectoryError),
    ):
        kwargs = _baseline_kwargs()
        kwargs[field] = bad_val
        with pytest.raises(exc_type):
            _build(**kwargs)
