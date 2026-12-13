"""Failing-first tests for the AffineDrift fixture exporter (#15800, Slice 1)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from shared.python.affine_drift.fixture_exporter import (
    ALLOWED_TOP_LEVEL_KEYS,
    MAX_FIXTURE_BYTES,
    FixtureSchemaError,
    FixtureSizeExceededError,
    export_affinedrift_fixture,
    validate_affinedrift_fixture,
)

pytestmark = pytest.mark.unit

COMMIT_SHA = "a" * 40


def _make_run(n_frames: int = 60, offset: float = 0.0) -> dict:
    t = np.linspace(-0.8, 0.2, n_frames)
    joints = {
        "pelvis": np.column_stack([0.01 * t + offset, np.full(n_frames, 0.95)]),
        "thorax": np.column_stack([0.05 * t + offset, np.full(n_frames, 1.35)]),
        "lead_wrist": np.column_stack(
            [0.40 * np.sin(t) + offset, 1.10 + 0.3 * np.cos(t)]
        ),
    }
    angles_deg = {
        "trunk_rotation": np.round(45.0 * np.sin(t) + offset, 6),
        "pelvis_rotation": np.round(30.0 * np.sin(t), 6),
    }
    return {
        "time_s": t,
        "tos_index": n_frames // 3,
        "impact_index": int(n_frames * 0.8),
        "joints_2d": joints,
        "angles_deg": angles_deg,
        "traces": {
            "trunk_angular_vel_deg_s": 250.0 * np.cos(t) + offset,
        },
    }


def test_export_allowlist_schema_and_precision_tolerance(tmp_path: Path) -> None:
    coupled = _make_run(n_frames=60, offset=0.0)
    free = _make_run(n_frames=60, offset=4.25)
    out_file = tmp_path / "affinedrift_fixture.json"

    receipt = export_affinedrift_fixture(
        coupled_run=coupled,
        free_run=free,
        output_path=out_file,
        source_commit_sha=COMMIT_SHA,
        precision=4,
    )

    assert out_file.exists()
    raw_bytes = out_file.read_bytes()
    assert len(raw_bytes) < MAX_FIXTURE_BYTES == 307_200
    assert receipt.byte_size == len(raw_bytes)

    payload = json.loads(raw_bytes.decode("utf-8"))
    assert set(payload.keys()) == ALLOWED_TOP_LEVEL_KEYS
    assert payload["schema_version"] == "affinedrift-compare/v1"
    assert set(payload["runs"].keys()) == {"coupled_trunk", "free_trunk"}

    exported_trunk = np.array(
        payload["runs"]["free_trunk"]["angles_deg"]["trunk_rotation"]
    )
    raw_trunk = free["angles_deg"]["trunk_rotation"]
    assert np.max(np.abs(exported_trunk - raw_trunk)) <= 0.5e-4 + 1e-12


def test_export_rejects_oversized_fixture_fail_closed(tmp_path: Path) -> None:
    coupled = _make_run(n_frames=12_000, offset=0.0)
    free = _make_run(n_frames=12_000, offset=1.5)
    out_file = tmp_path / "oversized_fixture.json"

    with pytest.raises(FixtureSizeExceededError):
        export_affinedrift_fixture(
            coupled_run=coupled,
            free_run=free,
            output_path=out_file,
            source_commit_sha=COMMIT_SHA,
            precision=4,
        )
    assert not out_file.exists()


def test_validate_fixture_rejects_unallowlisted_keys_and_npz_paths(
    tmp_path: Path,
) -> None:
    coupled = _make_run(n_frames=30)
    free = _make_run(n_frames=30, offset=2.0)
    out_file = tmp_path / "valid.json"
    export_affinedrift_fixture(
        coupled_run=coupled,
        free_run=free,
        output_path=out_file,
        source_commit_sha=COMMIT_SHA,
    )
    payload = json.loads(out_file.read_text(encoding="utf-8"))

    payload["raw_npz_path"] = "data/sim/raw_mujoco_dump.npz"
    with pytest.raises(FixtureSchemaError):
        validate_affinedrift_fixture(payload)


def test_export_rejects_misaligned_impact_or_nonfinite_values(tmp_path: Path) -> None:
    coupled = _make_run(n_frames=30)
    free = _make_run(n_frames=30)
    free["impact_index"] = coupled["impact_index"] + 1
    with pytest.raises(FixtureSchemaError):
        export_affinedrift_fixture(
            coupled_run=coupled,
            free_run=free,
            output_path=tmp_path / "bad_align.json",
            source_commit_sha=COMMIT_SHA,
        )

    free_nan = _make_run(n_frames=30)
    free_nan["angles_deg"]["trunk_rotation"][5] = float("nan")
    with pytest.raises(FixtureSchemaError):
        export_affinedrift_fixture(
            coupled_run=coupled,
            free_run=free_nan,
            output_path=tmp_path / "bad_nan.json",
            source_commit_sha=COMMIT_SHA,
        )


def test_export_is_byte_deterministic(tmp_path: Path) -> None:
    coupled = _make_run(n_frames=40, offset=0.0)
    free = _make_run(n_frames=40, offset=3.0)
    out_a = tmp_path / "a.json"
    out_b = tmp_path / "b.json"

    r_a = export_affinedrift_fixture(
        coupled_run=coupled,
        free_run=free,
        output_path=out_a,
        source_commit_sha=COMMIT_SHA,
        exported_at_utc="2026-12-13T18:00:00Z",
    )
    r_b = export_affinedrift_fixture(
        coupled_run=coupled,
        free_run=free,
        output_path=out_b,
        source_commit_sha=COMMIT_SHA,
        exported_at_utc="2026-12-13T18:00:00Z",
    )
    assert out_a.read_bytes() == out_b.read_bytes()
    assert math.isclose(
        r_a.max_quantization_error, r_b.max_quantization_error, abs_tol=0.0
    )


def test_committed_pilot_fixture_validates_and_stays_under_ceiling() -> None:
    fixture_path = (
        Path(__file__).resolve().parents[3]
        / "ui/public/fixtures/affinedrift_pilot_v1.json"
    )
    raw = fixture_path.read_bytes()
    assert 0 < len(raw) < MAX_FIXTURE_BYTES
    payload = json.loads(raw.decode("utf-8"))
    validate_affinedrift_fixture(payload)
    assert payload["provenance"]["fixture_id"] == "synthetic-pilot-placeholder"
