"""Synthetic-only 7-iron family inputs and outcomes (#17887)."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from src.shared.python.motion_matching.club_models import IRON_7
from src.shared.python.motion_matching.tour_capture_contract import (
    TOUR_CAPTURE_IRON,
    TourCapture,
)
from src.shared.python.swing_comparison import iron_baseline as iron
from src.shared.python.swing_comparison.swing_family import (
    AchievedParams,
    SwingFamilySpec,
    SwingLibraryRecord,
)
from src.shared.python.tour_baselines import (
    MEASUREMENT_MAP_IRON,
    PROVENANCE_IRON,
    SWING_EVENTS_IRON,
    CanonicalTourTarget,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def target() -> CanonicalTourTarget:
    spec = TOUR_CAPTURE_IRON
    shape = spec.frames, len(spec.labels)
    capture = TourCapture(
        np.arange(spec.frames) / spec.rate_hz,
        spec.labels,
        np.zeros((*shape, 3)),
        np.ones(shape, dtype=bool),
        spec.sha256,
    )
    return CanonicalTourTarget(
        "iron", capture, MEASUREMENT_MAP_IRON, SWING_EVENTS_IRON, PROVENANCE_IRON
    )


def test_resolves_only_capture_b(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, target: CanonicalTourTarget
) -> None:
    path = tmp_path / "C3D_TA_Iron.c3d"
    path.write_bytes(b"synthetic")
    monkeypatch.setenv("UD_MOTION_MATCHING_DATA_DIR", str(tmp_path))

    def load(source: Path, kind: str) -> CanonicalTourTarget:
        assert source == path and kind == "iron"
        return target

    monkeypatch.setattr(iron, "load_canonical_tour_target", load)
    baseline = iron.load_iron_baseline(shaft_model_id="steel-flex")
    assert baseline.target is target
    assert baseline.club == IRON_7
    assert baseline.baseline_id == "capture-B"
    assert baseline.shaft_model_id == "steel-flex"


def test_missing_or_wrong_c3d_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("UD_MOTION_MATCHING_DATA_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        iron.load_iron_baseline(shaft_model_id="steel-flex")
    (tmp_path / "C3D_TA_Iron.c3d").write_bytes(b"wrong")
    with pytest.raises(ValueError):
        iron.load_iron_baseline(shaft_model_id="steel-flex")


def test_reject_mixed_baseline(target: CanonicalTourTarget) -> None:
    for other in (
        replace(target, kind="driver"),
        replace(target, capture=replace(target.capture, source_sha256="0" * 64)),
        replace(target, events=replace(target.events, kind="driver")),
    ):
        with pytest.raises(ValueError):
            iron.IronBaseline(other, "steel-flex")
    with pytest.raises(ValueError):
        iron.IronBaseline(target, " ")


def solve(baseline: iron.IronBaseline, spec: SwingFamilySpec) -> SwingLibraryRecord:
    mph = spec.target_chs_mph or 91.25
    return SwingLibraryRecord(
        schema_version="1.0",
        record_id=spec.content_sha256(),
        requested_params=spec,
        achieved_params=AchievedParams(achieved_chs_mph=mph),
        shaft_model_id=baseline.shaft_model_id,
        operator_pipeline_version="synthetic",
        unretimed_ref_id=baseline.unretimed_ref_id,
        achieved_retiming_alpha=mph / 91.25,
        limiting_constraint=None,
        provenance_hash="a" * 64,
        execution_status="completed",
        validity_badge="unverified",
        retiming_mode="uniform",
    )


def test_each_speed_starts_from_same_iron_reference(
    target: CanonicalTourTarget,
) -> None:
    baseline = iron.IronBaseline(target, "steel-flex")
    seen: list[float | None] = []

    def record(ref: iron.IronBaseline, spec: SwingFamilySpec) -> SwingLibraryRecord:
        assert ref is baseline
        assert spec.club == "7iron" and spec.shaft_model == "flexible"
        assert spec.tempo_scale is None
        seen.append(spec.target_chs_mph)
        return solve(ref, spec)

    rows = iron.run_iron_ladder(baseline, record)
    assert seen == [None, 75, 85, 100, 110]
    assert [r.requested_params.target_chs_mph for r in rows] == [75, 85, None, 100, 110]
    assert rows[2].achieved_params == AchievedParams(achieved_chs_mph=91.25)
    assert (
        baseline.unretimed_ref_id != iron.IronBaseline(target, "other").unretimed_ref_id
    )


@pytest.mark.parametrize(
    "change",
    [
        {"shaft_model_id": "driver"},
        {"unretimed_ref_id": "capture-A"},
        {"achieved_params": AchievedParams(achieved_chs_mph=99.0)},
        {"requested_params": SwingFamilySpec(club="driver")},
        {"record_id": "reused"},
        {"achieved_retiming_alpha": 1.2},
    ],
)
def test_reject_unrelated_or_missed_deliveries(
    target: CanonicalTourTarget, change: dict[str, Any]
) -> None:
    def mismatch(ref: iron.IronBaseline, spec: SwingFamilySpec) -> SwingLibraryRecord:
        return solve(ref, spec).model_copy(update=change)

    with pytest.raises(ValueError):
        iron.run_iron_ladder(iron.IronBaseline(target, "steel-flex"), mismatch)


def test_failed_rung_is_preserved_without_losing_later_results(
    target: CanonicalTourTarget,
) -> None:
    def failed(ref: iron.IronBaseline, spec: SwingFamilySpec) -> SwingLibraryRecord:
        row = solve(ref, spec)
        if spec.target_chs_mph != 85:
            return row
        return row.model_copy(
            update={
                "execution_status": "solver_failed",
                "validity_badge": "diagnostic_failed",
                "limiting_constraint": "missed_impact",
                "achieved_params": None,
                "achieved_retiming_alpha": None,
            }
        )

    rows = iron.run_iron_ladder(iron.IronBaseline(target, "steel-flex"), failed)
    assert rows[1].execution_status == "solver_failed"
    assert rows[1].achieved_params is None
    assert rows[-1].achieved_params == AchievedParams(achieved_chs_mph=110.0)
