"""Synthetic contracts from the family request to the comparison view (#17860).

The worker stands in for the unmerged model adapter. It uses the production
operators and delivery loop on made-up channels and a made-up shaft response, so
it checks that the stages fit together and says nothing about a real swing.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.motion_pipeline.converter import ud_main
from src.shared.python.swing_comparison.family_admission import (
    Evidence,
    Halving,
    admit,
)
from src.shared.python.swing_comparison.family_view import (
    FamilyEntry,
    Selection,
    compare_family,
)
from src.shared.python.swing_comparison.swing_family import SwingLibraryRecord

from src.shared.python.swing_comparison.variation import SwingVariationSpec

from .test_family_admission import inputs
from .test_variation_view import bundle

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
VARIANTS: dict[str, dict[str, Any]] = {
    "base": {},
    "125mph": {"target_chs_mph": 125.0},
    "longer": {"arc_length_scale": 1.12},
    "shorter": {"arc_length_scale": 0.88},
}

_WORKER = """
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from src.shared.python.swing_comparison.delivery import (
    DeliveredHead, DeliverySettings, converge_delivery)
from src.shared.python.swing_comparison.operator_phase import SwingPhases
from src.shared.python.swing_comparison.operator_pipeline import (
    SwingChannels, compose_operators)
from src.shared.python.swing_comparison.swing_family import (
    AchievedParams, SwingLibraryRecord)

row = SwingLibraryRecord.model_validate_json(sys.stdin.read())
spec = row.requested_params
grid = SwingPhases(np.linspace(0.0, 1.0, 101), 40, 80)
w = grid.window()
zero = np.zeros_like(w)
base = SwingChannels(
    np.column_stack((zero, -0.2 * w, zero)), np.column_stack((w, zero, zero)),
    np.tile(np.eye(3), (101, 1, 1)), -0.6 * w, grid.phase.copy())
path = compose_operators(
    grid, base, spec, project=lambda p: p,
    calibrate_arc=lambda p, k: replace(p, grip_m=p.grip_m * k))


def replay(trim, alpha, step_s):
    return DeliveredHead(
        shaft_model="flexible", shaft_model_id=row.shaft_model_id,
        head_speed_mph=100.0 * alpha + 0.1 * trim.x_mm,
        strike_error_mm=(trim.x_mm - 2.0, trim.y_mm + 1.0),
        face_error_deg=trim.face_deg - 0.5, peak_strain=0.01,
        peak_joint_loads_nm=(20.0, 1.0), max_frequency_hz=50.0)


def halving(club, solve, step_s):
    solve(step_s), solve(step_s / 2)
    return SimpleNamespace(club=club, step_s=step_s, passed=True)


speed, alpha = 100.0, 1.0
if spec.target_chs_mph is not None:
    done = converge_delivery(DeliverySettings(
        spec=spec, shaft_model_id=row.shaft_model_id, bracket=(0.5, 2.0),
        step_s=1e-4, strike_tolerance_mm=0.5, face_tolerance_deg=0.2,
        max_offset_mm=5.0, max_angle_deg=3.0), replay, halving)
    speed, alpha = done.head.head_speed_mph, done.achieved_retiming_alpha
achieved = AchievedParams.model_validate(
    path.achieved_params.model_dump() | {"achieved_chs_mph": speed})
print(SwingLibraryRecord.model_validate(row.model_dump() | {
    "execution_status": "completed", "achieved_params": achieved.model_dump(),
    "achieved_retiming_alpha": alpha}).to_canonical_json())
"""


def generated(root: Path, club: str) -> dict[str, SwingLibraryRecord]:
    worker = root / "worker.py"
    worker.write_text(_WORKER)
    plan = root / "family.json"
    cases = [
        {
            "record_id": key,
            "requested_params": {"club": club} | params,
            "shaft_model_id": "shaft-x",
            "unretimed_ref_id": f"{club}-{params.get('arc_length_scale', 1.0)}",
        }
        for key, params in VARIANTS.items()
    ]
    plan.write_text(json.dumps({"operator_pipeline_version": "1.0", "cases": cases}))
    command = ["swing-family", "generate", "--spec", str(plan)]
    options = ["--out", str(root / "out"), "--solver", str(worker), "--timeout-s", "60"]
    assert ud_main(command + options) == 0
    manifest = json.loads((root / "out" / "manifest.json").read_text())
    rows = map(SwingLibraryRecord.model_validate, manifest["records"])
    return {row.record_id: row for row in rows}


@pytest.mark.parametrize("club, diagnostic", [("driver", "driver"), ("7iron", "iron7")])
def test_requests_reach_admission_and_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, club: str, diagnostic: str
) -> None:
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    rows = generated(tmp_path, club)
    entries = []
    for key, row in rows.items():
        achieved, spec = row.achieved_params, row.requested_params
        assert achieved is not None and achieved.achieved_chs_mph is not None
        assert achieved.arc_length_scale == pytest.approx(spec.arc_length_scale)
        trace = bundle(
            key,
            achieved.achieved_chs_mph / 100,
            spec_hash=SwingVariationSpec.model_validate(VARIANTS[key]).content_sha256(),
            arc_length_scale=spec.arc_length_scale,
            achieved_chs_mph=achieved.achieved_chs_mph,
        )
        data = inputs()[2]
        for frame, sample in zip(data["frames"], trace.samples, strict=True):
            frame["time_s"] = sample.time_s
        # The synthetic peak grows with speed, so give the fake joints headroom.
        for joint in data["joints"]:
            for side in ("positive_nm", "negative_nm"):
                joint[side] = tuple(tuple(5 * x for x in r) for r in joint[side])
        proof = data | {
            "record_hash": row.content_sha256(),
            "bundle_hash": trace.content_sha256(),
            "halving": data["halving"] | {"club": diagnostic},
        }
        admitted = admit(row, trace, Evidence.model_validate(proof))
        assert admitted.validity_badge == "verified", admitted.limiting_constraint
        entries.append(FamilyEntry(record=admitted, bundle=trace))

    fast = rows["125mph"].achieved_params
    assert fast is not None
    assert fast.achieved_chs_mph == pytest.approx(125, abs=0.1)
    view = compare_family(
        tuple(entries), Selection(baseline_id="base", badge="verified")
    )
    columns = {column.record_id: column for column in view.columns}
    assert list(columns) == list(VARIANTS)
    # Only the same-path speed variant has a squared-tempo reference.
    assert columns["125mph"].loads[0].residual is not None
    assert columns["longer"].loads[0].residual is None
    assert columns["shorter"].loads[0].residual is None


@pytest.mark.parametrize(
    "changes, expected",
    [
        ({"strain_change": abs(0.0102 - 0.01) / 0.01}, True),
        ({"speed_change_mph": abs(100.05 - 100.0)}, True),
        ({"strain_change": 0.0200001}, False),
        ({"load_changes": (0.0300001,)}, False),
    ],
)
def test_admission_keeps_the_inclusive_halving_limits(
    changes: dict[str, Any], expected: bool
) -> None:
    """WP-20 passes 0.0102 against 0.0100 as exactly 2 %. Admission must agree."""
    report = inputs()[2]["halving"] | changes
    assert Halving.model_validate(report).passes() is expected
