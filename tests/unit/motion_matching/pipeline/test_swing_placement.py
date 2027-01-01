"""Whole-swing marker placement as a stage of the matching pipeline (#15274).

``swing_placement`` reads each segment's pose from the pipeline's own marker
kinematics, re-places the markers with
``swing_marker_placement.place_markers_over_swing`` and returns new
attachments with a report for the receipt.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("mujoco")

from src.shared.python.motion_matching.pipeline.plant import get_plant  # noqa: E402
from src.shared.python.motion_matching.pipeline.swing_placement import (  # noqa: E402
    DEFAULT_MAX_TOTAL_MOVE_M,
    add_placement_arguments,
    clamp_to_first_placement,
    max_total_move_limit,
    placement_settings,
    replace_run_markers,
    replaced_attachments,
    segment_poses,
)
from src.shared.python.motion_matching.swing_marker_placement import (  # noqa: E402
    PlacementSettings,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(300)]
ROOT = Path(__file__).resolve().parents[4]
SPEC = ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver_v2.json"
FRAMES = 24


@pytest.fixture(scope="module")
def spec() -> dict[str, Any]:
    """The committed anthropometric driver spec."""
    return json.loads(SPEC.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def truth(spec: dict[str, Any]) -> dict[str, tuple[str, tuple[float, float, float]]]:
    """Marker attachments in that spec that have an offset."""
    return {
        label: (entry["body"], tuple(entry["offset_m"]))
        for label, entry in spec["marker_attachments"].items()
        if entry["offset_m"] is not None
    }


@pytest.fixture(scope="module")
def plant(spec: dict[str, Any]) -> Any:
    """A MuJoCo plant built from the spec."""
    return get_plant("mujoco", spec)


@pytest.fixture(scope="module")
def swing(plant: Any, truth: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Poses spread about zero and the marker positions the truth gives."""
    kin = plant.create_ik(truth, ik_backend="lm")
    rng = np.random.default_rng(15274)
    q = rng.uniform(-0.3, 0.3, size=(FRAMES, len(kin.coordinate_order)))
    points = np.stack([kin.marker_positions(row) for row in q])
    return q, points


def _local_positions(
    rotations: dict[str, np.ndarray],
    origins: dict[str, np.ndarray],
    points: np.ndarray,
    index: int,
    body: str,
) -> np.ndarray:
    """One marker's measured positions expressed in its segment's frame."""
    return np.einsum("fji,fj->fi", rotations[body], points[:, index] - origins[body])


def _rms_to(points_local: np.ndarray, offset: Sequence[float]) -> float:
    """RMS distance of the measured positions from a placement on the segment."""
    delta = points_local - np.asarray(offset, dtype=float)
    return float(np.sqrt(np.mean(np.sum(np.square(delta), axis=1))))


def _pooled(markers: dict[str, dict[str, Any]], key: str) -> float:
    """Frame-weighted root-mean-square of a per-marker receipt field."""
    weights = np.array(
        [float(entry["frames_used"]) for entry in markers.values()], dtype=float
    )
    values = np.array([float(entry[key]) for entry in markers.values()], dtype=float)
    return float(np.sqrt(np.sum(weights * np.square(values)) / max(weights.sum(), 1.0)))


def _shifted(truth: dict[str, Any], by_m: float) -> dict[str, Any]:
    """The true attachments, each offset moved by ``by_m``."""
    rng = np.random.default_rng(7)
    out = {}
    for label, (body, offset) in truth.items():
        step = rng.normal(size=3)
        out[label] = (
            body,
            tuple(np.asarray(offset) + by_m * step / np.linalg.norm(step)),
        )
    return out


def test_segment_poses_carry_a_marker_to_where_the_model_has_it(
    plant, truth, swing
) -> None:
    """Probe markers recover each segment's rotation and origin."""
    q, points = swing
    bodies = sorted({body for body, _ in truth.values()})
    rotations, origins = segment_poses(plant.create_ik, bodies, q)
    for body in bodies:
        turn = rotations[body]
        assert turn.shape == (FRAMES, 3, 3)
        np.testing.assert_allclose(
            np.einsum("fij,fkj->fik", turn, turn),
            np.broadcast_to(np.eye(3), turn.shape),
            atol=1e-9,
        )
    for column, (body, offset) in enumerate(truth.values()):
        world = origins[body] + np.einsum("fij,j->fi", rotations[body], offset)
        np.testing.assert_allclose(world, points[:, column], atol=1e-9)


def test_misplaced_markers_return_to_their_segments(plant, truth, swing) -> None:
    """A 20 mm shift is removed and the input attachments stay unchanged."""
    q, points = swing
    start = _shifted(truth, 0.02)
    before = json.dumps(start, sort_keys=True)
    placed, report, centres = replaced_attachments(
        plant.create_ik,
        points,
        np.ones(points.shape[:2], dtype=bool),
        tuple(truth),
        start,
        q,
        PlacementSettings(),
        keep_bodies=(),
    )
    assert json.dumps(start, sort_keys=True) == before
    for label, (body, offset) in truth.items():
        assert placed[label][0] == body
        np.testing.assert_allclose(placed[label][1], offset, atol=1e-8)
        # A move the per-pass cap never binds is already the fit centre.
        np.testing.assert_allclose(centres[label], placed[label][1], atol=1e-9)
    assert report["rms_before_m"] == pytest.approx(0.02, rel=1e-6)
    assert report["rms_after_m"] < 1e-8
    assert report["moved"] == len(truth)
    assert report["markers"]["BackTop"]["moved_m"] == pytest.approx(0.02, rel=1e-6)
    json.dumps(report)


def test_markers_on_kept_segments_stay(plant, truth, swing) -> None:
    """Clubhead markers stay put; markers on other segments move."""
    q, points = swing
    start = _shifted(truth, 0.02)
    placed, report, _ = replaced_attachments(
        plant.create_ik,
        points,
        np.ones(points.shape[:2], dtype=bool),
        tuple(truth),
        start,
        q,
        PlacementSettings(),
        keep_bodies=("Clubhead",),
    )
    club = [label for label, (body, _) in truth.items() if body == "Clubhead"]
    assert club
    for label in club:
        assert placed[label] == start[label]
        assert label not in report["markers"]
    assert report["moved"] == len(truth) - len(club)
    assert report["kept_bodies"] == ["Clubhead"]


def test_bad_poses_are_refused(plant, truth, swing) -> None:
    """A pose array shorter than the marker frames is refused."""
    q, points = swing
    with pytest.raises(ValueError, match="frames"):
        replaced_attachments(
            plant.create_ik,
            points,
            np.ones(points.shape[:2], dtype=bool),
            tuple(truth),
            truth,
            q[:-1],
            PlacementSettings(),
        )


def test_the_options_are_off_by_default_and_checked() -> None:
    """Placement passes default to off and a negative count is refused."""
    parser = argparse.ArgumentParser()
    add_placement_arguments(parser)
    args = parser.parse_args([])
    assert args.placement_passes == 0
    assert placement_settings(args).max_move_m == pytest.approx(0.05)
    args = parser.parse_args(
        ["--placement-passes", "3", "--placement-max-move-m", "0.03"]
    )
    assert args.placement_passes == 3
    assert placement_settings(args).max_move_m == pytest.approx(0.03)
    assert args.placement_keep_bodies == ["Clubhead"]
    with pytest.raises(SystemExit):
        parser.parse_args(["--placement-passes", "-1"])


def test_max_total_move_option_defaults_and_validation() -> None:
    """Total move limit defaults to 0.05 m, accepts 'none', and rejects bad values."""
    parser = argparse.ArgumentParser()
    add_placement_arguments(parser)
    args = parser.parse_args([])
    assert args.placement_max_total_move_m == pytest.approx(0.05)
    assert max_total_move_limit(args) == pytest.approx(0.05)

    args = parser.parse_args(["--placement-max-total-move-m", "0.08"])
    assert max_total_move_limit(args) == pytest.approx(0.08)

    args = parser.parse_args(["--placement-max-total-move-m", "none"])
    assert max_total_move_limit(args) is None

    for bad in ("-0.01", "nan", "inf"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--placement-max-total-move-m", bad])


def test_clamp_to_first_placement_limits_cumulative_move_and_records_receipt(
    plant, truth, swing
) -> None:
    """Cumulative displacement across passes is clamped to max_total_move_m."""
    q, points = swing
    first = _shifted(truth, 0.08)
    valid = np.ones(points.shape[:2], dtype=bool)
    labels = tuple(truth)
    step_settings = PlacementSettings(max_move_m=0.03)

    pass1, report1, centres1 = replaced_attachments(
        plant.create_ik,
        points,
        valid,
        labels,
        first,
        q,
        step_settings,
        keep_bodies=(),
    )
    pass1, report1 = clamp_to_first_placement(
        pass1,
        first,
        report1,
        max_total_move_m=0.05,
        prev_attachments=first,
        fit_centres=centres1,
    )
    assert report1["max_total_move_m"] == pytest.approx(0.05)
    assert report1["clamped_markers"] == []
    assert report1["markers"]["BackTop"]["total_move_from_first_m"] == pytest.approx(
        0.03, rel=1e-6
    )
    assert report1["markers"]["BackTop"]["clamped"] is False

    pass2, report2, centres2 = replaced_attachments(
        plant.create_ik,
        points,
        valid,
        labels,
        pass1,
        q,
        step_settings,
        keep_bodies=(),
    )
    pass2, report2 = clamp_to_first_placement(
        pass2,
        first,
        report2,
        max_total_move_m=0.05,
        prev_attachments=pass1,
        fit_centres=centres2,
    )
    assert report2["clamped_markers"] == sorted(truth)
    assert report2["markers"]["BackTop"]["total_move_from_first_m"] == pytest.approx(
        0.05, rel=1e-6
    )
    assert report2["markers"]["BackTop"]["moved_m"] == pytest.approx(0.02, rel=1e-6)
    assert report2["markers"]["BackTop"]["clamped"] is True
    for label in truth:
        dist = float(
            np.linalg.norm(np.asarray(pass2[label][1]) - np.asarray(first[label][1]))
        )
        assert dist == pytest.approx(0.05, abs=1e-9)


def test_clamp_to_first_placement_none_disables_limit_and_validates(
    plant, truth, swing
) -> None:
    """None disables the cumulative move limit; negative or non-finite raises."""
    q, points = swing
    first = _shifted(truth, 0.08)
    valid = np.ones(points.shape[:2], dtype=bool)
    placed, report, centres = replaced_attachments(
        plant.create_ik,
        points,
        valid,
        tuple(truth),
        first,
        q,
        PlacementSettings(max_move_m=None),
        keep_bodies=(),
    )
    unclamped, report = clamp_to_first_placement(
        placed,
        first,
        report,
        max_total_move_m=None,
        prev_attachments=first,
        fit_centres=centres,
    )
    assert report["max_total_move_m"] is None
    assert report["clamped_markers"] == []
    assert report["markers"]["BackTop"]["total_move_from_first_m"] == pytest.approx(
        0.08, rel=1e-6
    )
    assert unclamped["BackTop"] == placed["BackTop"]

    for bad in (-0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_total_move_m"):
            clamp_to_first_placement(placed, first, report, max_total_move_m=bad)


def test_replace_run_markers_tracks_first_placement_across_passes(
    plant, truth, swing, monkeypatch
) -> None:
    """replace_run_markers remembers the initial placement across multiple passes."""
    from dataclasses import dataclass
    from types import SimpleNamespace

    from src.shared.python.motion_matching.pipeline import address as address_mod

    monkeypatch.setattr(
        address_mod,
        "best_address",
        lambda _lane, _kin, address_q, *, girdle_seeds=None: SimpleNamespace(
            q=address_q, marker_rms_m=0.0, girdle_seeds=girdle_seeds
        ),
    )

    q, points = swing
    first = _shifted(truth, 0.08)
    valid = np.ones(points.shape[:2], dtype=bool)

    @dataclass(frozen=True)
    class _FakeCalibrated:
        spec_bytes: bytes
        attachments: dict[str, Any]
        offsets: dict[str, Any]
        adapter: Any
        kin: Any
        sim: Any
        address2: Any

    class _FakeLane:
        def __init__(self) -> None:
            self.points = points
            self.valid = valid
            self.labels = tuple(truth)
            self.plant = plant

        def kinematics(
            self, _spec_bytes: bytes, attachments: Any, ik_backend: str = "lm"
        ) -> tuple[Any, Any]:
            """Build kinematics for the fake lane."""
            kin = plant.create_ik(attachments, ik_backend=ik_backend)
            return (
                SimpleNamespace(
                    coordinate_order=kin.coordinate_order,
                    upper_body_coordinates=len(kin.coordinate_order),
                ),
                kin,
            )

        def best_address(self, _kin: Any, address_q: Any) -> Any:
            """Return a dummy address result."""
            return SimpleNamespace(q=address_q, marker_rms_m=0.0)

    parser = argparse.ArgumentParser()
    add_placement_arguments(parser)
    args = parser.parse_args(
        [
            "--placement-passes",
            "2",
            "--placement-max-move-m",
            "0.03",
            "--placement-max-total-move-m",
            "0.05",
            "--placement-keep-bodies",
        ]
    )
    cal = _FakeCalibrated(
        spec_bytes=b"{}",
        attachments=first,
        offsets={},
        adapter=None,
        kin=None,
        sim=None,
        address2=SimpleNamespace(q=q[0], marker_rms_m=0.0),
    )
    lane = _FakeLane()
    cal1, report1 = replace_run_markers(lane, cal, q, args)
    assert report1["clamped_markers"] == []
    assert report1["markers"]["BackTop"]["total_move_from_first_m"] == pytest.approx(
        0.03, rel=1e-6
    )

    cal2, report2 = replace_run_markers(lane, cal1, q, args)
    assert "BackTop" in report2["clamped_markers"]
    assert report2["markers"]["BackTop"]["total_move_from_first_m"] == pytest.approx(
        0.05, rel=1e-6
    )
    assert float(
        np.linalg.norm(
            np.asarray(cal2.attachments["BackTop"][1]) - np.asarray(first["BackTop"][1])
        )
    ) == pytest.approx(0.05, abs=1e-9)


def test_clamp_refreshes_the_receipt_rms_to_the_shipped_offsets(
    plant, truth, swing
) -> None:
    """A cut receipt reports the fit of the placement that actually ships (#16039).

    ``rms_after_m`` is the receipt's only "after" number, so a clamp that
    rewrites an offset without refreshing it certifies a fit the shipped
    model does not have.
    """
    q, points = swing
    first = _shifted(truth, 0.08)
    valid = np.ones(points.shape[:2], dtype=bool)
    labels = tuple(truth)
    step_settings = PlacementSettings(max_move_m=0.03)

    placed1, report1, centres1 = replaced_attachments(
        plant.create_ik, points, valid, labels, first, q, step_settings, keep_bodies=()
    )
    pass1, _ = clamp_to_first_placement(
        placed1,
        first,
        report1,
        max_total_move_m=0.05,
        prev_attachments=first,
        fit_centres=centres1,
    )
    placed, report, centres = replaced_attachments(
        plant.create_ik, points, valid, labels, pass1, q, step_settings, keep_bodies=()
    )
    stale = json.loads(json.dumps(report))

    shipped, clamped = clamp_to_first_placement(
        placed,
        first,
        report,
        max_total_move_m=0.05,
        prev_attachments=pass1,
        fit_centres=centres,
    )
    assert clamped["clamped_markers"] == sorted(truth)

    bodies = sorted({body for body, _ in truth.values()})
    rotations, origins = segment_poses(plant.create_ik, bodies, q)
    for index, (label, (body, _)) in enumerate(truth.items()):
        measured = _local_positions(rotations, origins, points, index, body)
        entry, cut = clamped["markers"][label], stale["markers"][label]
        assert entry["rms_after_m"] == pytest.approx(
            _rms_to(measured, shipped[label][1]), rel=1e-9
        )
        assert entry["rms_after_m"] > cut["rms_after_m"]
        assert entry["rms_before_m"] == cut["rms_before_m"]
    assert clamped["rms_after_m"] == pytest.approx(
        _pooled(clamped["markers"], "rms_after_m"), rel=1e-9
    )
    assert clamped["rms_after_m"] > stale["rms_after_m"]


def test_clamp_leaves_the_receipt_rms_alone_when_nothing_is_cut(
    plant, truth, swing
) -> None:
    """Inside the budget the receipt keeps the numbers the placement reported."""
    q, points = swing
    first = _shifted(truth, 0.08)
    valid = np.ones(points.shape[:2], dtype=bool)
    placed, report, centres = replaced_attachments(
        plant.create_ik,
        points,
        valid,
        tuple(truth),
        first,
        q,
        PlacementSettings(max_move_m=0.03),
        keep_bodies=(),
    )
    before = json.loads(json.dumps(report))
    shipped, clamped = clamp_to_first_placement(
        placed,
        first,
        report,
        max_total_move_m=0.05,
        prev_attachments=first,
        fit_centres=centres,
    )
    assert clamped["clamped_markers"] == []
    assert shipped == placed
    assert clamped["rms_after_m"] == before["rms_after_m"]
    for label, entry in clamped["markers"].items():
        assert entry["rms_after_m"] == before["markers"][label]["rms_after_m"]
        assert entry["rms_before_m"] == before["markers"][label]["rms_before_m"]


def test_clamp_restates_the_rms_of_only_the_markers_it_cuts() -> None:
    """A cut marker's RMS is recomputed at the shipped offset; the rest stand."""
    stale_pooled = float(np.sqrt((5 * 0.01**2 + 10 * 0.02**2) / 15))
    report: dict[str, Any] = {
        "rms_after_m": stale_pooled,
        "markers": {
            "CUT": {
                "body": "Spine",
                "moved_m": 0.06,
                "rms_before_m": 0.09,
                "rms_after_m": 0.01,
                "frames_used": 5,
            },
            "KEPT": {
                "body": "Spine",
                "moved_m": 0.04,
                "rms_before_m": 0.07,
                "rms_after_m": 0.02,
                "frames_used": 10,
            },
        },
    }
    first = {"CUT": ("Spine", (0.0, 0.0, 0.10)), "KEPT": ("Spine", (0.0, 0.0, 0.10))}
    placed = {"CUT": ("Spine", (0.0, 0.0, 0.16)), "KEPT": ("Spine", (0.0, 0.0, 0.14))}
    # Every measurement of CUT sits at 0.15, so its spread about the centre is nil.
    centres = {"CUT": (0.0, 0.0, 0.15), "KEPT": (0.0, 0.0, 0.15)}

    shipped, clamped = clamp_to_first_placement(
        placed,
        first,
        report,
        max_total_move_m=0.05,
        prev_attachments=first,
        fit_centres=centres,
    )

    assert clamped["clamped_markers"] == ["CUT"]
    np.testing.assert_allclose(shipped["CUT"][1], (0.0, 0.0, 0.15), atol=1e-12)
    assert shipped["KEPT"] == placed["KEPT"]
    assert clamped["markers"]["CUT"]["rms_after_m"] == pytest.approx(0.0, abs=1e-12)
    assert clamped["markers"]["KEPT"]["rms_after_m"] == 0.02
    assert clamped["markers"]["KEPT"]["rms_before_m"] == 0.07
    assert clamped["rms_after_m"] == pytest.approx(
        float(np.sqrt((5 * 0.0**2 + 10 * 0.02**2) / 15))
    )
    assert clamped["rms_after_m"] != stale_pooled
    json.dumps(clamped)


def test_a_marker_a_float_past_the_budget_is_not_reported_as_cut() -> None:
    """The receipt says which markers were cut, so a cut must move something.

    At the stock defaults the per-pass cap and the cumulative budget are the same
    0.05 m, so a limited marker lands exactly on the budget and re-measuring it
    can come out one float above. Naming that a cut reports a clamp that moved
    the marker by an attometre, and it is the default/default pair no test
    covered: every other case here pins 0.03 per-pass against 0.05 cumulative.
    """
    budget = DEFAULT_MAX_TOTAL_MOVE_M
    edge = float(np.nextafter(budget, np.inf))
    report: dict[str, Any] = {
        "rms_after_m": 0.01,
        "markers": {
            "EDGE": {
                "body": "Spine",
                "moved_m": budget,
                "rms_before_m": 0.09,
                "rms_after_m": 0.01,
                "frames_used": 5,
            },
            "OVER": {
                "body": "Spine",
                "moved_m": 0.06,
                "rms_before_m": 0.09,
                "rms_after_m": 0.01,
                "frames_used": 5,
            },
        },
    }
    first = {"EDGE": ("Spine", (0.0, 0.0, 0.0)), "OVER": ("Spine", (0.0, 0.0, 0.0))}
    placed = {
        "EDGE": ("Spine", (0.0, 0.0, edge)),
        "OVER": ("Spine", (0.0, 0.0, 0.0501)),
    }

    shipped, clamped = clamp_to_first_placement(
        placed, first, report, max_total_move_m=budget, prev_attachments=first
    )

    assert clamped["clamped_markers"] == ["OVER"]
    assert clamped["markers"]["EDGE"]["clamped"] is False
    assert shipped["EDGE"] == placed["EDGE"]
    assert clamped["markers"]["EDGE"]["total_move_from_first_m"] == pytest.approx(
        edge, abs=1e-15
    )
    assert clamped["markers"]["OVER"]["clamped"] is True
    np.testing.assert_allclose(shipped["OVER"][1], (0.0, 0.0, budget), atol=1e-12)
    json.dumps(clamped)
