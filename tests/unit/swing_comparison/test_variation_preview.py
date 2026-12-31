"""Flexible-shaft movie contract (#17880)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.swing_comparison import variation_preview as preview
from src.shared.python.swing_comparison.variation import (
    SwingSample,
    SwingVariationBundle,
    SwingVariationSet,
)

pytestmark = pytest.mark.unit


def suite(source: str = "fixture", /, **changes: object) -> SwingVariationSet:
    data = json.loads(
        (Path(__file__).parent / "fixtures/variation_v1.json").read_text()
    )
    bundles = []
    for i, arc in enumerate((1, 1, 1.12, 0.88)):
        run = dict(
            data,
            source=source,
            bundle_id=str(i),
            arc_length_scale=arc,
            validity="model_dependent",
            achieved_chs_mph=125 if i == 1 else 110,
        )
        run["samples"] = [
            dict(row, shaft_q=[0.02 * j], loads={"joint_torques_nm": [10 * i + j]})
            for j, row in enumerate(data["samples"])
        ]
        run["samples"][1]["phase"] = 0.2 + 0.1 * i
        if i == 1:
            run.update(changes)
        bundles.append(run)
    return SwingVariationSet.model_validate_json(
        json.dumps(
            {
                "schema_version": "1.0",
                "baseline_id": data["baseline_id"],
                "bundles": bundles,
            }
        )
    )


def pose(run: SwingVariationBundle, sample: SwingSample) -> preview.Pose:
    assert sample.shaft_q
    x = sample.body_q[0]
    return preview.Pose(
        ((x, 1), (x + sample.shaft_q[0], 0.5), (x, 0)),
        ((0, 0), (0, 1), (x, 1)),
        (20, 0),
    )


def test_shared_camera_scale_and_events() -> None:
    movie = preview.prepare(suite(), pose)
    assert movie.stamp == "FIXTURE DATA"
    assert movie.peak_nm == 33 and movie.peak_n == 20
    for track in movie.tracks:
        assert track is not None
        assert track.shaft[[0, 60, 96, 120], 0, 0] == pytest.approx([0, 1, 0.3, -0.3])
        assert track.shaft[96, 1, 0] == pytest.approx(0.34)
    assert movie.tracks[0] is not None
    assert movie.tracks[0].torque is not None
    assert movie.tracks[0].torque[96] == 2


def test_failure_never_reaches_projector() -> None:
    failed = suite(
        validity="solver_failed",
        samples=[],
        failure_reason="miss",
        top_index=None,
        impact_index=None,
        achieved_chs_mph=None,
    )
    movie = preview.prepare(failed, pose)
    assert movie.tracks[1] is None
    assert movie.stamp == "FIXTURE DATA"
    assert "solver failed" in movie.caption(1)
    with pytest.raises(ValueError, match="live"):
        preview.prepare(failed, pose, approve=lambda _: True)


@pytest.mark.parametrize("source", ["fixture", "measured", "solver"])
def test_live_requires_solver_and_independent_acceptance(source: str) -> None:
    runs = suite(source)
    with pytest.raises(ValueError, match="live"):
        preview.prepare(runs, pose, approve=lambda b: b.bundle_id != "3")
    if source == "solver":
        assert preview.prepare(runs, pose).stamp == "PREVIEW ONLY"
        assert preview.prepare(runs, pose, approve=lambda _: True).stamp == ""
    else:
        with pytest.raises(ValueError, match="live"):
            preview.prepare(runs, pose, approve=lambda _: True)


@pytest.mark.parametrize(
    "key,value",
    [
        ("achieved_chs_mph", 124.89),
        ("shaft_model_id", "other"),
        ("arc_length_scale", 1.12),
    ],
)
def test_reject_wrong_series(key: str, value: object) -> None:
    with pytest.raises(ValueError, match="preset"):
        preview.prepare(suite(**{key: value}), pose)


def test_refuse_invalid_geometry() -> None:
    def broken(run: SwingVariationBundle, sample: SwingSample) -> preview.Pose:
        return preview.Pose(((0, 1), (0, float("nan")), (0, 0)), ((0, 1), (1, 0)))

    with pytest.raises(ValueError, match="geometry"):
        preview.prepare(suite(), broken)


def test_real_movies_match_each_quadrant(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    out = tmp_path / "previews"
    preview.render_previews(suite(), pose, out)
    assert {p.stem for p in out.glob("*.mp4")} == {
        "baseline",
        "125mph",
        "longer",
        "shorter",
        "comparison",
    }

    def first(name: str) -> np.ndarray:
        reader = cv2.VideoCapture(str(out / f"{name}.mp4"))
        try:
            assert reader.get(cv2.CAP_PROP_FRAME_COUNT) == 121
            ok, image = reader.read()
            assert ok
            return np.asarray(image, dtype=float)
        finally:
            reader.release()

    grid = first("comparison")
    for i, name in enumerate(("baseline", "125mph", "longer", "shorter")):
        tile = first(name)
        h, w = tile.shape[:2]
        y, x = divmod(i, 2)
        assert grid.shape == (2 * h, 2 * w, 3)
        assert tile.std() > 10
        assert np.abs(grid[y * h : (y + 1) * h, x * w : (x + 1) * w] - tile).mean() < 4
    with pytest.raises(FileExistsError):
        preview.render_previews(suite(), pose, out)


def test_interpolate_signed_torques_before_taking_magnitude() -> None:
    rows = suite().bundles[1].model_dump(mode="json")["samples"]
    rows[0]["loads"]["joint_torques_nm"] = [-11]
    track = preview.prepare(suite(samples=rows), pose).tracks[1]
    assert track is not None and track.torque is not None
    assert track.torque[30] == pytest.approx(0)


def test_short_encode_never_publishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("cv2")
    monkeypatch.setattr(preview.Mp4Writer, "write", lambda *_: None)
    out = tmp_path / "empty"
    with pytest.raises(OSError, match="incomplete"):
        preview.render_previews(suite(), pose, out)
    assert not out.exists()


def test_unvalidated_copy_cannot_bypass_acceptance() -> None:
    runs = suite("solver")
    broken = runs.bundles[0].model_copy(update={"achieved_chs_mph": float("inf")})
    copied = runs.model_copy(update={"bundles": (broken, *runs.bundles[1:])})
    with pytest.raises(ValueError, match="finite"):
        preview.prepare(copied, pose, approve=lambda _: True)


def test_undecodable_frame_never_publishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cv2 = pytest.importorskip("cv2")
    monkeypatch.setattr(cv2.VideoCapture, "read", lambda *_: (False, None))
    out = tmp_path / "unreadable"
    with pytest.raises(OSError, match="incomplete"):
        preview.render_previews(suite(), pose, out)
    assert not out.exists()
