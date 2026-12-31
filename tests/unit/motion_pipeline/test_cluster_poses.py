"""Rigid marker registration and conversion receipts for #17899."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from src.shared.python.motion_pipeline import (
    Marker,
    MarkerFrame,
    MarkerTrajectory,
    sinks,
)
from src.shared.python.motion_pipeline import transforms
from src.shared.python.motion_pipeline.sources import C3DAdapter, RW3Adapter
from tests.helpers.ezc3d_support import require_ezc3d

pytestmark = pytest.mark.unit
_LOCAL = {"a": (0.1, 0, 0), "b": (0, 0.2, 0), "c": (0, 0, 0.3), "d": (0, 0, 0)}
_TEMPLATE = {"Hand": _LOCAL}
_TURN = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
_OFFSET = [0.4, -0.1, 1.2]


def _capture() -> MarkerTrajectory:
    frames = []
    for i, rotation in enumerate((np.eye(3), _TURN)):
        markers = {}
        for name, point in reversed(_LOCAL.items()):
            x, y, z = rotation @ point + i * np.array(_OFFSET)
            markers[name] = Marker(name=name, x=x, y=y, z=z)
        frames.append(
            MarkerFrame(timestamp=i / 100, frame_index=7 + i, markers=markers)
        )
    return MarkerTrajectory(id="external", frames=frames, metadata={"fps": 100.0})


def test_fit_visible_subset_and_noisy_cluster() -> None:
    raw = _capture()
    raw.frames[0].markers["d"].occluded = True
    raw.frames[1].markers["b"].z += 0.0005
    before = raw.model_dump()
    templates = {
        **_TEMPLATE,
        "Shifted": {k: (x + 1, y, z) for k, (x, y, z) in _LOCAL.items()},
    }
    result = transforms.reconstruct_clusters(raw, templates, allow_lossy=True)
    assert raw.model_dump() == before
    assert result.metadata["fidelity"] == "reconstructed"
    assert result.rotations is not None
    np.testing.assert_allclose(result.rotations[0]["Hand"], np.eye(3), atol=1e-12)
    assert result.frames[0].markers["Shifted"].x == pytest.approx(-1)
    assert result.frames[1].frame_index == 8
    rotation = np.array(result.rotations[1]["Hand"])
    np.testing.assert_allclose(rotation, _TURN, atol=0.002)
    marker = result.frames[1].markers["Hand"]
    origin = [marker.x, marker.y, marker.z]
    np.testing.assert_allclose(origin, _OFFSET, atol=0.0003)
    errors = []
    for name, point in _LOCAL.items():
        m = raw.frames[1].markers[name]
        errors.append(np.linalg.norm(rotation @ point + origin - [m.x, m.y, m.z]))
    residuals = result.metadata["cluster_rms_m"]
    assert residuals[0]["Hand"] < 1e-12
    assert 0 < residuals[1]["Hand"] < 0.0005
    assert residuals[1]["Hand"] == pytest.approx(np.sqrt(np.mean(np.square(errors))))


def test_untagged_c3d_to_rw3(tmp_path: Path) -> None:
    require_ezc3d()
    src, dst = tmp_path / "external.c3d", tmp_path / "fit.rw3"
    sinks.write_any(_capture(), src)
    raw = C3DAdapter().load_tagged(src)
    assert "ud_triad" not in raw.metadata
    result = transforms.reconstruct_clusters(raw, _TEMPLATE, allow_lossy=True)
    assert (
        sinks.inspect_conversion(result, "rw3", source_path=src).fidelity
        == "reconstructed"
    )
    receipt = sinks.write_any(result, dst, source_path=src)
    assert (
        receipt.fidelity
        == json.loads(Path(f"{dst}.receipt.json").read_text())["fidelity"]
        == "reconstructed"
    )
    restored = RW3Adapter().load(dst)
    assert restored.sensor_frames == {"Hand": None}
    np.testing.assert_allclose(restored.rotations[1]["Hand"], _TURN, atol=1e-6)
    assert (
        sinks.inspect_conversion(restored, "json", source_path=dst).fidelity
        == "reconstructed"
    )
    assert sinks.inspect_conversion(result, "trc").fidelity == "lossy"


@pytest.mark.parametrize("options", [{}, {"allow_lossy": False}, {"allow_lossy": 1}])
def test_fit_requires_explicit_consent(options: dict[str, bool]) -> None:
    with pytest.raises(sinks.LossyConversionError, match="allow_lossy=True"):
        transforms.reconstruct_clusters(_capture(), _TEMPLATE, **options)


@pytest.mark.parametrize("problem", ["occluded", "line", "collapsed", "bad label"])
def test_no_partial_results(problem: str) -> None:
    raw = _capture()
    markers = raw.frames[1].markers
    if problem == "occluded":
        del markers["a"]
        markers["b"].occluded = True
    elif problem == "bad label":
        markers["a"].name = "b"
    else:
        for i, marker in enumerate(markers.values()):
            marker.x = i if problem == "line" else 0
            marker.y = marker.z = 0
    with pytest.raises(ValueError, match="Hand.*frame 1"):
        transforms.reconstruct_clusters(raw, _TEMPLATE, allow_lossy=True)


@pytest.mark.parametrize(
    "template",
    [
        {},
        {"": _LOCAL},
        {"Hand": {"a": (1, 0, 0), "b": (0, 0, 0)}},
        {"Hand": {k: (i, 0, 0) for i, k in enumerate(_LOCAL)}},
        {"Hand": {**_LOCAL, "d": (0, 0, float("nan"))}},
        {"Hand": {**_LOCAL, "d": (True, 0, 0)}},
    ],
)
def test_invalid_template(template: dict) -> None:
    with pytest.raises(ValueError, match="template"):
        transforms.reconstruct_clusters(_capture(), template, allow_lossy=True)


def test_preserve_pose_and_tag_boundaries() -> None:
    raw = _capture()
    raw.metadata["ud_triad"] = {}
    with pytest.raises(ValueError, match="triad"):
        transforms.reconstruct_clusters(raw, _TEMPLATE, allow_lossy=True)
    raw.rotations = [{}, {}]
    raw.metadata.clear()
    with pytest.raises(ValueError, match="pose"):
        transforms.reconstruct_clusters(raw, _TEMPLATE, allow_lossy=True)


def test_standalone_import() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from src.shared.python.motion_pipeline.transforms import reconstruct_clusters
assert not set(sys.modules).intersection(
    'mujoco pydrake pinocchio opensim matplotlib PyQt5 PyQt6 PySide6 fastapi'.split())
""",
        ],
        cwd=Path(__file__).resolve().parents[3],
        check=True,
    )


def test_symmetric_reflection_has_no_unique_proper_fit() -> None:
    """A mirrored regular tetrahedron has three equal singular values."""
    tetra = {"a": (1, 1, 1), "b": (1, -1, -1), "c": (-1, 1, -1), "d": (-1, -1, 1)}
    raw = _capture()
    for frame in raw.frames:
        for label, (x, y, z) in tetra.items():
            frame.markers[label] = Marker(name=label, x=-x, y=y, z=z)
    with pytest.raises(ValueError, match="Hand.*frame 0.*ambiguous"):
        transforms.reconstruct_clusters(raw, {"Hand": tetra}, allow_lossy=True)


@pytest.mark.parametrize("line_in_template", [False, True])
def test_oblique_line_is_still_degenerate_after_translation(
    line_in_template: bool,
) -> None:
    """Centimetre spacing at metre offsets introduces rounding during centering."""
    raw = _capture()
    line = {k: (1 + i / 100, 2 + i / 100, 3 + i / 100) for i, k in enumerate(_LOCAL)}
    if line_in_template:
        template = {"Hand": line}
    else:
        template = _TEMPLATE
        for label, (x, y, z) in line.items():
            raw.frames[0].markers[label] = Marker(name=label, x=x, y=y, z=z)
    with pytest.raises(ValueError, match="Hand at frame 0: degenerate"):
        transforms.reconstruct_clusters(raw, template, allow_lossy=True)


def test_small_translated_triangle_preserves_observable_rotation() -> None:
    raw = _capture()
    triangle = {"a": (0.001, 0, 0), "b": (0, 0.001, 0), "c": (0, 0, 0)}
    for frame in raw.frames:
        for name, (x, y, z) in triangle.items():
            frame.markers[name] = Marker(name=name, x=1 - y, y=2 + x, z=3 + z)
    result = transforms.reconstruct_clusters(raw, {"Hand": triangle}, allow_lossy=True)
    assert result.rotations is not None
    np.testing.assert_allclose(result.rotations[0]["Hand"], _TURN, atol=1e-12)


@pytest.mark.parametrize("thin_in_template", [False, True])
def test_nearly_collinear_cluster_is_rejected(thin_in_template: bool) -> None:
    """Sub-millimetre scatter about a line cannot fix the roll about that line."""
    raw = _capture()
    thin = {"a": (0, 0, 0), "b": (0.1, 0.0002, 0), "c": (0.2, 0, 0.0002)}
    raw.frames = raw.frames[:1]
    template = {"Hand": thin if thin_in_template else {k: _LOCAL[k] for k in thin}}
    if not thin_in_template:
        for name, (x, y, z) in thin.items():
            raw.frames[0].markers[name] = Marker(name=name, x=x, y=y, z=z)
    with pytest.raises(ValueError, match="Hand at frame 0: .*collinear"):
        transforms.reconstruct_clusters(raw, template, allow_lossy=True)


def test_seeded_noise_recovers_known_rigid_motion() -> None:
    """Errors must stay near the 0.2 mm synthetic noise for general rotations."""
    rng = np.random.default_rng(17899)
    raw = _capture()
    raw.frames, truth = [], []
    for i in range(50):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        rotation = q * np.linalg.det(q)
        origin = rng.uniform(-2, 2, 3)
        markers = {}
        for name, point in _LOCAL.items():
            x, y, z = rotation @ point + origin + rng.normal(0, 0.0002, 3)
            markers[name] = Marker(name=name, x=x, y=y, z=z)
        raw.frames.append(MarkerFrame(timestamp=i / 100, markers=markers))
        truth.append((rotation, origin))
    result = transforms.reconstruct_clusters(raw, _TEMPLATE, allow_lossy=True)
    assert result.rotations is not None
    for i, (rotation, origin) in enumerate(truth):
        fitted = np.array(result.rotations[i]["Hand"])
        assert np.linalg.det(fitted) == pytest.approx(1)
        np.testing.assert_allclose(fitted, rotation, atol=0.01)
        m = result.frames[i].markers["Hand"]
        np.testing.assert_allclose([m.x, m.y, m.z], origin, atol=0.002)
        assert 0 < result.metadata["cluster_rms_m"][i]["Hand"] < 0.001
