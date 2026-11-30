"""Tests for versioned isp_scene.v1 schema and SwingPlaneVisualizer export."""

from __future__ import annotations

import json
import math
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from src.shared.python.biomechanics.isp_scene_schema import (
    COORDINATE_FRAME,
    SCHEMA_VERSION,
    FspOverlayV1,
    IspSceneFrameV1,
    IspSceneV1,
    MacKenzieForceV1,
)
from src.shared.python.biomechanics.swing_plane_visualization import (
    SwingPlaneVisualizer,
)

pytestmark = pytest.mark.unit

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "isp_scene"


def _frame(t_s: float = 0.0, valid: bool = True, **kw: object) -> IspSceneFrameV1:
    """Create a valid or overridden IspSceneFrameV1 for unit tests."""
    force = MacKenzieForceV1(120.0, 45.0, -15.0, 42.5) if valid else None
    omega = (0.0, 0.0, 1.5) if valid else None
    defaults: dict[str, object] = {
        "t_s": t_s,
        "hub_m": (0.0, 0.0, 1.0),
        "head_m": (0.0, 0.0, 0.0),
        "shaft_s": (0.0, 0.0, -1.0),
        "tangent_t": (1.0, 0.0, 0.0),
        "normal_n": (0.0, -1.0, 0.0),
        "valid": valid,
        "degeneracy_flags": (),
        "mackenzie_force": force,
        "omega_plane_rad_s": omega,
        "inclination_rate_deg_s": -12.0 if valid else None,
    }
    defaults.update(kw)
    return IspSceneFrameV1(**defaults)  # type: ignore[arg-type]


def test_schema_constants_and_frozen_dataclasses() -> None:
    """Verify schema version constants and frozen dataclass immutability."""
    assert SCHEMA_VERSION == "isp_scene.v1"
    assert COORDINATE_FRAME == "world_z_up"
    frame = _frame()
    scene = IspSceneV1(frames=(frame,))
    with pytest.raises(FrozenInstanceError):
        frame.t_s = 1.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        scene.schema_version = "other"  # type: ignore[misc]


def test_scene_roundtrip_dict_and_json_file(tmp_path: Path) -> None:
    """Verify round-trip serialization through dict, JSON string, and file."""
    fsp = FspOverlayV1(
        (0.0, 0.0, 0.5), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.004
    )
    scene = IspSceneV1(frames=(_frame(0.0), _frame(0.01)), fsp=fsp, metadata={"k": 1})
    assert IspSceneV1.from_dict(json.loads(scene.to_json())) == scene
    out_path = tmp_path / "nested" / "scene.v1.json"
    assert scene.write_json(out_path) == out_path
    assert IspSceneV1.from_dict(json.loads(out_path.read_text("utf-8"))) == scene


def test_strict_validation_errors() -> None:
    """Verify schema version, monotonic time, basis, and finiteness rejections."""
    with pytest.raises(ValueError, match="schema_version"):
        IspSceneV1(schema_version="isp_scene.v2", frames=(_frame(),))
    with pytest.raises(ValueError, match="coordinate_frame"):
        IspSceneV1(coordinate_frame="y_up", frames=(_frame(),))
    with pytest.raises(ValueError, match="monotonic"):
        IspSceneV1(frames=(_frame(0.02), _frame(0.01)))
    with pytest.raises(ValueError, match="monotonic"):
        IspSceneV1(frames=(_frame(0.02), _frame(0.02)))
    with pytest.raises(ValueError, match="unit"):
        _frame(shaft_s=(0.0, 0.0, -2.0))
    with pytest.raises(ValueError, match="orthogonal"):
        _frame(tangent_t=(0.0, 0.0, -1.0))
    with pytest.raises(ValueError, match="finite"):
        _frame(t_s=math.nan)
    with pytest.raises(ValueError, match="finite"):
        _frame(hub_m=(math.inf, 0.0, 1.0))
    with pytest.raises(ValueError, match="finite"):
        MacKenzieForceV1(1.0, 2.0, 3.0, math.nan)


def test_invalid_frame_allows_degenerate_zero_basis() -> None:
    """Verify valid=False frames allow degenerate zero vectors."""
    zero = (0.0, 0.0, 0.0)
    bad = _frame(
        t_s=0.05,
        valid=False,
        tangent_t=zero,
        normal_n=zero,
        degeneracy_flags=("low_tip",),
    )
    scene = IspSceneV1(frames=(_frame(0.0), bad))
    assert scene.frames[1].valid is False
    assert scene.frames[1].degeneracy_flags == ("low_tip",)


@pytest.mark.parametrize(
    "filename",
    ["nominal_sweep.v1.json", "invalid_gaps.v1.json", "fixed_shaft_hub_twist.v1.json"],
)
def test_pinned_fixtures_validate_and_roundtrip(filename: str) -> None:
    """Verify each pinned isp_scene.v1 fixture loads, validates, and round-trips."""
    raw = json.loads((FIXTURE_DIR / filename).read_text(encoding="utf-8"))
    scene = IspSceneV1.from_dict(raw)
    assert scene.schema_version == SCHEMA_VERSION
    assert 6 <= len(scene.frames) <= 8
    assert IspSceneV1.from_dict(scene.to_dict()) == scene


def _load_fixture(name: str) -> IspSceneV1:
    """Load and parse a pinned ISP fixture by filename."""
    return IspSceneV1.from_dict(json.loads((FIXTURE_DIR / name).read_text("utf-8")))


def test_pinned_fixture_semantics() -> None:
    """Verify domain-specific properties of the three pinned ISP fixtures."""
    nominal = _load_fixture("nominal_sweep.v1.json")
    assert all(f.valid and f.mackenzie_force is not None for f in nominal.frames)
    assert nominal.fsp is not None

    gaps = _load_fixture("invalid_gaps.v1.json")
    assert any(not f.valid and len(f.degeneracy_flags) > 0 for f in gaps.frames)
    dts = [
        gaps.frames[i + 1].t_s - gaps.frames[i].t_s for i in range(len(gaps.frames) - 1)
    ]
    assert max(dts) > 3.0 * min(dts)

    twist = _load_fixture("fixed_shaft_hub_twist.v1.json")
    assert len({f.shaft_s for f in twist.frames}) == 1
    assert len({f.tangent_t for f in twist.frames}) == len(twist.frames)
    assert len({f.normal_n for f in twist.frames}) == len(twist.frames)


def test_visualizer_export_isp_scene_json(tmp_path: Path) -> None:
    """Verify SwingPlaneVisualizer.export_isp_scene_json writes validated JSON."""
    viz = SwingPlaneVisualizer()
    scene = IspSceneV1(frames=(_frame(0.0), _frame(0.02)))
    out_path = tmp_path / "viz_isp.v1.json"
    assert viz.export_isp_scene_json(out_path, scene) == out_path
    assert out_path.exists()
    assert IspSceneV1.from_dict(json.loads(out_path.read_text("utf-8"))) == scene
