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


# --- WP-3 AC field set: wedge bounds, lateral ribbon edges, FSP MD-MF window ---

_AC_FRAME_KEYS = (
    "wedge_lo_deg",
    "wedge_hi_deg",
    "ribbon_edge_a_xyz",
    "ribbon_edge_b_xyz",
)


def _ac_frame(t_s: float = 0.0, valid: bool = True, **kw: object) -> IspSceneFrameV1:
    """Frame carrying the full AC overlay set (wedge sector + lateral ribbon edges)."""
    values: dict[str, object] = {
        "wedge_lo_deg": -25.0,
        "wedge_hi_deg": 28.5,
        "ribbon_edge_a_xyz": (0.05, 0.25, 0.15),
        "ribbon_edge_b_xyz": (-0.05, 0.25, -0.11),
    }
    values.update(kw)
    if not valid:
        values = dict.fromkeys(values, None)
        values["degeneracy_flags"] = ("low_tip",)
    return _frame(t_s, valid=valid, **values)  # type: ignore[arg-type]


def _list_or_none(vec: tuple[float, ...] | None) -> list[float] | None:
    """Serialise an optional vector for comparison against raw fixture JSON."""
    return list(vec) if vec is not None else None


def test_ac_fields_default_none_and_roundtrip() -> None:
    """Old scenes stay valid without AC fields; AC fields round-trip losslessly."""
    plain = _frame()
    assert plain.wedge_lo_deg is None
    assert plain.ribbon_edge_a_xyz is None
    assert all(k in plain.to_dict() for k in _AC_FRAME_KEYS)
    scene = IspSceneV1(
        frames=(_ac_frame(0.0), _ac_frame(0.02, valid=False)),
        fsp=FspOverlayV1(
            (0.0, 0.0, 0.05),
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            0.00125,
            md_s=-0.032,
            mf_s=0.041,
        ),
    )
    assert IspSceneV1.from_dict(json.loads(scene.to_json())) == scene


def test_wedge_bounds_require_ordered_finite_pair() -> None:
    """Wedge sector bounds are a finite, ordered pair within one full turn."""
    with pytest.raises(ValueError, match="wedge"):
        _ac_frame(wedge_hi_deg=None)
    with pytest.raises(ValueError, match="wedge"):
        _ac_frame(wedge_lo_deg=30.0, wedge_hi_deg=30.0)
    with pytest.raises(ValueError, match="wedge"):
        _ac_frame(wedge_lo_deg=math.nan)
    with pytest.raises(ValueError, match="wedge"):
        _ac_frame(wedge_lo_deg=-400.0, wedge_hi_deg=400.0)


def test_ribbon_edges_require_finite_pair() -> None:
    """The two lateral ribbon edges are pinned together with finite coordinates."""
    with pytest.raises(ValueError, match="ribbon"):
        _ac_frame(ribbon_edge_b_xyz=None)
    with pytest.raises(ValueError, match="ribbon"):
        _ac_frame(ribbon_edge_a_xyz=(math.inf, 0.25, 0.15))


def test_fsp_md_mf_window_must_be_ordered_finite_pair() -> None:
    """Kwon MD-MF window on the FSP overlay is a strictly ordered finite pair."""
    base = (
        (0.0, 0.0, 0.05),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        0.00125,
    )
    assert FspOverlayV1(*base).md_s is None
    assert FspOverlayV1(*base, md_s=-0.032, mf_s=0.041).mf_s == 0.041
    with pytest.raises(ValueError, match="md/mf"):
        FspOverlayV1(*base, md_s=0.041, mf_s=-0.032)
    with pytest.raises(ValueError, match="md/mf"):
        FspOverlayV1(*base, md_s=0.0, mf_s=0.0)
    with pytest.raises(ValueError, match="md/mf"):
        FspOverlayV1(*base, md_s=math.nan, mf_s=0.041)
    with pytest.raises(ValueError, match="md/mf"):
        FspOverlayV1(*base, md_s=-0.032, mf_s=None)


def test_pinned_wedge_fixture_carries_ac_fields() -> None:
    """The pinned wedge fixture exercises every AC field, including a gap frame."""
    raw = json.loads((FIXTURE_DIR / "wedge_ribbon_fsp.v1.json").read_text("utf-8"))
    assert raw["schema_version"] == SCHEMA_VERSION
    assert len(raw["frames"]) == 6
    for frame in raw["frames"]:
        assert frame["valid"] is False or all(k in frame for k in _AC_FRAME_KEYS)
    assert {"md_s", "mf_s"} <= set(raw["fsp"])
    scene = IspSceneV1.from_dict(raw)
    assert IspSceneV1.from_dict(scene.to_dict()) == scene
    impact = next(f for f in scene.frames if f.t_s == 0.0)
    assert impact.wedge_lo_deg is not None and impact.wedge_lo_deg < 0.0
    assert impact.wedge_hi_deg is not None and impact.wedge_hi_deg > 0.0
    assert impact.ribbon_edge_a_xyz is not None
    assert impact.ribbon_edge_b_xyz is not None
    gap = scene.frames[-1]
    assert not gap.valid
    assert gap.wedge_lo_deg is None and gap.ribbon_edge_a_xyz is None
    assert scene.fsp is not None
    assert scene.fsp.md_s is not None and scene.fsp.md_s < 0.0
    assert scene.fsp.mf_s is not None and scene.fsp.mf_s > 0.0


@pytest.mark.parametrize(
    "filename",
    [
        "nominal_sweep.v1.json",
        "invalid_gaps.v1.json",
        "fixed_shaft_hub_twist.v1.json",
        "wedge_ribbon_fsp.v1.json",
    ],
)
def test_visualizer_export_matches_pinned_fixtures(
    tmp_path: Path, filename: str
) -> None:
    """Each pinned fixture survives the thin export hook field-for-field."""
    raw = json.loads((FIXTURE_DIR / filename).read_text("utf-8"))
    scene = IspSceneV1.from_dict(raw)
    out_path = tmp_path / f"exported_{filename}"
    assert SwingPlaneVisualizer().export_isp_scene_json(out_path, scene) == out_path
    loaded = IspSceneV1.from_dict(json.loads(out_path.read_text("utf-8")))
    assert loaded == scene
    assert len(loaded.frames) == len(raw["frames"])
    for got, want in zip(loaded.frames, raw["frames"], strict=True):
        assert got.t_s == want["t_s"]
        assert list(got.hub_m) == want["hub_m"]
        assert list(got.head_m) == want["head_m"]
        assert list(got.shaft_s) == want["shaft_s"]
        assert got.valid == want["valid"]
        assert got.wedge_lo_deg == want.get("wedge_lo_deg")
        assert got.wedge_hi_deg == want.get("wedge_hi_deg")
        assert _list_or_none(got.ribbon_edge_a_xyz) == want.get("ribbon_edge_a_xyz")
        assert _list_or_none(got.ribbon_edge_b_xyz) == want.get("ribbon_edge_b_xyz")
    want_fsp = raw.get("fsp") or {}
    if want_fsp:
        assert loaded.fsp is not None
        assert loaded.fsp.md_s == want_fsp.get("md_s")
        assert loaded.fsp.mf_s == want_fsp.get("mf_s")
