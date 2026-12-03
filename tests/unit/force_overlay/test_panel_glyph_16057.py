"""PanelGlyph and the optional GlyphSet.panels channel (#16057)."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.unit

from src.shared.python.force_overlay.glyphs import GlyphSet, LegendSpec, PanelGlyph

RGBA = (0.2, 0.6, 0.9, 0.4)


def _panel(**over):
    kw = {
        "centre": (0.1, 0.2, 0.5),
        "axes": np.eye(3),
        "half_extent_m": (0.9, 0.7),
        "rgba": RGBA,
        "label": "plane:kwon_fsp",
    }
    kw.update(over)
    return PanelGlyph(**kw)


def test_valid_panel_normalises_to_tuples() -> None:
    g = _panel()
    assert g.centre == (0.1, 0.2, 0.5)
    assert g.half_extent_m == (0.9, 0.7)
    assert g.axes[1] == (0.0, 1.0, 0.0)


def test_non_orthonormal_axes_raise() -> None:
    bad = np.eye(3)
    bad[:, 0] = (1.0, 0.2, 0.0)
    with pytest.raises(ValueError, match="orthonormal"):
        _panel(axes=bad)


@pytest.mark.parametrize("extent", [(0.0, 1.0), (-1.0, 1.0), (float("nan"), 1.0)])
def test_bad_half_extents_raise(extent) -> None:
    with pytest.raises(ValueError, match="half_extent_m"):
        _panel(half_extent_m=extent)


def test_left_handed_basis_is_flipped_not_rejected() -> None:
    g = _panel(axes=np.diag([1.0, 1.0, -1.0]))
    assert np.linalg.det(np.array(g.axes)) == pytest.approx(1.0)


def _set(panels=()):
    return GlyphSet(0.5, (), (), LegendSpec(), panels=tuple(panels))


def test_panels_roundtrip_through_dict() -> None:
    gs = _set([_panel()])
    back = GlyphSet.from_dict(gs.to_dict())
    assert back.panels == gs.panels


def test_empty_panels_are_omitted_so_old_documents_stay_identical() -> None:
    assert "panels" not in _set().to_dict()
    legacy = {
        "schema_version": "glyph-set-v1",
        "time_s": 0.0,
        "arrows": [],
        "torque_arcs": [],
        "legend": LegendSpec().to_dict(),
    }
    assert GlyphSet.from_dict(legacy).panels == ()


def test_unknown_keys_are_still_rejected() -> None:
    doc = _set([_panel()]).to_dict()
    doc["bogus"] = 1
    with pytest.raises(ValueError, match="Unknown keys"):
        GlyphSet.from_dict(doc)
