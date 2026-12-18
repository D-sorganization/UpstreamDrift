"""#15776 WP-4: renderer-neutral CoP pressure-trace glyph."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from src.shared.python.force_overlay.cop_trace_glyph import (
    CopColorMode,
    CopTraceGlyph,
    CopTraceSettings,
    build_cop_trace_glyph,
)

pytestmark = pytest.mark.unit

TIMES = (0.0, 0.1, 0.2, 0.3, 0.4)
COP = ((0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.2, 0.0, 0.0), None, (0.4, 0.0, 0.0))
SEG = (0, 0, 0, 0, 1)
VALID = (True, True, False, True, True)
FZ = (100.0, 200.0, 300.0, 0.0, 400.0)


def _build(**changes: Any) -> CopTraceGlyph:
    settings = dataclasses.replace(CopTraceSettings(), **changes)
    return build_cop_trace_glyph(TIMES, COP, SEG, VALID, fz_n=FZ, settings=settings)


def test_default_is_time_coloured_cividis() -> None:
    settings = CopTraceSettings()
    assert settings.color_mode is CopColorMode.TIME
    assert settings.colormap == "cividis"
    assert _build().legend is None


def test_trace_breaks_on_segment_id_and_skips_missing_cop() -> None:
    glyph = _build()
    assert [s.segment_id for s in glyph.segments] == [0, 1]
    assert [len(s.samples) for s in glyph.segments] == [3, 1]
    assert glyph.segments[0].samples[-1].time_s == 0.2


def test_out_of_hull_samples_are_flagged_hollow_dashed_not_clamped() -> None:
    sample = _build().segments[0].samples[2]
    assert sample.position == (0.2, 0.0, 0.0)
    assert sample.hollow and sample.dashed
    assert not _build().segments[0].samples[0].hollow


def test_time_colour_runs_the_ramp_over_the_trace() -> None:
    samples = [s for seg in _build().segments for s in seg.samples]
    assert samples[0].rgba != samples[-1].rgba
    assert all(0.0 <= c <= 1.0 for s in samples for c in s.rgba)


def test_fz_colour_adds_a_legend_in_newtons() -> None:
    glyph = _build(color_mode=CopColorMode.FZ)
    assert glyph.legend is not None
    assert (glyph.legend.min_n, glyph.legend.max_n) == (100.0, 400.0)
    assert glyph.legend.unit == "N"


def test_fz_mode_without_fz_fails_closed() -> None:
    settings = CopTraceSettings(color_mode=CopColorMode.FZ)
    with pytest.raises(ValueError, match="fz_n"):
        build_cop_trace_glyph(TIMES, COP, SEG, VALID, settings=settings)


@pytest.mark.parametrize(
    "bad",
    [
        {"times_s": (0.0, 0.1)},
        {"cop_segment_id": (0, 0)},
        {"bos_valid": (True,)},
        {"fz_n": (1.0,)},
    ],
)
def test_length_mismatch_raises(bad: dict[str, Any]) -> None:
    args: dict[str, Any] = {
        "times_s": TIMES,
        "cop_m": COP,
        "cop_segment_id": SEG,
        "bos_valid": VALID,
        "fz_n": FZ,
    }
    args.update(bad)
    with pytest.raises(ValueError, match="length"):
        build_cop_trace_glyph(**args)


def test_non_finite_and_bool_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="finite"):
        build_cop_trace_glyph(
            (0.0, float("nan")), ((0.0, 0.0, 0.0),) * 2, (0, 0), (True, True)
        )
    with pytest.raises(ValueError, match="finite"):
        build_cop_trace_glyph(
            (0.0, 1.0), ((0.0, 0.0, float("inf")), None), (0, 0), (True, True)
        )
    bool_flags: Any = (1, 0)
    with pytest.raises(TypeError, match="bool"):
        build_cop_trace_glyph((0.0, 1.0), (None, None), (0, 0), bool_flags)


def test_settings_validate_themselves() -> None:
    with pytest.raises(ValueError, match="colormap"):
        CopTraceSettings(colormap="viridis")
    with pytest.raises(ValueError, match="width"):
        CopTraceSettings(line_width_m=0.0)
    with pytest.raises(ValueError, match="stops"):
        CopTraceSettings(ramp_stops=((0.0, 0.0, 0.0),))


def test_dict_round_trip_is_lossless() -> None:
    glyph = _build(color_mode=CopColorMode.FZ)
    assert CopTraceGlyph.from_dict(glyph.to_dict()) == glyph
    with pytest.raises(ValueError, match="kind"):
        CopTraceGlyph.from_dict({**glyph.to_dict(), "kind": "other"})
