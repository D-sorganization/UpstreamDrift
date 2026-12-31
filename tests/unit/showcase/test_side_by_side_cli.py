"""CLI, layout, and pacing contracts for the showcase command (#17978)."""

from __future__ import annotations

import ast
from dataclasses import replace
import io
from itertools import combinations
import math
from pathlib import Path
import pytest

from src.shared.python.showcase.side_by_side_cli import (
    EXIT_CONTRACT_ERROR,
    EXIT_OK,
    EXIT_PATH_ERROR,
    EXIT_USAGE,
    FreezeFrameError,
    HudContractError,
    InputPathError,
    LayoutContractError,
    PacingContractError,
    Rect,
    build_pacing_schedule,
    build_showcase_layout,
    detect_freeze_frames,
    evaluate_hud_timeline,
    main,
    validate_cli_paths,
    validate_layout,
)


pytestmark = pytest.mark.unit


def _touch_valid_input(tmp_path: Path, name: str = "swing.c3d") -> Path:
    path = tmp_path / name
    path.write_bytes(b"C3D_HEADER_STUB")
    return path


def test_cli_validates_c3d_and_rw3_and_returns_zero(tmp_path: Path) -> None:
    for ext in ("swing.c3d", "swing.rw3"):
        src = _touch_valid_input(tmp_path, ext)
        out = tmp_path / "out.mp4"
        err = io.StringIO()
        code = main([str(src), str(out)], err_stream=err)
        assert code == EXIT_OK
        assert err.getvalue() == ""


def test_cli_rejects_unsupported_extensions_and_missing_files(tmp_path: Path) -> None:
    bad_src = _touch_valid_input(tmp_path, "swing.csv")
    out_mp4 = tmp_path / "out.mp4"
    err = io.StringIO()
    assert main([str(bad_src), str(out_mp4)], err_stream=err) == EXIT_PATH_ERROR
    assert "[showcase-cli]" in err.getvalue()

    good_src = _touch_valid_input(tmp_path, "swing.c3d")
    bad_out = tmp_path / "out.avi"
    with pytest.raises(InputPathError):
        validate_cli_paths(good_src, bad_out)

    with pytest.raises(InputPathError):
        validate_cli_paths(tmp_path / "missing.c3d", out_mp4)

    with pytest.raises(InputPathError):
        validate_cli_paths(tmp_path, out_mp4)


def test_cli_usage_error_returns_exit_code_2() -> None:
    err = io.StringIO()
    assert main(["--unknown-flag"], err_stream=err) == EXIT_USAGE


def test_1920x1080_layout_non_overlapping_contained_and_even() -> None:
    for width, height in ((1280, 720), (1282, 722), (3840, 2160)):
        validate_layout(build_showcase_layout(width=width, height=height))
    layout = build_showcase_layout()
    assert (layout.width, layout.height, layout.fps) == (1920, 1080, 30)
    assert layout.codec == "libx264"
    assert layout.pix_fmt == "yuv420p"
    assert layout.dark_theme is True
    assert layout.callout_banners == ()
    assert len(layout.panels) == 7

    rects = list(layout.panels.values())
    for rect in rects:
        assert rect.x >= 0 and rect.x + rect.width <= 1920
        assert rect.y >= 0 and rect.y + rect.height <= 1080
        assert rect.width % 2 == 0 and rect.height % 2 == 0

    for a, b in combinations(rects, 2):
        ix = max(0, min(a.x + a.width, b.x + b.width) - max(a.x, b.x))
        iy = max(0, min(a.y + a.height, b.y + b.height) - max(a.y, b.y))
        assert ix * iy == 0


def test_layout_rejects_overlap_and_odd_dimensions() -> None:
    layout = build_showcase_layout()
    bad_panels = dict(layout.panels)
    bad_panels["dtl_3d"] = Rect(x=100, y=72, width=640, height=1000)
    with pytest.raises(LayoutContractError):
        validate_layout(replace(layout, panels=bad_panels))
    with pytest.raises(LayoutContractError):
        build_showcase_layout(width=1919, height=1080)


def test_pacing_schedule_monotonic_and_freeze_frame_rejected() -> None:
    source_times = [i / 100.0 for i in range(151)]  # 0.00s..1.50s
    schedule = build_pacing_schedule(source_times, impact_frame=100, fps=30)
    ts = [frame.source_time_s for frame in schedule]
    assert len(ts) >= 2
    assert all(ts[i] < ts[i + 1] for i in range(len(ts) - 1))
    detect_freeze_frames(ts)

    with pytest.raises(FreezeFrameError):
        detect_freeze_frames([0.0, 0.02, 0.02, 0.04])
    with pytest.raises(FreezeFrameError):
        detect_freeze_frames([0.0, 0.02, 0.04], source_indices=[0, 2, 2])


@pytest.mark.parametrize("bad_speed", [True, False, math.nan, math.inf, -0.5, 0.0, 0.9])
def test_bool_nan_inf_and_bounds_rejected(bad_speed: object) -> None:
    source_times = [0.0, 0.5, 1.0]
    with pytest.raises(PacingContractError):
        build_pacing_schedule(source_times, impact_frame=1, swing_speed=bad_speed)  # type: ignore[arg-type]


def test_invalid_impact_frame_rejected() -> None:
    with pytest.raises(PacingContractError):
        build_pacing_schedule([0.0, 0.5, 1.0], impact_frame=True)  # type: ignore[arg-type]
    with pytest.raises(PacingContractError):
        build_pacing_schedule([0.0, 0.5, 1.0], impact_frame=3)


def test_src_module_has_zero_bare_asserts_and_zero_prints() -> None:
    src_path = (
        Path(__file__).parents[3] / "src/shared/python/showcase/side_by_side_cli.py"
    )
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    assert not any(isinstance(node, ast.Assert) for node in ast.walk(tree))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "print"


def test_out_of_range_fps_exits_with_contract_code(tmp_path: Path) -> None:
    err = io.StringIO()
    argv = [str(_touch_valid_input(tmp_path)), str(tmp_path / "out.mp4"), "--fps=90"]
    assert main(argv, err_stream=err) == EXIT_CONTRACT_ERROR
    assert err.getvalue().startswith("[showcase-cli][code=pacing]")


def test_hud_holds_last_finite_value_at_and_after_impact() -> None:
    series: dict[str, list[float | None]] = {
        "clubhead_speed_mps": [20.0, 35.0, 48.5, math.nan, None],
        "grip_force_n": [120.0, 240.0, math.nan, math.inf, 90.0],
    }
    states = evaluate_hud_timeline(series, impact_frame=2)
    assert [s.frame for s in states] == [0, 1, 2, 3, 4]
    assert [s.status_label for s in states] == ["live"] * 2 + ["at impact"] * 3
    assert states[1].values["clubhead_speed_mps"] == 35.0
    for state in states[2:]:
        assert dict(state.values) == {
            "clubhead_speed_mps": 48.5,
            "grip_force_n": 240.0,
        }


def test_hud_shows_missing_live_sample_as_none_and_is_read_only() -> None:
    states = evaluate_hud_timeline({"v": [1.0, math.nan, 3.0]}, impact_frame=2)
    assert states[1].values["v"] is None
    with pytest.raises(TypeError):
        states[2].values["v"] = 0.0  # type: ignore[index]


@pytest.mark.parametrize(
    ("series", "impact_frame"),
    [
        ({}, 0),
        ([1.0], 0),
        ({"v": []}, 0),
        ({"v": [1.0, 2.0], "w": [1.0]}, 0),
        ({"v": [1.0]}, -1),
        ({"v": [1.0]}, 1),
        ({"v": [1.0]}, True),
        ({"v": [True]}, 0),
        ({"v": ["1.0"]}, 0),
        ({"v": "12"}, 0),
        ({"v": [math.nan, 10.0]}, 0),
    ],
)
def test_hud_rejects_bad_input(series: object, impact_frame: object) -> None:
    with pytest.raises(HudContractError):
        evaluate_hud_timeline(series, impact_frame)  # type: ignore[arg-type]
