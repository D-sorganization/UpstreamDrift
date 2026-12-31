"""Golden-frame comparison scores the full frame and the worst tile (#18279)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from scripts.showcase_render import compare

pytestmark = pytest.mark.unit


def _frame(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (128, 192, 3), dtype=np.uint8)


def test_identical_frames_score_one() -> None:
    score = compare.ssim(_frame(), _frame())
    assert score.full == pytest.approx(1.0)
    assert score.worst_tile == pytest.approx(1.0)


def test_local_damage_shows_in_the_worst_tile() -> None:
    damaged = _frame().copy()
    damaged[:64, :64] = 0
    score = compare.ssim(_frame(), damaged)
    assert score.worst_tile < 0.1 < score.full


def test_folder_compare_fails_on_a_missing_frame(tmp_path: Path) -> None:
    golden, other = tmp_path / "golden", tmp_path / "other"
    golden.mkdir()
    other.mkdir()
    Image.fromarray(_frame()).save(golden / "a.png")
    with pytest.raises(FileNotFoundError):
        compare.compare_folders(golden, other)
    Image.fromarray(_frame()).save(other / "a.png")
    assert compare.compare_folders(golden, other)["a.png"].full == pytest.approx(1.0)


def test_compare_rejects_different_sizes() -> None:
    with pytest.raises(ValueError, match="size"):
        compare.ssim(_frame(), _frame()[:64])


def test_cli_exit_code_follows_the_thresholds(tmp_path: Path) -> None:
    Image.fromarray(_frame()).save(tmp_path / "a.png")
    folders = [str(tmp_path), str(tmp_path)]
    assert compare.main([*folders, "--min-full", "0.99", "--min-tile", "0.9"]) == 0
    golden = tmp_path / "golden"
    golden.mkdir()
    Image.fromarray(_frame(1)).save(golden / "a.png")
    differing = [str(golden), str(tmp_path)]
    assert compare.main([*differing, "--min-full", "0.99", "--min-tile", "0.9"]) == 1
    missing = [str(tmp_path / "none"), str(tmp_path)]
    assert compare.main([*missing, "--min-full", "0", "--min-tile", "0"]) == 2


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "1.1", "-1.1", "True"])
@pytest.mark.parametrize("flag", ["--min-full", "--min-tile"])
def test_cli_rejects_a_bad_threshold(tmp_path: Path, flag: str, value: str) -> None:
    Image.fromarray(_frame()).save(tmp_path / "a.png")
    limits = {"--min-full": "0.9", "--min-tile": "0.9", flag: value}
    argv = [str(tmp_path), str(tmp_path), *(f"{k}={v}" for k, v in limits.items())]
    try:
        code = compare.main(argv)
    except SystemExit as stop:  # argparse refuses values that are not numbers
        code = stop.code
    assert code == 2


def _with_value(value: float) -> np.ndarray:
    frame = _frame().astype(np.float64)
    frame[0, 0, 0] = value
    return frame


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        (_with_value(np.nan), ValueError),
        (_with_value(np.inf), ValueError),
        (_with_value(256.0), ValueError),
        (_with_value(-1.0), ValueError),
        (_frame() > 127, TypeError),
        (_frame().astype(str), TypeError),
        (_frame().astype(complex), TypeError),
        (_frame()[..., 0], ValueError),
        (np.dstack([_frame(), _frame()[..., 0]]), ValueError),
    ],
    ids=["nan", "inf", "high", "neg", "bool", "text", "complex", "gray", "rgba"],
)
def test_ssim_rejects_a_bad_frame(bad: np.ndarray, error: type[Exception]) -> None:
    for golden, other in ((bad, _frame()), (_frame(), bad)):
        with pytest.raises(error):
            compare.ssim(golden, other)
