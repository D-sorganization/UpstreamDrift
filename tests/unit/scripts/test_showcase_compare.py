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
    assert compare.main([*folders, "--min-full", "1.1", "--min-tile", "0.9"]) == 1
    missing = [str(tmp_path / "none"), str(tmp_path)]
    assert compare.main([*missing, "--min-full", "0", "--min-tile", "0"]) == 2
