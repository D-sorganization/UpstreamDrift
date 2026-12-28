"""Contracts for repeated, out-of-order and concurrent matched swing animation reads."""

from __future__ import annotations

import io
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from src.tools.matched_swing_browser.gif_frames import GifReplay, gif_frame_png

pytestmark = pytest.mark.unit


def _write(path: Path, channel: int = 120) -> Path:
    """Write overlapping transparent frames with partial disposal."""
    frames = []
    for k in range(6):
        frame = Image.new("RGBA", (13, 8), (0, 0, 0, 0))
        frame.paste((channel, k * 40, 60, 255), (k, 1, k + 4, 5))
        frames.append(frame)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        disposal=[1, 2, 3, 1, 2, 1],
        duration=[10, 40, 20, 30, 30, 90],
        loop=0,
        transparency=0,
    )
    return path


def _rgba(raw: bytes) -> bytes:
    with Image.open(io.BytesIO(raw)) as img:
        assert img.size == (13, 8)
        assert img.format == "PNG"
        return img.convert("RGBA").tobytes()


def test_seek_and_disposal_match_fresh_decoder(tmp_path: Path) -> None:
    clip = _write(tmp_path / "review.gif")
    expected = [_rgba(gif_frame_png(clip, i)) for i in range(6)]
    replay = GifReplay(max_frames=1)
    for i in [0, 1, 2, 4, 5, 1, 3, 5, 0, 5, 4, 3, 2, 1, 0]:
        assert _rgba(replay.frame_png(clip, i)) == expected[i]


def test_repeated_access_reuses_decoder_and_evicts_least_recently_used(
    tmp_path: Path,
) -> None:
    clip = _write(tmp_path / "review.gif")
    replay = GifReplay(max_frames=2)
    with patch.object(Image, "open", wraps=Image.open) as opened:
        first = replay.frame_png(clip, 0)
        second = replay.frame_png(clip, 1)
        assert replay.frame_png(clip, 0) is first
        replay.frame_png(clip, 2)
        assert replay.frame_png(clip, 0) is first
        assert replay.frame_png(clip, 1) is not second
        assert opened.call_count == 1


def test_replacement_with_same_length_and_timestamp_invalidates(tmp_path: Path) -> None:
    clip = _write(tmp_path / "review.gif")
    replay = GifReplay()
    original = replay.frame_png(clip, 2)
    before = clip.stat()
    _write(clip, 200)
    os.utime(clip, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert clip.stat().st_size == before.st_size
    assert replay.frame_png(clip, 2) == gif_frame_png(clip, 2) != original
    clip.unlink()
    with pytest.raises(FileNotFoundError):
        replay.frame_png(clip, 2)


def test_frame_byte_budget_applies_to_whole_working_set(tmp_path: Path) -> None:
    clip = _write(tmp_path / "review.gif")
    budget = max(len(gif_frame_png(clip, k)) for k in (0, 1))
    replay = GifReplay(max_png_bytes=budget)
    first = replay.frame_png(clip, 0)
    assert replay.frame_png(clip, 0) is first
    replay.frame_png(clip, 1)
    assert replay.frame_png(clip, 0) is not first


@pytest.mark.parametrize("setting", ["max_source_bytes", "max_pixels", "max_png_bytes"])
def test_oversized_inputs_still_render_without_retaining_pngs(
    tmp_path: Path, setting: str
) -> None:
    clip = _write(tmp_path / "review.gif")
    replay = GifReplay(**{setting: 1})
    first = replay.frame_png(clip, 3)
    again = replay.frame_png(clip, 3)
    assert first == again == gif_frame_png(clip, 3)
    assert first is not again


def test_concurrent_reads_keep_clips_and_indices_separate(tmp_path: Path) -> None:
    clips = [_write(tmp_path / f"{k}.gif", k) for k in (40, 90)]
    replay = GifReplay()
    cases = [(p, i) for i in [1, 3, 0, 5, 2, 4] for p in clips] * 3
    with ThreadPoolExecutor(max_workers=5) as pool:
        runs = [pool.submit(replay.frame_png, p, i) for p, i in cases]
    for result, (path, index) in zip(runs, cases, strict=True):
        assert result.result() == gif_frame_png(path, index)


def test_corrupt_change_and_bad_indices_do_not_poison_decoder(tmp_path: Path) -> None:
    clip = _write(tmp_path / "review.gif")
    replay = GifReplay()
    expected = replay.frame_png(clip, 0)
    for k in [-1, 6]:
        with pytest.raises(IndexError):
            replay.frame_png(clip, k)
    clip.write_bytes(b"broken")
    with pytest.raises(ValueError) as exc:
        replay.frame_png(clip, 0)
    assert str(tmp_path) not in str(exc.value)
    Image.new("RGB", (1, 1)).save(clip, "PNG")
    with pytest.raises(ValueError, match="GIF"):
        replay.frame_png(clip, 0)
    assert replay.frame_png(_write(clip), 0) == expected


@pytest.mark.parametrize("invalid", [0, False, -3, 1.5])
def test_rejects_unsafe_cache_limits(invalid: object) -> None:
    with pytest.raises(ValueError):
        GifReplay(max_frames=invalid)


def test_oversized_file_does_not_buffer_a_redundant_source_copy(tmp_path: Path) -> None:
    clip = _write(tmp_path / "review.gif")
    replay = GifReplay(max_source_bytes=8)
    expected = gif_frame_png(clip, 1)
    with patch(
        "src.tools.matched_swing_browser.gif_frames.gif_frame_png",
        return_value=expected,
    ) as fallback:
        with patch.object(Path, "open", side_effect=AssertionError("oversized read")):
            assert replay.frame_png(clip, 1) == expected
    fallback.assert_called_once_with(clip, 1)
