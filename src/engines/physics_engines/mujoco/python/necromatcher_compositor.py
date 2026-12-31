"""Broadcast multi-angle frame compositor, QC sheets & H.264 encoder (#16432)."""

from __future__ import annotations

import subprocess
import tempfile
import threading
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.shared.python.core.process_safety import managed_popen
from src.shared.python.motion_matching.golfer_swing_schema import AUTHORED_ESTIMATE
from src.shared.python.video_codec.mp4_writer import find_ffmpeg

_ENCODE_TIMEOUT_S = 600.0
CANVAS_W, CANVAS_H, HEADER_H, FOOTER_H, VIEW_W, VIEW_H = 1920, 1080, 52, 68, 960, 960
_BG, _BAR, _DIV, _STRIP = (13, 19, 28), (16, 25, 38), (36, 49, 66), (22, 33, 48)
_WHITE, _MUTED, _ACC = (244, 247, 250), (168, 184, 200), (56, 189, 128)
_FB = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
_FR = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
_Font = ImageFont.FreeTypeFont | ImageFont.ImageFont


def _font(sz: int, bold: bool = False) -> _Font:
    p = _FB if bold else _FR
    return ImageFont.truetype(str(p), sz) if p.is_file() else ImageFont.load_default()


def _fit(arr: Any, w: int, h: int) -> Image.Image:
    rgb = np.asarray(arr, np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) RGB image, got {rgb.shape}")
    im = Image.fromarray(rgb, "RGB")
    return im if im.size == (w, h) else im.resize((w, h), Image.Resampling.LANCZOS)


def _fv(hud: Mapping[str, Any], k: str, fmt: str) -> str:
    v = hud.get(k)
    if v is None:
        return "--"
    return f"{v:{fmt}}" if isinstance(v, (int, float)) else str(v)


def _pill(d: Any, x: int, y: int, txt: str, bg: Any, f: _Font, h: int = 24) -> None:
    bb = d.textbbox((0, 0), txt, font=f)
    d.rounded_rectangle((x, y, x + int(bb[2] - bb[0]) + 22, y + h), 6, fill=bg)
    d.text((x + 11, y + (h - int(bb[3] - bb[1])) // 2 - int(bb[1])), txt, _WHITE, f)


def _hdr(d: Any, w: int, h: int, title: str, right: str = "") -> None:
    d.rectangle((0, 0, w, h), fill=_BAR)
    ft = _font(17 if len(title) > 46 else 21, True)
    fr = _font(13, True)
    rw = d.textbbox((0, 0), right, font=fr)[2] if right else 0
    max_t = w - rw - 42 if right else w - 36
    shown = title
    while len(shown) > 12 and d.textbbox((18, 0), shown, font=ft)[2] > max_t:
        shown = shown[:-2].rstrip() + "…"
    d.text((18, (h - 20) // 2), shown, _WHITE, ft)
    if right:
        d.text((w - rw - 18, (h - 14) // 2), right, _MUTED, fr)


def compose_dual_angle_frame(
    face_on_rgb: Any, dtl_rgb: Any, hud: Mapping[str, Any]
) -> np.ndarray:
    """Compose a 1920x1080 broadcast dual-angle frame with header & telemetry HUD."""
    c = Image.new("RGB", (CANVAS_W, CANVAS_H), _BG)
    c.paste(_fit(face_on_rgb, VIEW_W, VIEW_H), (0, HEADER_H))
    c.paste(_fit(dtl_rgb, VIEW_W, VIEW_H), (VIEW_W, HEADER_H))
    d, ft, fs = ImageDraw.Draw(c), _font(22, True), _font(16)
    fh, fp, fsm = _font(15, True), _font(13, True), _font(11, True)
    name = str(hud.get("display_name") or hud.get("name") or "Golfer").upper()
    _hdr(d, CANVAS_W, HEADER_H, name)
    d.rectangle((0, CANVAS_H - FOOTER_H, CANVAS_W, CANVAS_H), fill=_BAR)
    d.line((VIEW_W, HEADER_H, VIEW_W, CANVAS_H - FOOTER_H), fill=_DIV, width=2)
    era, club = str(hud.get("era", "")).strip(), str(hud.get("club", "")).strip()
    if meta := " · ".join(s for s in (era, club) if s):
        d.text((d.textbbox((18, 15), name, font=ft)[2] + 22, 17), meta, _MUTED, fs)
    tier = str(hud.get("tier") or hud.get("evidence_tier") or "TIER --").upper()
    tc = (34, 139, 94) if ("1" in tier or tier == "A") else (180, 124, 28)
    tc = tc if ("1" in tier or "2" in tier or tier == "A") else (54, 96, 144)
    if hud.get("evidence_tier") == AUTHORED_ESTIMATE:  # outranks any "tier"
        tier, tc = AUTHORED_ESTIMATE.upper(), (54, 96, 144)
    tw = int(d.textbbox((0, 0), tier, font=fp)[2]) + 22
    _pill(d, CANVAS_W - tw - 18, 13, tier, tc, fp, 26)
    _pill(d, 14, HEADER_H + 12, "FACE-ON", (20, 30, 44), fp)
    _pill(d, VIEW_W + 14, HEADER_H + 12, "DOWN-THE-LINE", (20, 30, 44), fp)
    pidx = max(1, min(10, int(hud.get("phase") or 1)))
    for p in range(1, 11):
        sx, sy = 20 + (p - 1) * 46, CANVAS_H - FOOTER_H + 10
        col = _ACC if p == pidx else (42, 86, 68) if p < pidx else (36, 48, 62)
        d.rounded_rectangle((sx, sy, sx + 42, sy + 16), 3, fill=col)
        d.text((sx + 13, sy + 1), f"P{p}", _WHITE, fsm)
    plbl = str(hud.get("phase_label") or f"P{pidx}")
    d.text((494, CANVAS_H - FOOTER_H + 9), plbl, _ACC, fh)
    stats = (
        f"t={_fv(hud, 'time_s', '.3f')} s",
        f"TEMPO {_fv(hud, 'tempo_ratio', '.2f')}",
        f"X-FACTOR {_fv(hud, 'x_factor_deg', '.1f')}°",
        f"CHS {_fv(hud, 'chs_mph', '.1f')} mph ({_fv(hud, 'chs_ms', '.1f')} m/s)",
        f"HEEL {_fv(hud, 'lead_heel_lift_mm', '.1f')} mm",
        f"STANCE {_fv(hud, 'stance_ratio', '.2f')}",
        f"GRIP {_fv(hud, 'grip_gap_mm', '.1f')} mm",
    )
    d.text((20, CANVAS_H - 30), "   |   ".join(stats), _WHITE, fh)
    return np.asarray(c, np.uint8)


def _sheet(rows: Sequence[Any], title: str, cell: int, rt: str = "") -> np.ndarray:
    cols, sh, hh = len(rows[0][1]), 28, 56
    c = Image.new("RGB", (cell * cols, hh + len(rows) * (cell + sh)), _BG)
    d, fl = ImageDraw.Draw(c), _font(14, True)
    _hdr(d, cell * cols, hh, title, rt)
    for r, (lbls, imgs) in enumerate(rows):
        y0 = hh + r * (cell + sh)
        d.rectangle((0, y0, cell * cols, y0 + sh), fill=_STRIP)
        for i, im in enumerate(imgs):
            if i < len(lbls):
                d.text((i * cell + 14, y0 + 5), lbls[i], _ACC, fl)
            c.paste(_fit(im, cell, cell), (i * cell, y0 + sh))
            if i:
                d.line((i * cell, y0 + sh, i * cell, y0 + sh + cell), _DIV, 2)
    return np.asarray(c, np.uint8)


def build_keyframe_qc_sheet(phase_pairs: Sequence[Any], title: str) -> np.ndarray:
    """Build a multi-row 2-column (Face-On | DTL) keyframe contact sheet."""
    if not phase_pairs:
        raise ValueError("phase_pairs must be non-empty")
    rows = [((f"{p.upper()}  —  {m}",), (f, d)) for p, m, f, d in phase_pairs]
    return _sheet(rows, title, 480, "FACE-ON  |  DOWN-THE-LINE")


def build_closeup_qc_sheet(p3q: Any, pside: Any, attire: Any, title: str) -> np.ndarray:
    """Build a 3-panel horizontal contact sheet (3/4, profile, attire/club)."""
    lbls = ("3/4 PORTRAIT", "PROFILE", "ATTIRE & CLUB")
    return _sheet([(lbls, (p3q, pside, attire))], title, 512)


def encode_h264_mp4(
    frames: Iterable[np.ndarray],
    out_path: Path,
    *,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    crf: int = 18,
) -> Path:
    """Encode RGB24 frames into an H.264 yuv420p faststart MP4 via ffmpeg.

    The watchdog covers the encoder's entire lifetime, including time spent
    waiting for the caller to render frames. It can stop ffmpeg, but cannot
    interrupt the caller's frame iterator. On failure the old clip is kept.
    """
    if (ff := find_ffmpeg()) is None:
        raise RuntimeError("ffmpeg executable not found on PATH or via imageio-ffmpeg")
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ff, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}"]
    cmd += ["-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium"]
    cmd += ["-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    cmd += ["-nostats", "-loglevel", "error"]
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        output = Path(directory) / "encoded.mp4"
        _stream_rgb(cmd + [str(output)], frames, (height, width, 3))
        if not output.is_file() or not output.stat().st_size:
            raise RuntimeError("ffmpeg produced no video")
        output.replace(target)
    return target


def _stream_rgb(
    cmd: list[str], frames: Iterable[np.ndarray], shape: tuple[int, int, int]
) -> None:
    """Keep stderr off the pipe and bound both stdin backpressure and exit."""
    count = 0
    expired = threading.Event()
    broken = False
    with tempfile.TemporaryFile() as errors:
        with managed_popen(
            cmd, stdin=subprocess.PIPE, stderr=errors, timeout=_ENCODE_TIMEOUT_S
        ) as proc:

            def expire() -> None:
                if proc.poll() is None:
                    expired.set()
                    proc.kill()

            # wait(timeout=...) alone cannot interrupt a blocked stdin write.
            watchdog = threading.Timer(_ENCODE_TIMEOUT_S, expire)
            watchdog.start()
            try:
                assert proc.stdin is not None
                try:
                    with proc.stdin as stream:
                        for frame in frames:
                            arr = np.ascontiguousarray(frame, np.uint8)
                            if arr.shape != shape:
                                raise ValueError(f"frame shape {arr.shape} != {shape}")
                            stream.write(arr.tobytes())
                            count += 1
                except BrokenPipeError:
                    broken = True
                rc = proc.wait(timeout=_ENCODE_TIMEOUT_S)
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("ffmpeg encode timed out") from exc
            finally:
                watchdog.cancel()
                watchdog.join()
        if expired.is_set():
            raise TimeoutError("ffmpeg encode timed out")
        if broken or not count or rc:
            errors.seek(max(0, errors.tell() - 8192))
            detail = errors.read().decode("utf-8", "replace").strip()
            raise RuntimeError(f"ffmpeg failed (frames={count}, rc={rc}): {detail}")


def check_render_qc(
    sheet_rgb: Any, *, expected_grip_mm: float, max_grip_mm: float = 5.0
) -> dict[str, Any]:
    """Validate render image integrity, dynamic range & grip closure contract."""
    arr = np.asarray(sheet_rgb, np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        return {"passed": False, "reasons": [f"invalid image shape {arr.shape}"]}
    h, w, _ = arr.shape
    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    std = float(np.std(luma))
    dyn = float(np.percentile(luma, 99) - np.percentile(luma, 1))
    grip_ok = np.isfinite(expected_grip_mm) and 0.0 <= expected_grip_mm <= max_grip_mm
    checks = (
        (h >= 64 and w >= 64, f"resolution too small: {w}x{h}"),
        (std > 2.0, f"blank image (std={std:.2f})"),
        (dyn > 10.0, f"low dynamic range ({dyn:.2f})"),
        (grip_ok, f"grip gap {expected_grip_mm:.2f} mm > {max_grip_mm:.2f}"),
    )
    bad = [m for ok, m in checks if not ok]
    out: dict[str, Any] = {"passed": not bad, "resolution": [w, h], "reasons": bad}
    out |= {"luma_std": std, "dynamic_range": dyn, "max_grip_mm": max_grip_mm}
    out["expected_grip_mm"] = float(expected_grip_mm)
    return out
