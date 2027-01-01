"""Synchronized flex curves from persisted v2 records and signed shaft tracks."""

from __future__ import annotations

import colorsys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageColor
from scipy.interpolate import interp1d

from src.shared.python.club_data.head_pose import SampledHeadPose
from src.shared.python.club_fitting.record_comparison import FlexComparison
from src.shared.python.club_fitting.replay_sweep import ShaftFitRecord

from .adapters import InputSchemaError, QcGateError

_NAVY = "#14283E"
_GRAY = "#51657C"
_COLORS = ("#2255C6", "#00947B", "#D65A16", "#8548AE")


def _color(i: int) -> str:
    if i < len(_COLORS):
        return _COLORS[i]
    rgb = colorsys.hsv_to_rgb((0.19 + i * 0.618) % 1, 0.78, 0.65)
    return "#" + "".join(f"{round(v * 255):02x}" for v in rgb)


def _numeric(raw: Any, ndim: int) -> np.ndarray:
    a = np.asarray(raw)
    if (
        a.ndim != ndim
        or not a.size
        or a.dtype.kind not in "iuf"
        or not np.isfinite(a).all()
    ):
        raise InputSchemaError("Expected finite numeric coordinates")
    return a.astype(float)


@dataclass(frozen=True)
class Overlay:
    comparison: FlexComparison
    labels: tuple[str, ...]
    clock_ms: np.ndarray
    points: np.ndarray

    @property
    def limits(self) -> tuple[float, float]:
        """Station extent in metres and signed lead limit in mm (5 mm steps)."""
        return float(np.max(self.points[..., 0])), max(
            5.0, float(np.ceil(np.max(abs(self.points[..., 1])) * 200) * 5)
        )

    def pixels(self, index: int) -> np.ndarray:
        """One transform for all curves, butt at (104, 384)."""
        length, lead = self.limits
        return np.rint(
            self.points[index, :, :, :2] * [828 / length, -216000 / lead] + [104, 384]
        ).astype(int)


def points_from_poses(
    poses: Sequence[SampledHeadPose], world_stations: np.ndarray, axes: np.ndarray
) -> np.ndarray:
    """Verify tip registration, then project butt-relative stations on shared axes."""
    xyz = _numeric(world_stations, 3)
    basis = _numeric(axes, 3)
    if (
        len(poses) != len(xyz)
        or xyz.shape[1] < 2
        or xyz.shape[2] != 3
        or basis.shape != (len(xyz), 3, 3)
        or not np.allclose(
            basis.transpose(0, 2, 1) @ basis, np.eye(3), atol=1e-10, rtol=0
        )
    ):
        raise QcGateError("Expected one shared orthonormal frame per sample")
    tips = np.stack([pose.cg_m - pose.tip_to_cg_m for pose in poses])
    if not np.allclose(xyz[:, -1], tips, atol=1e-9, rtol=0):
        raise QcGateError("Shaft missed the sampled head mount")
    return (xyz - xyz[:, :1]) @ basis


def _aligned(track: dict, clock: np.ndarray, row: Any) -> np.ndarray:
    times = _numeric(track["time_s"], 1)
    rel = (times - _numeric(track["impact_s"], 0)) * 1000
    xyz = _numeric(track["points_m"], 3)
    lead = _numeric(track["lead_mm"], 1)
    if (
        len(times) < 2
        or np.any(np.diff(times) <= 0)
        or xyz.shape[0] != len(times)
        or xyz.shape[1] < 2
        or xyz.shape[2] != 3
        or lead.shape != times.shape
        or rel[0] > clock[0] + 1e-9
        or rel[-1] < clock[-1] - 1e-9
        or np.any(xyz[:, 0] != 0)
        or np.any(np.diff(xyz[:, :, 0], axis=1) <= 0)
        or not np.allclose(1000 * xyz[:, -1, 1], lead, atol=1e-8, rtol=0)
    ):
        raise QcGateError("Bad clock, butt origin, shaft axis or signed tip")
    measured = row.get("lead_at_impact_mm")
    if measured is None:
        raise QcGateError("Missing lead_at_impact_mm in physics record")
    if not np.isclose(
        _numeric(measured, 0), np.interp(0, rel, lead), rtol=0, atol=1e-8
    ):
        raise QcGateError("Impact lead disagrees with shaft samples")
    return interp1d(rel, xyz, axis=0)(np.clip(clock, rel[0], rel[-1]))


def read_overlay(data: dict) -> Overlay:
    """Align each stored curve to its own impact with no extrapolation."""
    try:
        raw = data["records"]
        if not isinstance(raw, list) or not all(
            isinstance(r, dict) and r.get("schema_version") == 2 for r in raw
        ):
            raise InputSchemaError("Expected v2 records")
        comparison = FlexComparison.from_records(
            [ShaftFitRecord.from_dict(r) for r in raw]
        )
        labels = tuple(str(r.get("label") or r["flex"]) for r in comparison.rows)
        clock = _numeric(data["clock_ms"], 1)
        tracks = data["tracks"]
        if (
            set(labels) != set(tracks)
            or np.any(np.diff(clock) <= 0)
            or 0 not in clock
            or sum(clock < 0) < 2
            or sum(clock > 0) < 2
        ):
            raise QcGateError(
                "Expected matching tracks and two frames either side of zero"
            )
        points = np.stack(
            [
                _aligned(tracks[key], clock, row)
                for key, row in zip(labels, comparison.rows, strict=True)
            ],
            axis=1,
        )
        return Overlay(comparison, labels, clock, points)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise InputSchemaError("Malformed flex overlay") from exc


def _frame(view: Overlay, index: int) -> Image.Image:
    """Draw signed lead in millimetres, preserving one scale over the whole clip."""
    image = Image.new("RGB", (1320, max(736, 238 + 70 * len(view.labels))), "#F5F7FA")
    draw = ImageDraw.Draw(image)

    def text(
        x: int,
        y: int,
        value: str,
        size: int = 17,
        color: str = _GRAY,
        anchor: str = "lm",
        bold: bool = False,
    ) -> None:
        font = ImageFont.truetype(
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size
        )
        draw.text((x, y), value, font=font, fill=color, anchor=anchor)

    ms = view.clock_ms[index]
    text(48, 51, "Shaft Flex at Impact", 33, _NAVY, bold=True)
    comparison = view.comparison
    text(49, 93, comparison.caption.replace("_", " ").title(), 18)
    draw.rounded_rectangle(
        (1010, 31, 1272, 99), 12, fill="#005C52" if ms == 0 else _NAVY
    )
    text(1141, 64, f"{ms or 0:+.1f} ms", 29, "white", "mm", True)
    draw.rounded_rectangle((32, 132, 970, 692), 16, fill="white")
    text(104, 149, "Lead Bend (mm)", 16, _NAVY, bold=True)
    length, lead = view.limits
    for j in range(-2, 3):
        y = 384 - 108 * j
        draw.line((104, y, 932, y), "#91A5B8" if not j else "#DEE6ED", 2)
        text(91, y, f"{lead * j / 2:g}", 16, anchor="rm")
    for j in range(5):
        x = 104 + 207 * j
        draw.line((x, 168, x, 600), "#DEE6ED", 1)
        text(x, 625, f"{length * j / 4:.2f}", 16, anchor="mm")
    text(518, 663, "Distance From Butt (m)", 17, _NAVY, "mm", True)
    text(1006, 160, "Flex", 17, _NAVY, bold=True)
    text(1272, 160, "Tip Lead", 17, _NAVY, "rm", True)
    for i, (label, xy) in enumerate(zip(view.labels, view.pixels(index), strict=True)):
        color = _color(i)
        draw.line([tuple(p) for p in xy.tolist()], fill=color, width=5, joint="curve")
        x, y = xy[-1]
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), color)
        top = 207 + i * 70
        draw.ellipse((1006, top - 6, 1018, top + 6), color)
        text(1031, top, label, 17, _NAVY, bold=True)
        text(
            1272,
            top + 24,
            f"{1000 * view.points[index, i, -1, 1]:+.2f} mm",
            17,
            color,
            "rm",
        )
    draw.ellipse((98, 378, 110, 390), _NAVY)
    return image


def verify_frames(view: Overlay, paths: Sequence[Path]) -> None:
    """Check five decoded rasters including the impact clock, butt and all stations."""
    k = int(np.flatnonzero(view.clock_ms == 0)[0])
    if len(paths) != len(view.clock_ms):
        raise QcGateError("Missing overlay frames", error_kind="qc_visual")
    for i in (0, k - 1, k, k + 1, len(paths) - 1):
        try:
            with Image.open(paths[i]) as frame:
                expected = _frame(view, i)
                colors = {ImageColor.getrgb(_color(j)) for j in range(len(view.labels))}
                colors.add(ImageColor.getrgb(_NAVY))
                if (
                    frame.size != expected.size
                    or frame.convert("RGB").tobytes() != expected.tobytes()
                    or any(
                        frame.getpixel(tuple(p)) not in colors
                        for p in view.pixels(i).reshape(-1, 2).tolist()
                    )
                ):
                    raise QcGateError(
                        "Corrupt or misaligned overlay frame", error_kind="qc_visual"
                    )
        except OSError as exc:
            raise QcGateError(
                "Unreadable overlay frame", error_kind="qc_visual"
            ) from exc


def render_overlay(data: dict, output: Path) -> list[str]:
    """Publish a new frame sequence only after checking the decoded images."""
    view = read_overlay(data)
    if output.exists():
        raise InputSchemaError("Choose a new output folder")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "frames"
        root.mkdir()
        paths = []
        for i in range(len(view.clock_ms)):
            path = root / f"flex-{i:05d}.png"
            _frame(view, i).save(path)
            paths.append(path)
        verify_frames(view, paths)
        root.rename(output)
    return [p.name for p in paths]
