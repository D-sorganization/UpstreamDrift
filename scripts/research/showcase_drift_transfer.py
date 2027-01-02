"""Build and render the private, synthetic two-arm work example (#18155)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, fields
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from scripts.research import render_drift_transfer as chart
from scripts.research.drift_phase_inputs import SCHEMA
from scripts.research.drift_showcase_motion import (
    IMPACT_S,
    example,
    horizontal_index,
    lead_height_m,
)
from scripts.research.proximal_distal_energy import two_arm_closed_loop as arm
from scripts.research.signed_phase_work import export_phase

PANEL_WIDTH = 448
_CUTOFF_S = 0.020
_COORDINATES = (
    "right_shoulder_rad",
    "right_elbow_rad",
    "left_shoulder_rad",
    "left_elbow_rad",
    "club_center_x_m",
    "club_center_y_m",
    "club_angle_rad",
)


class MotionPanel:
    """Use the exact same sample as the signed work panel, with one shared boundary."""

    width = PANEL_WIDTH

    def __init__(
        self, time: np.ndarray, q: np.ndarray, params: arm.TwoArmParams, k: int
    ) -> None:
        if (
            time.ndim != 1
            or not 0 < k < len(time) - 1
            or q.shape != (len(time), 7)
            or not np.isfinite(q).all()
            or not np.isfinite(time).all()
            or not (np.diff(time) > 0).all()
        ):
            raise ValueError("Expected finite two-arm states at increasing times")
        self.k = k
        self.time = time.copy()
        poses = [arm.kinematics(row, params) for row in q]
        points = np.array([list(state.values()) for state in poses])
        lo, hi = points.min(axis=(0, 1)), points.max(axis=(0, 1))
        centre = (lo + hi) * 0.5
        scale = min(
            (self.width - 76) / max(hi[0] - lo[0], 1e-6), 382 / max(hi[1] - lo[1], 1e-6)
        )
        self.xy = [
            {
                key: tuple((p - centre) * [scale, -scale] + [self.width / 2, 340])
                for key, p in state.items()
            }
            for state in poses
        ]

    def __call__(self, section: int, index: int, time_s: float) -> Image.Image:
        length = self.k + 1 if section == 0 else len(self.time) - self.k
        if section not in (0, 1) or not 0 <= index < length:
            raise ValueError("Outside phase sample range")
        i = index if section == 0 else index + self.k
        if time_s != self.time[i]:
            raise ValueError("Chart and motion use different sample times")
        image = Image.new("RGB", (self.width, chart.HEIGHT), chart.DIM)
        pen = ImageDraw.Draw(image)

        def label(
            x: int,
            y: int,
            value: str,
            size: int = 18,
            color: str = chart.COLORS[2],
            bold: bool = False,
            align: str = "lm",
        ) -> None:
            pen.text(
                (x, y), value, font=chart._font(size, bold), fill=color, anchor=align
            )

        label(24, 38, "Achieved state", 28, bold=True)
        label(24, 83, "Planar two-arm model", 20, chart.MUTED)
        label(420, 83, f"{1000 * time_s:.2f} ms", 18, chart.COLORS[0], True, "rm")
        p = self.xy[i]
        shoulder_y = p["left_shoulder"][1]
        pen.line((18, shoulder_y, 430, shoulder_y), fill=chart.RULE, width=2)
        for side, color in (("right", "#89a9d1"), ("left", "#dbf0ff")):
            joints = [p[f"{side}_{joint}"] for joint in ("shoulder", "elbow", "hand")]
            pen.line(joints, fill=color, width=8, joint="curve")
            for x, y in joints:
                pen.ellipse(
                    (x - 8, y - 8, x + 8, y + 8), outline=color, fill=chart.DIM, width=4
                )
        pen.line((p["left_grip"], p["right_grip"]), fill="#ebc779", width=9)
        x, y = p["club_center"]
        pen.ellipse(
            (x - 6, y - 6, x + 6, y + 6), fill=chart.DIM, outline="#ebc779", width=2
        )
        label(24, 582, "Lead arm", 17, "#dbf0ff", True)
        label(148, 582, "Trail arm", 17, "#89a9d1", True)
        label(270, 582, "Grip span", 17, "#ebc779", True)
        label(24, 630, "Synthetic marks", 20, bold=True)
        for j, (text, n) in enumerate(
            (
                ("Top", 0),
                ("Lead arm horizontal", self.k),
                ("Kinetics stop", len(self.time) - 1),
            )
        ):
            color = chart.COLORS[0] if n <= i else chart.MUTED
            label(24, 679 + j * 41, text, 18, color)
            label(
                420,
                679 + j * 41,
                f"{self.time[n] * 1000:.3f} ms",
                18,
                color,
                align="rm",
            )
        label(24, 802, "Impact reference", 18, chart.MUTED)
        label(
            420,
            802,
            f"{(self.time[-1] + _CUTOFF_S) * 1000:.3f} ms",
            18,
            chart.MUTED,
            align="rm",
        )
        pen.line((24, 838, 420, 838), fill=chart.RULE)
        label(24, 877, "Left hand crosses shoulder height.", 17)
        label(24, 915, "Gold shows the two grip locations.", 17)
        label(24, 952, "No contact or ball flight simulated.", 17, chart.MUTED)
        return image


def _digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _run(root: Path) -> None:
    trace, params = example()
    k = horizontal_index(trace, params)
    panel = MotionPanel(trace.time, trace.q, params, k)
    impact = IMPACT_S
    if not np.isclose(impact - trace.time[-1], _CUTOFF_S, atol=1e-12, rtol=0):
        raise ValueError("Kinetics must stop 20 ms before the impact reference")
    # Include the common achieved sample in both integrals. Neither phase
    # loses a trapezoid and each begins at zero cumulative joules.
    phases = [
        export_phase(
            trace.time[s], trace.q[s], trace.qdot[s], trace.controls[s], params
        )
        for s in (slice(0, k + 1), slice(k, None))
    ]
    source = root / "phases.json"
    contents = {
        "schema": SCHEMA,
        "source": "synthetic",
        "impact_s": impact,
        "phases": phases,
    }
    source.write_text(json.dumps(contents, allow_nan=False), encoding="utf-8")
    columns = [field.name for field in fields(arm.TwoArmControl)]
    np.savez_compressed(
        root / "achieved.npz",
        q=trace.q,
        qdot=trace.qdot,
        time_s=trace.time,
        torques_nm=[[getattr(c, key) for key in columns] for c in trace.controls],
    )
    pin = _digest(source)
    chart.render_private(source, pin, root / "render", panel=panel)
    receipt: dict[str, Any] = {
        "schema": "two-arm-showcase-v1",
        "private": True,
        "source": "synthetic",
        "impact_kind": "synthetic reference",
        "lead_side": "left",
        "horizontal_index": k,
        "marks_s": {
            "top": float(trace.time[0]),
            "horizontal": float(trace.time[k]),
            "kinetics_stop": float(trace.time[-1]),
            "impact": impact,
        },
        "step_s": float(trace.time[1] - trace.time[0]),
        "horizontal_residual_m": lead_height_m(trace.q[k], params),
        "model": trace.model_tier,
        "parameters": asdict(params),
        "coordinates": _COORDINATES,
        "control_columns": columns,
        "files": {
            name: _digest(root / name)
            for name in ("phases.json", "achieved.npz", "render/manifest.json")
        },
    }
    (root / "run.json").write_text(
        json.dumps(receipt, allow_nan=False, indent=2), encoding="utf-8"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Produce one self-contained synthetic run outside all Git checkouts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args(argv)
    dest = chart.external(opts.out)
    if dest.exists() or opts.out.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / "run"
        root.mkdir(mode=0o700)
        _run(root)
        root.rename(dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
