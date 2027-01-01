"""Audit swing stages without filtering. Run python -m scripts.diagnose_swing FIT.npz OUT.

With --bundles RAW SMOOTH EXPORT, FIT supplies render, render_u and optional
evidence. Optional marker_index maps each coordinate to a marker (-1 unknown).
Without --bundles, FIT stores time (capture seconds), points (frame, marker, xyz metres), markers,
names, raw/smooth/export (frame, coordinate in radians or metres), render
(render frame, coordinate) and render_u (fractional capture indices, holds OK).
Set nominal_stride only for fixed-cadence render timelines (capture frames per pose).
TranslationInput* are metres. Optional linear flags override that convention.
Optional capture vectors: filled, branch_changed, condition (Jacobian condition
number), grip_m (closure residual), contact (state). limits is (coordinate, 2).
Render means the pose passed to drawing, before skin deformation or rasterization.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

Fit = dict[str, np.ndarray]
Event = dict[str, Any]
STAGES = ("raw", "smooth", "export", "render")


def _validate(f: Fit) -> None:
    n, m, p, r = (len(f[key]) for key in ("time", "names", "markers", "render_u"))
    if min(n, r) < 2 or not min(m, p):
        raise ValueError("Need channels and at least two samples per clock")
    shapes = {
        "time": (n,),
        "names": (m,),
        "markers": (p,),
        "points": (n, p, 3),
        "render_u": (r,),
    }
    for stage in STAGES:
        shapes[stage] = (r if stage == "render" else n, m)
    for key in ("filled", "branch_changed", "condition", "grip_m", "contact"):
        if key in f:
            shapes[key] = (n,)
    if "nominal_stride" in f:
        shapes["nominal_stride"] = ()
        if f["nominal_stride"].ndim or f["nominal_stride"] <= 0:
            raise ValueError("Expected positive nominal stride")
    if "limits" in f:
        shapes["limits"] = (m, 2)
    if "marker_index" in f:
        mapping = f["marker_index"]
        if mapping.dtype.kind != "i" or np.any((mapping < -1) | (mapping >= p)):
            raise ValueError("Invalid marker mapping")
        shapes["marker_index"] = (m,)
    if "linear" in f:
        shapes["linear"] = (m,)
    for key, shape in shapes.items():
        a = f[key]
        if a.shape != shape:
            raise ValueError(f"{key} must have shape {shape}")
        if key in ("names", "markers"):
            if len(set(a)) != len(a) or a.dtype.kind != "U":
                raise ValueError(f"Expected unique strings in {key}")
        elif key not in ("points", "limits") and not np.isfinite(a).all():
            raise ValueError(f"Nonfinite {key}")
    if np.any((f["render_u"] < 0) | (f["render_u"] > n - 1)):
        raise ValueError("Render outside capture")


def _arm(name: str) -> bool:
    return name.startswith(("LFInput", "RFInput", "LWInput", "RWInput")) or any(
        s in name.lower() for s in ("wrist", "forearm", "prona", "supina")
    )


def _point_cause(f: Fit, i: int, j: int) -> str:
    points = f["points"]
    name = str(f["markers"][j])
    labels = list(f["markers"])
    for left, right in (("Left", "Right"), ("Right", "Left"), ("L", "R"), ("R", "L")):
        other = name.replace(left, right, 1)
        if other == name or other not in labels:
            continue
        k = labels.index(other)
        pair = points[i - 1 : i + 1, [j, k]]
        if np.max(np.linalg.norm(pair[0] - pair[1, ::-1], axis=1)) < 0.01:
            return "left/right swap"
    for t in (i - 1, i):
        if (
            0 < t < len(points) - 1
            and np.linalg.norm(points[t - 1, j] - points[t + 1, j]) < 0.01
        ):
            return "keypoint noise"
    return "unknown"


def _cause(f: Fit, stage: str, i: int, j: int, angular: bool) -> str:
    a, b = f[stage][i - 1 : i + 1, j]
    if angular and abs(abs(b - a) - 2 * np.pi) < 0.2:
        return "angle wrap"
    if stage == "render":
        u = f["render_u"][i - 1 : i + 1]
        if u[1] <= u[0]:
            return "time base"
        expected = np.interp(u, np.arange(len(f["time"])), f["export"][:, j])
        if np.any(u % 1) and abs((b - a) - np.diff(expected)[0]) > (
            0.05 if angular else 0.01
        ):
            return "render interpolation"
        return "unknown"
    if "filled" in f and f["filled"][i - 1 : i + 1].any() and stage == "smooth":
        return "gap fill"
    if stage != "raw":
        return "unknown"
    if "branch_changed" in f and f["branch_changed"][i]:
        return "branch flip"
    if "limits" in f and np.min(abs(f["limits"][j, :, None] - [a, b])) < 1e-5:
        return "joint limit"
    if "contact" in f and f["contact"][i] != f["contact"][i - 1]:
        return "contact switch"
    if "condition" in f and f["condition"][i] >= 1e6:
        return "IK conditioning"
    if "grip_m" in f and abs(np.diff(f["grip_m"][i - 1 : i + 1])[0]) > 0.005:
        return "grip closure"
    return "unknown"


def diagnose(f: Fit) -> list[Event]:
    """Flag large steps, linking only matching channels and overlapping intervals."""
    _validate(f)
    events: list[Event] = []
    origins: dict[tuple[int, int], Event] = {}
    sequence = ("points", *STAGES)
    marker_map = f.get("marker_index", np.full(len(f["names"]), -1))
    dt = np.diff(f["time"])
    clock = (dt <= 0) | (abs(dt - np.median(dt)) > 0.5 * np.median(dt))
    linear = f.get("linear", np.char.startswith(f["names"], "TranslationInput"))
    for stage in ("points", *STAGES):
        points = stage == "points"
        names = f["markers" if points else "names"]
        u = f["render_u"] if stage == "render" else np.arange(len(f["time"]))
        delta = np.diff(f[stage], axis=0)
        size = np.linalg.norm(delta, axis=2) if points else abs(delta)
        floor = 0.02 if points else np.where(linear, 0.01, np.deg2rad(3))
        valid = np.ma.masked_invalid(size)
        med = np.ma.median(valid, axis=0)
        mad = np.ma.median(abs(valid - med), axis=0)
        threshold = np.maximum(floor, (med + 9 * mad).filled(np.inf))
        for row, j in zip(*np.nonzero(size > threshold), strict=True):
            i = int(row + 1)
            start, end = map(float, u[row : i + 1])
            lo, hi = int(np.floor(start)) + 1, int(np.ceil(end))
            angular = not points and not linear[j]
            prior = None
            if not points:
                prior = min(
                    (origins[t, j] for t in range(lo, hi + 1) if (t, j) in origins),
                    key=lambda e: sequence.index(e["first"]),
                    default=None,
                )
            if prior:
                first, cause = prior["first"], prior["cause"]
            elif clock[lo - 1 : hi].any() or end <= start:
                first, cause = stage, "time base"
            else:
                first = stage
                cause = (
                    _point_cause(f, i, j) if points else _cause(f, stage, i, j, angular)
                )
            reversal = i < len(delta) and np.dot(delta[row, j], delta[i, j]) < 0
            event = {
                "reversal": bool(reversal),
                "stage": stage,
                "index": i,
                "source_start": start,
                "source_end": end,
                "channel": str(names[j]),
                "first": first,
                "cause": cause,
                "step": float(size[row, j]),
                "threshold": float(threshold[j]),
                "unit": "rad" if angular else "m",
            }
            events.append(event)
            if points and cause in ("keypoint noise", "left/right swap"):
                for col in np.flatnonzero(marker_map == j):
                    origins[i, int(col)] = event
            if stage in ("raw", "smooth", "export"):
                origins.setdefault((i, j), event)
    return events


def _capture(paths: list[Path]) -> Fit:
    """Read native marker-fit output and two same-clock reference bundles."""
    raw, smooth, export = paths
    with np.load(raw, allow_pickle=False) as r:
        f = {
            "points": r["T" if "T" in r else "M"],
            "markers": r["lab"],
            "names": r["order"],
            "raw": r["Q"],
        }
        for key, field in (("gap", "grip_m"), ("bad", "filled")):
            if key in r:
                f[field] = r[key]
    for stage, path in (("smooth", smooth), ("export", export)):
        with np.load(path, allow_pickle=False) as b:
            meta = json.loads(str(b["manifest"]))
            if meta["coordinate_order"] != f["names"].tolist():
                raise ValueError("Coordinate order mismatch")
            dt = float(meta["dt_s"])
            if not np.isfinite(dt) or dt <= 0:
                raise ValueError("Bundle dt_s must be positive and finite")
            t = np.arange(len(f["raw"])) * dt
            if "time" in f and not np.array_equal(t, f["time"]):
                raise ValueError("Bundle clock mismatch")
            f["time"] = t
            f[stage] = b["reference_q"]
    return f


def main(argv: list[str] | None = None) -> None:
    """Export stages.npz, jumps.json and report.md for one fit into ``out``.

    ``argv`` accepts the fit archive and output directory, plus optional bundles.
    Invalid shapes, clocks or values raise ``ValueError`` before output is written.
    Successful completion preserves the loaded stage arrays in ``stages.npz``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--bundles", nargs=3, type=Path)
    args = parser.parse_args(argv)
    with np.load(args.fit, allow_pickle=False) as data:
        f = dict(data)
    if args.bundles:
        f.update(_capture(args.bundles))
    events = diagnose(f)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "stages.npz", **f)
    (out / "jumps.json").write_text(
        json.dumps(events, indent=2, allow_nan=False), encoding="utf-8"
    )
    lines = [
        "# Swing Jump Audit",
        "",
        f"Source `{args.fit.name}` — {len(events)} flagged steps.",
        "",
        "Threshold per channel and stage exceeds both median + 9 MAD and the floor "
        "(20 mm markers, 10 mm translations, 3 degrees rotations). Indices are zero-based.",
        "Causes are hypotheses. Large steps can be normal release. Missing marker edges "
        "are excluded. Pose samples precede skinning. Marker and joint events are independent "
        "unless mapped to a noise or swap event. In jumps.json, reversal means the following step changes direction (negative dot product).",
        "",
        f"Missing marker samples: {np.isnan(f['points']).any(axis=2).sum()}.",
        "",
        f"First stages: {dict(Counter(e['first'] for e in events))}",
        "",
        f"Causes: {dict(Counter(e['cause'] for e in events))}",
    ]
    if "nominal_stride" in f:
        u = f["render_u"]
        stride = float(f["nominal_stride"])
        lines.extend(
            [
                "",
                "## Render Time Base",
                "",
                f"Expected stride of {stride:g} capture frames.",
            ]
        )
        for i in np.flatnonzero(~np.isclose(np.diff(u), stride)):
            lines.append(
                f"- Frame {i + 1} spans {u[i]:.3f} → {u[i + 1]:.3f} "
                f"({(u[i + 1] - u[i]) / stride:.1%} of nominal)."
            )
    for arm, title in ((True, "Wrist and Forearm"), (False, "Other Channels")):
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "|Stage|Channel|Count|Peak Step|Source End|First Stage|Cause|",
                "|---|---|---:|---:|---:|---|---|",
            ]
        )
        for stage in ("points", *STAGES):
            for name in f["markers" if stage == "points" else "names"]:
                if _arm(name) != arm:
                    continue
                group = [
                    e for e in events if e["stage"] == stage and e["channel"] == name
                ]
                if group:
                    e = max(group, key=lambda e: e["step"])
                    lines.append(
                        f"|{stage}|{name}|{len(group)}|{e['step']:.5g} {e['unit']}|"
                        f"{e['source_end']:.3f}|{e['first']}|{e['cause']}|"
                    )
                elif arm:
                    lines.append(f"|{stage}|{name}|0|—|—|—|—|")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
