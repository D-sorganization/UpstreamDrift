"""Private showcase adapter. Source golfer/env.sh, then "$PY" /path/to/wrist_evidence.py.

Use fresh fit caches from the showcase build. No output belongs in source control.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from src.shared.python.anatomical_angles.full_body_v1 import (
    calibrate_neutral,
    check_spec_family,
    full_body_v1_wrist_forearm,
    side_chain,
)

ROM = np.array([[-70, 80], [-20, 30], [-80, 80]])
TOP = [[(-37, 8), (-9, 15)], [(-68, 12), (16, 21)]]
AXES = ["Flexion / Extension", "Ulnar / Radial", "Pronation / Supination"]
ROLES = ["Lead (L)", "Trail (R)"]
EVENTS = [
    "Address",
    "Mid Backswing",
    "Top",
    "Mid Downswing",
    "Impact",
    "Follow-Through",
]


def angles(side: str, neutral: dict, frames: dict) -> np.ndarray:
    """Read calibrated body rotations, with forearm twist independent of wrist roll."""
    calibration = calibrate_neutral(
        side, neutral, pelvis_rotation=neutral["LowerTorso"]
    )
    result = full_body_v1_wrist_forearm(
        calibration, frames, receipt_path="showcase/segment-xmat"
    )
    return np.column_stack(
        (
            result.wrist.flexion_deg,
            result.wrist.ulnar_deviation_deg,
            result.forearm.pronation_deg,
        )
    )


def flags(values: np.ndarray) -> np.ndarray:
    """Inclusive AAOS reference endpoints. Never silently pass an undefined angle."""
    if values.shape[-1:] != (3,) or not np.isfinite(values).all():
        raise ValueError("Expected finite flexion, ulnar deviation and pronation")
    return (values < ROM[:, 0]) | (values > ROM[:, 1])


def sample(g: Any, times: np.ndarray) -> np.ndarray:
    """Return calibrated angles indexed by time, side and joint motion."""
    import mujoco

    names = {"LowerTorso"}
    for side in "LR":
        chain = side_chain(side)
        names.update((chain.humerus, chain.forearm_body, chain.hand))
    ids = {}
    for name in sorted(names):
        (ids[name],) = [
            i for i in range(g.m.nbody) if g.m.body(i).name.split("/")[-1] == name
        ]
    rest = mujoco.MjData(g.m)
    mujoco.mj_kinematics(g.m, rest)
    neutral = {n: rest.xmat[i].reshape(3, 3) for n, i in ids.items()}
    series = {n: np.empty((len(times), 3, 3)) for n in ids}
    for k, u in enumerate(times):
        g.pose(float(u))
        for n, i in ids.items():
            series[n][k] = g.d.xmat[i].reshape(3, 3)
    return np.stack([angles(s, neutral, series) for s in "LR"], axis=1)


def unit(v: np.ndarray) -> np.ndarray:
    """Normalize a viewing direction or reject a degenerate vector."""
    length = np.linalg.norm(v)
    if not length > 1e-8:
        raise ValueError("Degenerate view")
    return v / length


def closeup(g: Any, u: float, values: np.ndarray, title: str, path: Path) -> None:
    """Orthographic CPU painter, two opposing views of the posed skin and grip."""
    import cv2

    vertices, positions, rotations = g.at(float(u))
    for side in "LR":
        hinge = g.move(side, g.side[side]["W"][None])[0]
        if np.linalg.norm(hinge - g.d.xanchor[g.m.joint(side + "WInputX").id]) > 1e-6:
            raise ValueError("Rendered hinge does not match model wrist")
    mesh = g.static()
    parts = []
    centers = []
    for skin, color in zip(
        [mesh["skins"][0], *mesh["skins"][-2:]],
        [[186, 188, 196], [236, 177, 78], [94, 189, 248]],
        strict=True,
    ):
        start = skin["va"]
        v = vertices[start : start + skin["vn"]]
        centers.append(v.mean(0))
        parts.append((v[np.asarray(skin["faces"])], color))
    for j, geom in enumerate(mesh["geoms"]):
        if geom["name"].endswith("_grip"):
            v = np.asarray(geom["verts"]) @ rotations[j].reshape(3, 3).T + positions[j]
            parts.append((v[np.asarray(geom["faces"])], [90, 99, 110]))
    triangles = np.concatenate([t for t, _ in parts])
    colors = np.concatenate([np.tile(c, (len(t), 1)) for t, c in parts])
    up = unit(centers[1] - centers[2])
    elbow = g.cw(g.d.xpos[g.B["L"][0]])
    across = unit(np.cross(up, elbow - centers[1]))
    views = []
    for i, sign in enumerate((1, -1)):
        right = sign * unit(np.cross(up, across))
        xyz = (triangles - centers[i + 1]) @ np.column_stack((right, up, sign * across))
        normals = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        shade = 0.43 + 0.57 * np.abs(normals @ [-0.36, 0.48, 0.8])
        rgb = (colors * shade[:, None]).astype(int).tolist()
        xy = np.rint(xyz[:, :, :2] * [4400, -4400] + [720, 720]).astype(np.int32)
        canvas = np.full((1440, 1440, 3), [20, 28, 40], np.uint8)
        for k in np.argsort(xyz[:, :, 2].mean(1)):
            if abs(xyz[k, :, 2].mean()) < 0.18:
                cv2.fillConvexPoly(canvas, xy[k], rgb[k])
        view = cv2.resize(canvas, (720, 720), interpolation=cv2.INTER_AREA)
        view[:82] = view[-60:] = [20, 28, 40]
        for y, text in [
            (32, title),
            (65, ROLES[i] + "   |   hinge fix #18390"),
            (
                697,
                "    ".join(
                    f"{a} {v:+.1f}"
                    for a, v in zip(("Flex", "Ulnar", "Pro"), values[i], strict=True)
                )
                + " deg",
            ),
        ]:
            cv2.putText(
                view,
                text,
                (24, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                parts[i + 1][1],
                2,
                cv2.LINE_AA,
            )
        views.append(view)
    if not cv2.imwrite(str(path), np.hstack(views)[:, :, ::-1]):
        raise OSError(path)


def plot(path: Path, club: str, t: np.ndarray, data: np.ndarray, top: float) -> None:
    """Plot bilateral angle traces with reference bands and the top of swing."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(13, 9), sharex=True, layout="constrained")
    outside = flags(data)
    for (j, i), ax in np.ndenumerate(axes):
        y = data[:, i, j]
        ax.axhspan(*ROM[j], color="#daf2ea")
        ax.axvline(0, color="gray", ls=":")
        ax.axvline(top, color="gray", ls=":")
        ax.plot(t, y, color="#184772")
        ax.scatter(t[outside[:, i, j]], y[outside[:, i, j]], s=5, color="#c53629")
        if j < 2:
            mean, sd = TOP[i][j]
            ax.errorbar(top, mean, yerr=sd, fmt="o", color="#993f9f", capsize=6)
        ax.set_title(f"{ROLES[i]}    + / −   {AXES[j]} (°)")
        if j == 2:
            ax.set_xlabel("Seconds From Impact")
    fig.suptitle(
        f"{club}   |   Green = AAOS ROM   •   Red = Outside ROM   •   Purple = Sweeney Driver Top ±1 SD\nDotted Lines = Top and Impact   |   References and Gaps in index.md"
    )
    fig.savefig(path, dpi=145)
    plt.close(fig)


NOTES = """# Wrist Evidence

Model estimates from fitted grip bodies, not measured bones. Right-handed.
Use fresh showcase caches. Source scripts/golfer/env.sh and run
MUJOCO_GL=disable "$PY" /path/to/scripts/wrist_evidence.py.
The driver uses the Stiff demo trajectory and the iron uses the tour fit.
Native samples from address through finish plus exact event samples.
Midpoints are temporal, rounded to a frame. Follow-through is halfway from impact to finish.

## Calibration and References

- [Wu et al., ISB II §§3–4](https://media.isbweb.org/images/documents/standards/isb_jcs_part_ii.pdf).
  HRG-00 model zero, arms forward, thumbs up, straight wrist (third metacarpal aligned
  with radius), no measured landmark calibration. Neutral body offsets applied to world
  rotations. Intrinsic ZXY of radius transpose times hand for flexion and ulnar deviation,
  third ZXY angle of humerus transpose times forearm for pronation. Positive flexion,
  ulnar deviation and pronation on both sides. Negative extension, radial deviation
  and supination. Degrees throughout. Lead hand follows club, trail follows standoff.
- [Norkin & White, Table A.1, AAOS column](https://fadavispt.mhmedical.com/content.aspx?bookid=3621&sectionid=303386712).
  General ROM −70 to 80, −20 to 30, −80 to 80 respectively. Descriptive, not injury limits.
- [Sweeney et al., Wrist Kinematics During the Golf Drive, Results](https://www.researchgate.net/profile/Matthew-Sweeney-3/publication/228466375_Wrist_Kinematics_During_the_Golf_Drive_from_a_Bilaterally_Anatomical_Perspective/links/0912f50cad4f6d53fb000000/Wrist-Kinematics-During-the-Golf-Drive-from-a-Bilaterally-Anatomical-Perspective.pdf#page=2).
  Ten skilled men, driver top mean ± SD, lead −37±8 and −9±15, trail −68±12 and +16±21
  (flexion and ulnar). Context only for iron. No matched iron, pronation or continuous
  golf bands verified. Different calibrations may shift comparisons.
- Close-ups use #18390 posed meshes, amber lead and blue trail, opposite orthographic
  views. Driver binding updated to the same wrist pivot. Hinge checked within 1 µm at
  each event. Skin blending and grip closure are visual approximations.

## Files

- [index.md](index.md) includes every out-of-ROM sample and every top comparison outside one SD.
"""


def report(out: Path, club: str, g: Any, events: dict, lines: list[str]) -> None:
    """Validate swing events and export one club's traces and annotated views."""
    a, top, impact, end = (events[k] for k in ("address", "top", "contact", "finish"))
    if not (np.isfinite(events["rate"]) and events["rate"] > 0):
        raise ValueError("Expected a positive finite sample rate")
    if not 0 <= a < top < impact < end < len(g.TW):
        raise ValueError("Events outside fit or out of order")
    keys = [
        a,
        round((a + top) / 2),
        top,
        round((top + impact) / 2),
        impact,
        round((impact + end) / 2),
    ]
    frames = np.union1d(np.arange(a, end + 1), keys)
    times = (frames - impact) / events["rate"]
    data = sample(g, frames)
    abnormal = flags(data)
    lines.append(
        f"- {club} fitted angle array SHA-256 {hashlib.sha256(data.tobytes()).hexdigest()}"
    )
    prefix = club.lower()
    np.savetxt(
        out / f"{prefix}.csv",
        np.column_stack((frames, times, data.reshape(len(times), 6))),
        delimiter=",",
        header="frame,seconds_from_impact,L_flex,L_ulnar,L_pro,R_flex,R_ulnar,R_pro",
        comments="",
    )
    plot(out / f"{prefix}.png", club, times, data, (top - impact) / events["rate"])
    lines.append(
        f"\n## {club}\n\n[Angles]({prefix}.csv) · [Comparison]({prefix}.png)\n"
    )
    for j, (label, u) in enumerate(zip(EVENTS, keys, strict=True)):
        name = f"{prefix}_{j + 1}.png"
        k = np.searchsorted(frames, u)
        closeup(
            g, u, data[k], f"{club}   /   {label}   /   {times[k]:+.3f} s", out / name
        )
        lines.append(f"- [{label}]({name}) frame {u:g}")
    lines.append(f"\n### {club} Flags ({abnormal.sum()} Outside ROM)\n")
    for i, row in enumerate(TOP):
        for j, (mean, sd) in enumerate(row):
            value = data[np.searchsorted(frames, top), i, j]
            if abs(value - mean) > sd:
                lines.append(
                    f"- Top {ROLES[i]} {AXES[j]} {value:+.3f}° outside driver {mean}±{sd}°"
                )
    for k, i, j in np.argwhere(abnormal):
        lines.append(
            f"- Frame {frames[k]:.6f} ({times[k]:+.6f} s) {ROLES[i]} {AXES[j]} {data[k, i, j]:+.4f}°"
        )


def main() -> None:
    """Generate the driver and 7-iron reports and write their local index."""
    import export
    import poses
    import tlo
    from film_i import G

    class Driver(export.Swing):
        def _bind_hands(self) -> None:
            super()._bind_hands()
            for z in self.side.values():
                z["W"] = z["ph"]
                z["ax"] = unit(z["E"] - z["W"])

    out = Path(os.environ["PKG"]) / "wrist_evidence"
    out.mkdir(exist_ok=True)
    native = json.loads(
        Path(
            "docs/development/simscape_tour_matching/native_evidence/native_geometry_spec_9967.json"
        ).read_bytes()
    )
    check_spec_family(export.prep.build("Stiff")[1], native)
    with np.load(
        Path(os.environ["PV"]) / "work_gears_6iron/out" / f"{tlo.TOUR}_f.npz"
    ) as bundle:
        check_spec_family(json.loads(bytes(bundle["spec"])), native)
    lines = [NOTES]
    for module in (poses, export, tlo):
        source = Path(module.__file__)
        lines.append(
            f"- Input script {source.name} SHA-256 {hashlib.sha256(source.read_bytes()).hexdigest()}"
        )
    driver = Driver()
    driver.O = np.zeros(3)
    report(
        out,
        "Driver",
        driver,
        dict(
            export.EVENTS, contact=export.IMPACT, rate=1 / np.diff(driver.state["t"])[0]
        ),
        lines,
    )
    events = tlo.EV[tlo.TOUR]
    report(out, "7-Iron", poses.Golfer(G(tlo.TOUR), events["contact"]), events, lines)
    (out / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
