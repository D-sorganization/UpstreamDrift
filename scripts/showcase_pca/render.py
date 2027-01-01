"""Principal-component video with the dominant joints marked on the golfer.

python3 -m scripts.showcase_pca --bundle B.npz --work DIR --key NAME --out OUT.mp4

``DIR`` holds the Blender frames ``fr_<key>/fo``, the camera timeline
``tl_<key>.json`` and ``mesh_<key>.npz`` (for the course origin). The joint
angles are the bundle's prescribed motion. Writes the video and the loadings
table ``<out>.json``. Nothing is rendered in place of a missing golfer frame.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.same_input_bundle import shaft_inputs
from src.shared.python.analysis import pca_joint_loadings as pca
from src.shared.python.impact_parameters.flight_video import write_mp4
from src.tools.native_viewer_export.backends.mujoco_worker import build_scene_xml
from src.tools.native_viewer_export.closed_loop_grip import seat_grip_closure

SIZE, PANE, FPS = (1920, 1080), (860, 920), 30
COLORS = ((76, 201, 240), (247, 37, 133), (255, 209, 102))
TOP_JOINTS, ARROW_S = 4, 0.15
BG, FG, MUTED = (17, 19, 26), (232, 232, 238), (170, 170, 187)


@dataclass
class Swing:
    """The model and its prescribed motion at the rendered samples."""

    model: mujoco.MjModel
    q: np.ndarray
    times: np.ndarray
    coordinates: list[str]
    address: np.ndarray
    dof_body: list[int]


def load_swing(bundle: Path, samples: np.ndarray) -> Swing:
    """Joint angles of the bundle at native ``samples`` (shaft and slides out)."""
    data = np.load(bundle, allow_pickle=True)
    spec, q_ref = shaft_inputs(bytes(data["spec"]), data["reference_q"], "chain")
    xml, _ = build_scene_xml(spec, modern_grip=True)
    model = mujoco.MjModel.from_xml_string(xml)
    order = json.loads(spec)["coordinate_order"]
    state = mujoco.MjData(model)
    address = np.array([model.joint(n).qposadr[0] for n in order])
    q = np.zeros((len(samples), model.nq))
    for row, i in enumerate(samples):
        q[row, address] = seat_grip_closure(model, state, q_ref[i], order)
    names = [n for n in order if "Translation" not in n and not n.startswith("shaft")]
    return Swing(
        model,
        q,
        samples * float(json.loads(str(data["manifest"]))["dt_s"]),
        names,
        np.array([model.joint(n).qposadr[0] for n in names]),
        [int(model.joint(n).bodyid[0]) for n in names],
    )


def _tip(model: mujoco.MjModel, body: int) -> int:
    """The body a joint visibly carries: the next one down the chain, if any."""
    for child in range(model.nbody):
        if model.body_parentid[child] == body and model.body_mass[child] > 0:
            return child
    return body


def joint_points(swing: Swing, part: pca.ComponentLoadings, row: int) -> list:
    """``(joint, share, at, towards)`` world points for the dominant joints.

    ``towards`` is where the carried segment goes if only this joint follows the
    component for ``ARROW_S`` seconds at the current score rate.
    """
    rate = np.gradient(part.scores, swing.times)[row] / part.score_sd_deg
    data = mujoco.MjData(swing.model)
    out = []
    for joint in part.joints[:TOP_JOINTS]:
        ids = [swing.coordinates.index(c) for c, _ in joint.motion_deg]
        body = swing.dof_body[ids[0]]
        tip = _tip(swing.model, body)
        data.qpos[:] = swing.q[row]
        mujoco.mj_kinematics(swing.model, data)
        mujoco.mj_comPos(swing.model, data)
        at, start = data.xpos[body].copy(), data.xipos[tip].copy()
        for i, (_, degrees) in zip(ids, joint.motion_deg, strict=True):
            data.qpos[swing.address[i]] += np.radians(degrees) * rate * ARROW_S
        mujoco.mj_kinematics(swing.model, data)
        mujoco.mj_comPos(swing.model, data)
        out.append((joint.joint, joint.share, at, at + data.xipos[tip] - start))
    return out


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=size)


def _panel(
    draw: ImageDraw.ImageDraw, part: pca.ComponentLoadings, swing: Swing, row: int
) -> None:
    colour, x = COLORS[part.index - 1], 920
    title = f"Movement pattern {part.index} (PC{part.index}): "
    title += f"{100 * part.variance_ratio:.0f}% of posture change"
    draw.text((x, 100), title, font=_font(32), fill=colour)
    draw.text((x, 150), "Joints in this pattern (share of it)", font=_font(22), fill=FG)
    for rank, joint in enumerate(part.joints[:8]):
        y = 188 + 38 * rank
        draw.text((x, y), f"{rank + 1}. {joint.joint}", font=_font(24), fill=FG)
        end = x + 300 + 520 * joint.share
        draw.rectangle((x + 300, y + 5, end, y + 25), fill=colour)
        draw.text((end + 10, y), f"{100 * joint.share:.0f}%", font=_font(22), fill=FG)
    draw.text((x, 520), "Score through the swing (deg)", font=_font(22), fill=FG)
    span = float(np.ptp(part.scores)) or 1.0
    xs = x + 960 * (swing.times - swing.times[0]) / np.ptp(swing.times)
    ys = 800 - 230 * (part.scores - part.scores.min()) / span
    draw.line(list(zip(xs, ys, strict=True)), fill=colour, width=3)
    draw.line((xs[row], 560, xs[row], 805), fill=FG, width=2)
    draw.text((xs[row] + 6, 805), f"{part.scores[row]:+.0f}", font=_font(20), fill=FG)
    for n, line in enumerate(pca.PLAIN_EXPLANATION):
        draw.text((x, 860 + 34 * n), line, font=_font(22), fill=MUTED)


def _overlay(
    draw: ImageDraw.ImageDraw, camera: dict, origin: np.ndarray, marks: list, colour
) -> None:
    used: list[float] = []  # label rows already taken
    for name, share, at, towards in marks:
        a, b = pca.project(camera, np.array([at, towards]) - origin, PANE)
        radius = 7 + 30 * share
        a = a + (10, 80)
        b = b + (10, 80)
        draw.ellipse((*(a - radius), *(a + radius)), outline=colour, width=5)
        length = np.linalg.norm(b - a)
        if length > 4:
            e = (b - a) / length
            side = np.array([-e[1], e[0]]) * 8
            draw.line((*a, *b), fill=(255, 255, 255), width=4)
            head = [tuple(b + 8 * e), tuple(b - 8 * e + side), tuple(b - 8 * e - side)]
            draw.polygon(head, fill=(255, 255, 255))
        x, y = a + (radius, -10)
        while any(abs(y - other) < 22 for other in used):
            y += 22
        used.append(y)
        draw.text(
            (x, y),
            name,
            font=_font(20),
            fill=(255, 255, 255),
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )


def frames(
    swing: Swing, parts: Sequence[pca.ComponentLoadings], work: Path, key: str
) -> Iterator[np.ndarray]:
    """One pass of the swing per component."""
    timeline = json.loads((work / f"tl_{key}.json").read_text(encoding="utf-8"))
    origin = np.load(work / f"mesh_{key}.npz")["O"]
    for part in parts:
        for row in range(len(swing.times)):
            page = Image.new("RGB", SIZE, BG)
            golfer = Image.open(work / f"fr_{key}" / "fo" / f"{row:05d}.png")
            page.paste(golfer.convert("RGB"), (10, 80))
            draw = ImageDraw.Draw(page)
            draw.text((20, 20), "Which joints move together", font=_font(40), fill=FG)
            marks = joint_points(swing, part, row)
            _overlay(draw, timeline["cam"]["fo"], origin, marks, COLORS[part.index - 1])
            _panel(draw, part, swing, row)
            note = "Rings: joints (size = share). Arrows: direction this pattern "
            note += "is moving them now. Model output, prescribed motion."
            draw.text((20, 1030), note, font=_font(20), fill=MUTED)
            yield np.asarray(page)


def main(argv: Sequence[str] | None = None) -> int:
    """Render the video and write the loadings table."""
    parser = argparse.ArgumentParser(prog="showcase_pca", description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"{args.out} exists; nothing is overwritten")
    timeline = json.loads((args.work / f"tl_{args.key}.json").read_text("utf-8"))
    samples = np.array([int(round(f["u"])) for f in timeline["frames"]])
    swing = load_swing(args.bundle, samples)
    angles = np.degrees(swing.q[:, swing.address])
    joints = {c: pca.plain_joint_name(c) for c in swing.coordinates}
    parts = pca.joint_loadings(angles, swing.coordinates, joints, len(COLORS))
    args.out.with_suffix(".json").write_text(
        json.dumps(pca.export_loadings(parts), indent=2), encoding="utf-8"
    )
    codec, count = write_mp4(
        frames(swing, parts, args.work, args.key), args.out, FPS, SIZE
    )
    print(f"wrote {args.out.name}: {count} frames, {codec}")
    return 0
