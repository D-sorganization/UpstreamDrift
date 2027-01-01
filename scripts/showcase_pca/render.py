"""Principal-component video with the dominant joints marked on the golfer.

python3 -m scripts.showcase_pca --bundle B.npz --work DIR --key NAME --out OUT.mp4

``DIR`` holds the Blender frames ``fr_<key>/fo``, the camera timeline
``tl_<key>.json`` and ``mesh_<key>.npz`` (for the course origin). The joint
angles are the bundle's prescribed motion. Writes the video and the loadings
table ``<out>.json``. Nothing is rendered in place of a missing golfer frame.
:func:`render_video` is the headless entry point; ``__main__`` only parses.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.shared.python.analysis import pca_joint_loadings as pca
from src.shared.python.impact_parameters.flight_video import write_mp4

LOG = logging.getLogger(__name__)
SIZE, PANE, FPS = (1920, 1080), (860, 920), 30
COLORS = ((76, 201, 240), (247, 37, 133), (255, 209, 102))
TOP_JOINTS, ARROW_S = 4, 0.15
BG, FG, MUTED = (17, 19, 26), (232, 232, 238), (170, 170, 187)


@dataclass
class Swing:
    """The model and its prescribed motion at the rendered samples."""

    model: Any  # mujoco.MjModel
    q: np.ndarray
    times: np.ndarray
    coordinates: list[str]
    address: np.ndarray
    dof_body: list[int]


def _finite_number(value: object, name: str) -> float:
    """Return a finite JSON number, rejecting booleans and coercible strings."""
    message = f"{name} must be a finite number, not a boolean"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(message)
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(message) from error
    if not np.isfinite(number):
        raise ValueError(message)
    return number


def load_swing(bundle: Path, samples: np.ndarray) -> Swing:
    """Joint angles of the bundle at native ``samples`` (shaft and slides out).

    Raises ``ValueError`` for a sample outside the bundle or a time step that is
    not positive.
    """
    with np.load(bundle, allow_pickle=True) as data:
        spec_bytes = bytes(data["spec"])
        reference_q = data["reference_q"]
        dt = _finite_number(json.loads(str(data["manifest"]))["dt_s"], "bundle dt_s")
    if dt <= 0:
        raise ValueError("bundle dt_s must be positive")
    if samples.min() < 0 or samples.max() >= len(reference_q):
        raise ValueError("timeline samples are outside the bundle")

    import mujoco
    from scripts.same_input_bundle import shaft_inputs
    from src.tools.native_viewer_export.backends.mujoco_worker import build_scene_xml
    from src.tools.native_viewer_export.closed_loop_grip import seat_grip_closure

    spec, q_ref = shaft_inputs(spec_bytes, reference_q, "chain")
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
        samples * dt,
        names,
        np.array([model.joint(n).qposadr[0] for n in names]),
        [int(model.joint(n).bodyid[0]) for n in names],
    )


def _tip(model: Any, body: int) -> int:
    """The body a joint visibly carries: the next one down the chain, if any."""
    for child in range(model.nbody):
        if model.body_parentid[child] == body and model.body_mass[child] > 0:
            return child
    return body


def joint_points(swing: Swing, part: pca.ComponentLoadings, row: int) -> list:
    """``(joint, share, at, towards)`` world points for the dominant joints.

    ``towards`` is where the carried segment goes if only this joint follows the
    component for ``ARROW_S`` seconds at the current score rate. Raises
    ``ValueError`` unless the score varies over strictly increasing times.
    """
    import mujoco

    if not part.score_sd_deg > 0:
        raise ValueError(f"component {part.index} does not vary")
    if len(swing.times) < 2 or not (np.diff(swing.times) > 0).all():
        raise ValueError("swing times must be at least two, strictly increasing")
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
    swing: Swing,
    parts: Sequence[pca.ComponentLoadings],
    rows: Sequence[int],
    golfer_frames: Sequence[Path],
    camera: dict,
    origin: np.ndarray,
) -> Iterator[np.ndarray]:
    """One pass of the swing per component; ``rows[i]`` is frame ``i``'s sample."""
    for part in parts:
        for row, path in zip(rows, golfer_frames, strict=True):
            page = Image.new("RGB", SIZE, BG)
            with Image.open(path) as golfer:
                if golfer.size != PANE:
                    raise ValueError(f"{path.name} must be {PANE[0]}x{PANE[1]}")
                page.paste(golfer.convert("RGB"), (10, 80))
            draw = ImageDraw.Draw(page)
            draw.text((20, 20), "Which joints move together", font=_font(40), fill=FG)
            marks = joint_points(swing, part, row)
            _overlay(draw, camera, origin, marks, COLORS[part.index - 1])
            _panel(draw, part, swing, row)
            note = "Rings: joints (size = share). Arrows: direction this pattern "
            note += "is moving them now. Model output, prescribed motion."
            draw.text((20, 1030), note, font=_font(20), fill=MUTED)
            yield np.asarray(page)


def render_video(bundle: Path, work: Path, key: str, out: Path) -> tuple[str, int]:
    """Write ``out`` (``.mp4``) and its loadings table; ``(codec, frame count)``.

    Timeline frames that repeat a sample (holds, slow motion) are drawn each
    time but counted once in the analysis. Raises ``ValueError`` for an output
    that is not ``.mp4`` or a bad timeline, ``FileExistsError`` rather than
    overwrite, and ``FileNotFoundError`` for a missing golfer frame. Neither
    output appears unless the whole video was written.

    Each output is published with a hard link, which atomically refuses an
    existing destination, including one created after the first check. A file
    system without hard links raises ``OSError`` and publishes nothing. Failed
    publication removes only this invocation's files; removing a staging name
    ends ownership of it, so another invocation may reuse the path.
    """
    if out.suffix.lower() != ".mp4":
        raise ValueError("out must be an .mp4 file")
    table = out.with_suffix(".json")
    partial = out.with_name(f"{out.stem}.partial.mp4")
    partial_table = table.with_name(f"{table.stem}.partial.json")
    for path in (out, table, partial, partial_table):
        if path.exists():
            raise FileExistsError(f"{path.name} exists; nothing is overwritten")
    try:
        timeline = json.loads((work / f"tl_{key}.json").read_text(encoding="utf-8"))
        positions = [
            _finite_number(f["u"], "timeline position") for f in timeline["frames"]
        ]
        camera = timeline["cam"]["fo"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"bad timeline for {key}: {error!r}") from error
    if not positions:
        raise ValueError("timeline has no frames")
    with np.load(bundle, allow_pickle=True) as data:
        last_sample = len(data["reference_q"]) - 1
    if any(position < 0 or position > last_sample for position in positions):
        raise ValueError("timeline positions are outside the bundle")
    native = np.array([int(round(position)) for position in positions])
    golfer = [work / f"fr_{key}" / "fo" / f"{i:05d}.png" for i in range(len(native))]
    if missing := [p for p in golfer if not p.is_file()]:
        raise FileNotFoundError(f"{len(missing)} golfer frame(s), first {missing[0]}")
    with np.load(work / f"mesh_{key}.npz") as mesh:
        origin = mesh["O"]
    samples, rows = np.unique(native, return_inverse=True)
    swing = load_swing(bundle, samples)
    angles = np.degrees(swing.q[:, swing.address])
    joints = {c: pca.plain_joint_name(c) for c in swing.coordinates}
    parts = pca.joint_loadings(angles, swing.coordinates, joints, len(COLORS))
    images = frames(swing, parts, rows.tolist(), golfer, camera, origin)
    staged: list[Path] = []
    published: list[Path] = []
    complete = False
    try:
        with partial.open("xb"):
            staged.append(partial)
        written = write_mp4(images, partial, FPS, SIZE)
        with partial_table.open("x", encoding="utf-8") as stream:
            staged.append(partial_table)
            stream.write(json.dumps(pca.export_loadings(parts), indent=2))
        for staging, final in ((partial, out), (partial_table, table)):
            os.link(staging, final)  # never replaces, unlike rename on Unix
            published.append(final)
            staging.unlink()
            staged.remove(staging)
        complete = True
    finally:
        for path in staged:
            path.unlink(missing_ok=True)
        if not complete:
            for path in published:
                path.unlink(missing_ok=True)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and render."""
    parser = argparse.ArgumentParser(prog="showcase_pca", description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        codec, count = render_video(args.bundle, args.work, args.key, args.out)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    LOG.info("wrote %s: %d frames, %s", args.out.name, count, codec)
    return 0
