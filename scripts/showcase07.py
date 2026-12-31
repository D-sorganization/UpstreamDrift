"""Showcase 07. Run with the zero-loft SBS asset directory as cwd.

blender -b --factory-startup --python-exit-code 1 -P showcase07.py -- shell OUTPUT
python showcase07.py compose OUTPUT
python showcase07.py install OUTPUT

Install beside the private zero-loft SBS compositor after rendering into an absolute,
persistent OUTPUT. Its 07 mode then always verifies before replacing 07.
The source supplies axial forces in N, without anatomical section areas.
Only a separate axial_stress_mpa series in the same sample and body order
enables the MPa scale. No area or anatomical stress is inferred from force.
Use a fresh output directory to regenerate the synchronized shell at impact.
The bar shows the negative and positive extrema across ribbon bodies, with
one symmetric full scale from the largest absolute sample through contact.
GRF arrows use 0.0006 m/N in world coordinates in both views. The vertical
readout divides by body weight in N. The 10 N ribbon deadband is independent
of both scales. These are display rules, not validation of the source loads.
Shaft stripes indicate projected bending polarity only, not tissue stress.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path
from typing import Any

import numpy as np


def shell(n: Any) -> None:
    """Only the first front surface attenuates the fairway."""
    clear = n.n("ShaderNodeBsdfTransparent").outputs[0]
    dim = n.n("ShaderNodeBsdfTransparent", {0: (0.048, 0.084, 0.15, 1)}).outputs[0]
    glow = n.n("ShaderNodeEmission", {0: (0.55, 0.85, 1, 1), 1: 2.8}).outputs[0]
    edge = n.math("MULTIPLY", 0.35, n.n("ShaderNodeLayerWeight").outputs["Fresnel"])
    face = n.n("ShaderNodeMixShader", {0: edge, 1: dim, 2: glow}).outputs[0]
    hidden = n.math(
        "MAXIMUM",
        n.n("ShaderNodeNewGeometry").outputs["Backfacing"],
        n.n("ShaderNodeLightPath").outputs["Transparent Depth"],
    )
    shader = n.n("ShaderNodeMixShader", {0: hidden, 1: face, 2: clear})
    n.n("ShaderNodeOutputMaterial", {0: shader.outputs[0]})


def _swing_frame(tl: Any, i: int, impact: int, q: Any) -> Any:
    """Anchor both passes to the physical contact sample at the impact keyframe."""
    if i == impact:
        return {**q, "u": tl.I, "tb": tl.TI}
    if i < impact:
        u = q["u"]
        if (
            isinstance(u, bool)
            or not isinstance(u, (int, float, np.integer, np.floating))
            or not 0 <= u < tl.I
        ):
            raise ValueError("Expected a pre-impact sample")
    return q


def render(root: Path) -> None:
    """Render both panes, always refreshing the synchronized impact frame."""
    sys.argv[sys.argv.index("--") + 1 :] = ["shell", "24"]
    scene = runpy.run_path("bl_sbs_v7_shading.py")
    mat = scene["D"].materials.new("Envelope")
    shell(scene["NT"](mat))
    scene["cy"].transparent_max_bounces = 32
    for obj, *_ in scene["SK"] + scene["GE"]:
        if not any(k in obj.name for k in ("shaft", "grip", "_10_head")):
            obj.data.materials[0] = mat
    tl = scene["tl"]
    impact = tl.keyframes()["04_impact"]
    for i, sample in enumerate(scene["TLN"]):
        q = _swing_frame(tl, i, impact, sample)
        if scene["fade_for"](q) <= 0:
            break
        for pane in ("fo", "dtl"):
            path = root / pane / f"{i:05d}.png"
            path.parent.mkdir(exist_ok=True, parents=True)
            if i == impact or not path.exists():
                scene["update_golfer_and_shading"](q["u"], scene["fade_for"](q))
                scene["BO"].location = scene["tl"].ballat(q["tb"])
                scene["set_camera"](q["cam"][pane])
                settings = scene["sc"].render
                settings.resolution_x, settings.resolution_y = scene["tl"].PANE[pane]
                settings.filepath = str(path)
                scene["bpy"].ops.render.render(write_still=True)


COLORS = {1: (230, 97, 0), -1: (0, 136, 204)}
# Joint pairs and signed proximal loads in zero-loft SBS's body order.
BONES = (
    ("hip_flexion_r", "hip_flexion_l", "trunk_lumbar", 15),
    ("lumbar_flexion", "thoracic_flexion", "trunk_lumbar", 20),
    ("thoracic_flexion", "NeckInputX", "COMRod", 21),
    ("LSInputX", "LEInput", "LUpperArm", 14),
    ("LEInput", "LWFlex", "LLowerForearm", 13),
    ("RSInputX", "REInput", "RUpperArm", 14),
    ("REInput", "RWFlex", "RLowerForearm", 13),
    *(
        (f"{joint}_{side}", f"{end}_{side}", f"{load}_{side}", width)
        for side in "lr"
        for joint, end, load, width in (
            ("hip_flexion", "knee_angle", "femur", 17),
            ("knee_angle", "ankle_angle", "tibia", 12),
        )
    ),
)


def polarity(load: float) -> int:
    """A 10 N neutral band preserves the 13 N trail-arm reversal at transition."""
    if isinstance(load, bool) or not isinstance(load, (int, float, np.number)):
        raise TypeError("Numeric load required")
    if not np.isfinite(load):
        raise ValueError("Nonfinite load")
    return int(np.sign(load)) if abs(load) > 10 else 0


def check_core(frame: np.ndarray, mask: np.ndarray, sign: int, label: str) -> float:
    """Return the correct-polarity pixel fraction, raising if a core is obscured."""
    if isinstance(sign, bool) or sign not in COLORS:
        raise ValueError(f"{label}: invalid polarity sign {sign!r}")
    pixels = frame[mask].astype(float)
    delta = np.abs(pixels - COLORS[sign])
    ratio = float(np.mean(delta.max(axis=1) <= 52)) if len(pixels) else 0.0
    if len(pixels) < 40 or ratio < 0.70:
        raise ValueError(
            f"{label}: {len(pixels)} core pixels, {ratio:.1%} correct polarity"
        )
    return ratio


def ribbons(
    shape: tuple[int, int], segments: list[Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize by camera depth. IDs are geometric, independent of final RGB."""
    depth = np.full(shape, np.inf)
    ids = np.zeros(shape, np.int16)
    stripes = np.zeros(shape, bool)
    for index, (points, z, sign, width) in enumerate(segments, 1):
        if not sign:
            continue
        a, b = points
        direction = b - a
        length = max(float(np.linalg.norm(direction)), 0.001)
        dx, dy = direction / length
        x, y = np.maximum(np.floor(points.min(0) - width), 0).astype(int)
        right, bottom = np.ceil(points.max(0) + width).astype(int)
        roi = np.s_[y : max(y, bottom), x : max(x, right)]
        yy, xx = np.indices(depth[roi].shape)
        rx, ry = xx + x - a[0], yy + y - a[1]
        along = rx * dx + ry * dy
        cross = abs(rx * dy - ry * dx)
        t = np.clip(along / length, 0, 1)
        dist = np.hypot(cross, along - t * length)
        camera_z = 1 / ((1 - t) / z[0] + t / z[1])
        front = (dist <= width / 2) & (camera_z < depth[roi])
        depth[roi][front] = camera_z[front]
        ids[roi][front] = index
        marks = (sign < 0) & (
            (t * max(1, round(length / 18)) + 0.55 * cross / width) % 1 < 0.19
        )
        stripes[roi][front] = marks[front]
    return ids, stripes


def paint(
    im: np.ndarray, segments: list[Any], ids: np.ndarray, stripes: np.ndarray
) -> None:
    """Blend the ribbon glow into ``im`` in place, then overlay solid ribbon cores."""
    import cv2

    palette = np.array(
        [(0, 0, 0)] + [COLORS.get(s, (0, 0, 0)) for _, _, s, _ in segments], np.uint8
    )
    layer = palette[ids]
    layer[stripes] = (131, 228, 255)
    glow = cv2.GaussianBlur(layer, (31, 31), 6)
    cv2.addWeighted(im, 1, glow, 0.48, 0, dst=im)
    im[ids > 0] = layer[ids > 0]


def project(r: Any, pose: Any, q: Any, pane: str, loads: dict[str, float]) -> list[Any]:
    """Project signed body loads and shaft bending into pane-pixel segments."""

    def point(joint: str) -> np.ndarray:
        return r.tl.cw(pose.joint(joint).xanchor)

    def px(points: Any) -> Any:
        return r.tl.px(q["cam"][pane], points, *r.tl.PANE[pane])

    segments = [
        (*px([point(a), point(b)]), polarity(loads[name]), width)
        for a, b, name, width in BONES
    ]
    # Outside of each projected bend is elongated. Display bending only.
    shaft, z = px([point("club_free")] + [point(f"shaft_bend_x_{i}") for i in range(4)])
    for j in range(1, 4):
        prev = shaft[j] - shaft[j - 1]
        vec = shaft[j + 1] - shaft[j]
        normal = np.array([-vec[1], vec[0]]) / max(float(np.linalg.norm(vec)), 1e-6)
        bend = float(prev @ normal)
        if abs(bend) > 0.04:
            for side in (-1, 1):
                segments.append(
                    (
                        shaft[j : j + 2] + side * normal * 3,
                        z[j : j + 2],
                        int(np.sign(bend)) * side,
                        4,
                    )
                )
    return segments


def verify(path: Path, expected: dict[int, Any], count: int) -> dict[str, float]:
    """Decode every delivery frame before publishing, checking only anatomical cores."""
    import cv2

    results = {}
    video = cv2.VideoCapture(str(path))
    try:
        if (
            len(expected) < 6
            or set(expected) != set(range(len(expected)))
            or len(expected) > count
        ):
            raise ValueError("Missing swing samples")
        for i in range(count):
            ok, bgr = video.read()
            if not ok or bgr.shape != (1080, 1920, 3):
                raise ValueError(f"Bad delivery frame {i}")
            if i not in expected:
                continue
            for pane in ("fo", "dtl"):
                x, y, shape, segments, required = expected[i][pane]
                if len(segments) < len(BONES) or any(
                    not segments[k - 1][2] for k in required
                ):
                    raise ValueError(f"Missing required load at {i}/{pane}")
                ids, stripes = ribbons(shape, segments)
                if np.count_nonzero((ids > 0) & (ids <= len(BONES))) < 1000:
                    raise ValueError(f"Insufficient anatomy at {i}/{pane}")
                rgb = bgr[y : y + shape[0], x : x + shape[1], ::-1]
                for j, (_, _, sign, _) in enumerate(segments[: len(BONES)], 1):
                    mask = (ids == j) & ~stripes
                    if mask.sum() < 40 and j not in required:
                        continue
                    label = f"{i}/{pane}/{BONES[j - 1][0]}"
                    results[label] = check_core(rgb, mask, sign, label)
        if video.read()[0] or not results:
            raise ValueError("Unexpected frame count or empty QC")
    finally:
        video.release()
    return results


def _hud_series(
    data: Any, names: list[str], contact: int, weight: float
) -> tuple[np.ndarray, float, str, float]:
    """Lock the range to the displayed bodies and samples through contact."""
    if isinstance(weight, bool) or not isinstance(
        weight, (int, float, np.integer, np.floating)
    ):
        raise TypeError("Numeric body weight required")
    try:
        bw = float(weight)
    except OverflowError as exc:
        raise ValueError("Unrepresentable body weight") from exc
    if not np.isfinite(bw) or bw <= 0:
        raise ValueError("Positive finite body weight required")
    for key in ("grf_net_cw", "cop_net_cw"):
        vectors = data[key]
        if (
            vectors.ndim != 2
            or vectors.shape[1] != 3
            or len(vectors) <= contact
            or vectors.dtype.kind not in "iuf"
            or not np.isfinite(vectors[: contact + 1]).all()
        ):
            raise ValueError(f"Invalid {key} samples through impact")
    index = {name: i for i, name in enumerate(names)}
    displayed = {bone[2] for bone in BONES}
    if len(index) != len(names) or not displayed.issubset(index):
        raise ValueError("Ambiguous or missing axial loads")
    columns = [index[name] for name in sorted(displayed)]
    forces = data["axial_loads_n"]
    if (
        forces.ndim != 2
        or forces.shape[0] <= contact
        or forces.shape[1] != len(names)
        or forces.dtype.kind not in "iuf"
        or not np.isfinite(forces[: contact + 1, columns]).all()
    ):
        raise ValueError("Misaligned axial loads")
    series = forces[:, columns]
    unit = "N"
    if "axial_stress_mpa" in data:
        stress = data["axial_stress_mpa"]
        if stress.shape != forces.shape or stress.dtype.kind not in "iuf":
            raise ValueError("Expected sample- and body-aligned numeric axial stress")
        series = stress[:, columns]
        if not np.array_equal(
            np.sign(series[: contact + 1]), np.sign(forces[: contact + 1, columns])
        ):
            raise ValueError("Axial stress and force polarity disagree")
        unit = "MPa"
    shown = series[: contact + 1].astype(float)
    if not np.isfinite(shown).all():
        raise ValueError("Nonfinite stress or load")
    peak = float(np.max(np.abs(shown)))
    if not peak:
        raise ValueError("Empty stress or load range")
    return series.astype(float, copy=False), peak, unit, bw


def _draw_scale(
    im: np.ndarray, values: np.ndarray, peak: float, unit: str, impact: bool
) -> None:
    """Show compression and tension extrema on a shared symmetric axis."""
    import cv2

    ink = (232, 242, 255)
    cv2.rectangle(im, (36, 930), (412, 1018), (18, 30, 45), -1)
    cv2.rectangle(im, (52, 965), (396, 978), (52, 70, 87), -1)
    for sign in (-1, 1):
        extent = max(0.0, float(np.max(sign * values)) / peak)
        if extent:
            x = 224 + sign * round(172 * extent)
            cv2.rectangle(im, (224, 965), (x, 978), COLORS[sign], -1)
            if sign < 0:
                for mark in range(218, x + 5, -16):
                    cv2.line(im, (mark - 5, 965), (mark, 971), (131, 228, 255), 2)
                    cv2.line(im, (mark, 971), (mark - 5, 978), (131, 228, 255), 2)
    cv2.line(im, (224, 962), (224, 981), ink, 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    right = f"+{peak:.4g} {unit}"
    width = cv2.getTextSize(right, font, 0.55, 1)[0][0]
    for x, label in [(52, f"-{peak:.4g} {unit}"), (219, "0"), (396 - width, right)]:
        cv2.putText(im, label, (x, 954), font, 0.55, ink, 1, cv2.LINE_AA)
    cv2.putText(
        im, "Ribbon Deadband  |F| <= 10 N", (52, 1005), font, 0.55, ink, 1, cv2.LINE_AA
    )
    if impact:
        cv2.putText(im, "Impact  0 ms", (1100, 1050), font, 0.65, ink, 2, cv2.LINE_AA)


def _decorate_canvas(r: Any) -> None:
    canvas, _ = r._base_07_shading()
    draw = r.ImageDraw.Draw(canvas)
    draw.rectangle((36, 1028, 1310, 1060), fill=r.SURF)
    draw.text(
        (44, 1036),
        "Solid: tension    /    Chevrons: compression    /    Shaft: projected bending    /    Loads through impact only",
        font=r.font(16),
        fill=r.MUT,
    )
    draw.rectangle((36, 930, 412, 1018), fill=r.SURF)
    for x, sign in ((44, -1), (238, 1)):
        draw.rounded_rectangle((x, 940, x + 156, 970), 5, fill=COLORS[sign])
    for x in range(55, 197, 21):
        draw.line([(x, 947), (x + 8, 955), (x, 963)], fill=(131, 228, 255), width=4)
    draw.text((44, 980), "Neutral Band    |F| <= 10 N", font=r.font(16), fill=r.MUT)


def _compose_post_impact(r: Any, root: Path, base: Any, i: int, q: Any) -> np.ndarray:
    import cv2

    natural = r.compose_07_shading(q, base[i])
    fade = 1 - (q["tb"] - r.tl.TI) / 0.13
    if fade <= 0:
        return natural
    paths = {p: root / p / f"{i:05d}.png" for p in r.POS}
    return cv2.addWeighted(natural, 1 - fade, r.compose_07_shading(q, paths), fade, 0)


def _paint_swing_panes(
    r: Any,
    im: np.ndarray,
    pose: Any,
    q: Any,
    loads: dict[str, float],
    grf_cop: tuple[Any, Any, float],
    required: set[int],
) -> dict[str, Any]:
    import cv2

    grf, cop, bw = grf_cop
    frame_expected: dict[str, Any] = {}
    for pane, (x, y) in r.POS.items():
        w, h = r.tl.PANE[pane]
        view = im[y : y + h, x : x + w]
        points, _ = r.tl.px(q["cam"][pane], [cop, cop + grf * 0.0006], w, h)
        a, b = np.rint(points).astype(int)
        cv2.arrowedLine(view, a, b, (64, 239, 175), 4, cv2.LINE_AA, tipLength=0.15)
        segments = project(r, pose, q, pane, loads)
        frame_expected[pane] = (x, y, (h, w), segments, required)
        paint(view, segments, *ribbons((h, w), segments))
    text = f"Vertical GRF  {grf[2]:.0f} N  /  {100 * grf[2] / bw:.0f}% BW"
    cv2.putText(
        im,
        text,
        (920, 53),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (64, 239, 175),
        2,
        cv2.LINE_AA,
    )
    return frame_expected


def compose(root: Path) -> None:
    """Compose the 07 video and publish it only after decoded-frame verification."""
    import json
    from importlib.util import module_from_spec, spec_from_file_location

    import mujoco

    spec = spec_from_file_location("render_sbs_videos", Path("render_sbs_videos.py"))
    if spec is None or spec.loader is None:
        raise ImportError("SBS compositor unavailable")
    r: Any = module_from_spec(spec)
    spec.loader.exec_module(r)
    r.TENS_RGB, r.COMP_RGB = COLORS[1], COLORS[-1]
    bio = Path("../work_biomech_clean")
    model = mujoco.MjModel.from_xml_path(str(bio / "view_tour.xml"))
    pose = mujoco.MjData(model)
    fit = np.load(bio / "fit_ref.npz")
    model.body_pos[:] = fit["body_pos"]
    qs = fit["Q"]
    bend = np.load("../work_ballpos_shaftflex/winner_physics.npz")["b_ode"]
    qs[: len(bend), 56:64] = bend
    summary, data = r.load_summary()["wave2"], r._load_npz("zero_loft_wave2.npz")
    names = summary["axial_loads"]["body_short_names"]
    timeline = r.tl.timeline()
    base = r.resolve_sbs_pane_paths(timeline)
    keys = r.tl.keyframes()
    impact, transition = keys["04_impact"], keys["02_top"]
    expected: dict[int, Any] = {}

    if not 0 < transition < impact or set(r.POS) != {"fo", "dtl"}:
        raise ValueError("Both views, transition and impact required")
    if (
        len(bend) <= r.tl.I
        or not np.isfinite(bend).all()
        or np.ptp(bend[: r.tl.I], axis=0).max() < 1e-5
    ):
        raise ValueError("Rigid shaft data")
    _decorate_canvas(r)
    series, peak, unit, bw = _hud_series(
        data, names, r.tl.I, summary["grf_cop"]["body_weight_n"]
    )

    def frame(i: int, q: Any) -> np.ndarray:
        if i > impact:
            return _compose_post_impact(r, root, base, i, q)
        q = _swing_frame(r.tl, i, impact, q)
        shell_paths = {p: root / p / f"{i:05d}.png" for p in r.POS}
        im = r.compose_07_shading(q, shell_paths).copy()
        u = q["u"]
        pose.qpos[:] = r.sample_series(qs, u)
        mujoco.mj_forward(model, pose)
        loads = dict(zip(names, r.sample_series(data["axial_loads_n"], u), strict=True))
        grf = r.sample_series(data["grf_net_cw"], u)
        cop = r.sample_series(data["cop_net_cw"], u)
        required = {3, 4, 5, 8, 9} if i in (transition, impact) else set()
        if i == transition:
            required.add(7)
        expected[i] = _paint_swing_panes(
            r, im, pose, q, loads, (grf, cop, bw), required
        )
        _draw_scale(im, r.sample_series(series, u), peak, unit, i == impact)
        return im

    pending = root / "candidate.mp4"
    count = r.encode_mp4(pending, timeline, frame, hold_frames=24)
    report = verify(pending, expected, count)
    (root / "visibility.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    pending.replace(root / r.VIDEO_COPY["07_shading"]["filename"])


def install(root: Path) -> None:
    """Route the existing private SBS command through the delivery gate."""
    import shutil

    legacy = Path("render_sbs_videos.py")
    source = legacy.read_text(encoding="utf8")
    start = source.index('    elif key == "07_shading":')
    end = source.index("    else:", start)
    if (
        "encode_mp4(" not in source[start:end]
        and "showcase07.py" not in source[start:end]
    ):
        raise ValueError("Unknown SBS compositor")
    if not root.is_absolute() or not (root / "visibility.json").is_file():
        raise ValueError("Expected a verified absolute output directory")
    backup = legacy.with_suffix(".py.pre-hologram")
    if not backup.exists():
        shutil.copy2(legacy, backup)
    shutil.copy2(__file__, root / "showcase07.py")
    route = f"""    elif key == "07_shading":
        import subprocess as _showcase_subprocess
        import shutil as _showcase_shutil

        root = Path({str(root)!r})
        _showcase_subprocess.run([sys.executable, root / "showcase07.py", "compose", root], cwd=WORK_DIR, check=True)
        candidate = out_mp4.with_suffix(".verified.tmp")
        _showcase_shutil.copyfile(root / out_mp4.name, candidate)
        candidate.replace(out_mp4)


"""
    updated = source[:start] + route + source[end:]
    compile(updated, str(legacy), "exec")
    staged = legacy.with_suffix(".py.new")
    staged.write_text(updated, encoding="utf8")
    staged.replace(legacy)


if __name__ == "__main__":
    mode, output = sys.argv[-2:]
    {"shell": render, "compose": compose, "install": install}[mode](Path(output))
