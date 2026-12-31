"""Compose a fitted, clock-aligned swing into the side-by-side showcase (#17978)."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import mujoco as mj
import numpy as np

from src.shared.python.biomechanics.grf_cop_filtering import zero_phase_filter_wrench_6d
from src.shared.python.force_overlay.glyphs import ForceGlyphStyle
from src.shared.python.model_appearance.body_skin_attire import (
    Attire,
    load_attire_settings,
)
from src.shared.python.motion_capture.swinglab_parsers import (
    MAX_FILE_BYTES,
    parse_c3d_bytes,
    parse_rw3_text,
)
from src.shared.python.playback.parkland_fairway_scene import (
    build_parkland_fairway_scene,
)
from src.shared.python.showcase import side_by_side_cli as cli
from src.shared.python.video_codec.mp4_writer import H264, Mp4Writer

Color = tuple[int, int, int]
_ARROW = ForceGlyphStyle()
#: Optional fit declarations; a fit that states one must state exactly this.
FIT_DECLARATIONS = {
    "joints_units": "m",
    "grip_wrench_units": "N, N*m",
    "ground_wrench_units": "N, N*m",
    "world_frame": "+X downrange, +Z up",
}
_BALL = 18
_WHITE = (245, 244, 240)
_MUTED = (188, 171, 154)
_METRICS = (
    ("Grip Force", "N", (198, 228, 62)),
    ("Grip Couple", "Nm", (92, 184, 255)),
    ("Vertical GRF", "N", (255, 178, 92)),
    ("Free Moment", "Nm", (236, 147, 226)),
)


def read_capture(source: Path) -> tuple[str, int, float]:
    """SHA-256, frame count and sample rate (Hz) of a ``.c3d`` or ``.rw3`` file.

    Raises:
        ValueError: for an oversized or unparsable capture.
    """
    with source.open("rb") as stream:
        raw = stream.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("Capture exceeds the parser size limit")
    capture = (
        parse_c3d_bytes(raw)
        if source.suffix.lower() == ".c3d"
        else parse_rw3_text(raw.decode("utf-8-sig"))
    )
    return sha256(raw).hexdigest(), len(capture.positions_m), capture.sample_rate_hz


def _read_fit(
    source: Path, fit: Path
) -> tuple[float, int, np.ndarray, np.ndarray, np.ndarray]:
    """Return rate, impact frame, joints and smoothed loads of a matching fit.

    Postcondition: joints cover every capture frame; grip and ground wrenches
    stop at the impact frame, after which loads are not modelled. NaN marks a
    withheld value and is accepted only where nothing reads it: loads after
    impact, and the ball point (which is then not drawn).

    Raises:
        ValueError: for another capture, a wrong declared unit or frame, a
            wrong shape, or a non-finite value that would be shown.
    """
    digest, n, rate = read_capture(source)
    with ZipFile(fit) as archive:
        if sum(entry.file_size for entry in archive.infolist()) > 4 * MAX_FILE_BYTES:
            raise ValueError("Oversized fit")
    with np.load(fit, allow_pickle=False) as data:
        if data["source_sha256"].item() != digest:
            raise ValueError("Fit and source digest disagree")
        for key, expected in FIT_DECLARATIONS.items():
            if key in data.files and data[key].item() != expected:
                raise ValueError(f"Expected {key} to be {expected!r}")
        impact = data["impact_frame"].item()
        if type(impact) is not int or not 0 <= impact < n:
            raise ValueError("Expected zero-based impact frame in capture")

        def samples(key: str, *shape: int) -> np.ndarray:
            a = data[key]
            if a.shape != (n, *shape) or a.dtype.kind not in "fiu":
                raise ValueError(f"Expected finite {key} of shape {(n, *shape)}")
            return a.astype(float)

        def finite(key: str, a: np.ndarray, required: np.ndarray) -> np.ndarray:
            if np.isinf(a).any() or np.isnan(a[required]).any():
                raise ValueError(f"Expected finite {key} wherever it is shown")
            return a

        def loads(key: str) -> np.ndarray:
            a = finite(key, samples(key, 6), np.arange(n) <= impact)
            # Cut before smoothing: a zero-phase filter would otherwise carry
            # post-impact samples back into the value held at impact.
            return zero_phase_filter_wrench_6d(a[: impact + 1], fs_hz=rate)[0]

        joints = samples("joints_m", 19, 3)
        shown = np.ones((n, 19, 3), dtype=bool)
        shown[:, _BALL] = False
        finite("joints_m", joints, shown)
        grip, ground = loads("grip_wrench"), loads("ground_wrench")
        return rate, impact, joints, grip, ground


def _pose(points: np.ndarray, t: float) -> np.ndarray:
    """Points at capture sample ``t``, linear between samples."""
    i, j = int(t), min(int(t) + 1, len(points) - 1)
    if t == i:  # never blend in a withheld (NaN) neighbour
        return points[i]
    return points[i] + (points[j] - points[i]) * (t - i)


def _course(r: cli.Rect) -> mj.MjModel:
    course = build_parkland_fairway_scene()
    _, end, _, half = course.fairway_bounds_m
    foliage = []
    for i, tree in enumerate(course.trees):
        x, y, h, w = tree.x_m, tree.y_m, tree.height_m, tree.canopy_radius_m
        if i < 8:
            x, y = (i - 3.5) * 5.5, 83 + i % 3 * 4
        foliage.append(
            f'<geom type="cylinder" pos="{x} {y} {h / 4}" size=".26 {h / 4}" rgba=".25 .18 .11 1"/>'
            f'<geom type="ellipsoid" pos="{x} {y} {h * 0.66}" size="{w} {w} {h * 0.38}" rgba=".08 {0.25 + i % 4 * 0.04} .16 1"/>'
        )
    return mj.MjModel.from_xml_string(f"""
    <mujoco><statistic extent="3"/><visual>
      <global offwidth="{r.width}" offheight="{r.height}" fovy="32"/>
      <map zfar="180"/><quality shadowsize="1024" offsamples="2"/>
      <headlight ambient=".65 .65 .65" diffuse=".4 .4 .4" specular=".1 .1 .1"/>
    </visual><asset>
      <texture type="skybox" builtin="gradient" rgb1=".28 .58 .85" rgb2=".87 .95 1" width="512" height="512"/>
    </asset><worldbody>
      <light pos="-2 -3 5" dir=".4 .6 -1" diffuse=".55 .55 .52"/>
      <geom type="plane" size="0 0 .1" rgba=".29 .54 .21 1"/>
      <geom type="box" pos="{end / 2} 0 -.049" size="{end / 2 + 10} {half} .05" rgba=".34 .62 .26 1"/>
      {"".join(foliage)}
    </worldbody></mujoco>""")


def _camera(points: np.ndarray, r: cli.Rect, axis: int) -> mj.MjvCamera:
    low, high = points[:, :18].min((0, 1)), points[:, :18].max((0, 1))
    camera = mj.MjvCamera()
    camera.lookat[:] = (high + low) / 2
    camera.azimuth, camera.elevation = (90, 0)[axis], -6
    span = high - low
    camera.distance = (
        max(span[2] + 0.65, (span[axis] + 0.43) * r.height / r.width) / 0.57
    )
    return camera


def _player(
    scene: mj.MjvScene, p: np.ndarray, attire: Attire, force: np.ndarray
) -> None:
    """Add oriented solids in world space and a grip-force vector (1 mm/N)."""

    def solid(
        a: np.ndarray,
        b: np.ndarray,
        radius: float,
        color: tuple[float, ...],
        kind: int = mj.mjtGeom.mjGEOM_CAPSULE,
    ) -> None:
        geom = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(
            geom,
            kind,
            np.full(3, radius),
            (a + b) / 2,
            np.eye(3).ravel(),
            np.asarray(color, dtype=np.float32),
        )
        if np.linalg.norm(b - a) > 1e-8:
            mj.mjv_connector(geom, kind, radius, a, b)
        else:
            geom.type = mj.mjtGeom.mjGEOM_SPHERE
        scene.ngeom += 1

    shirt = attire.shirt_rgba or (0.05, 0.09, 0.22, 1.0)
    pants = attire.trousers_rgba or (0.23, 0.27, 0.31, 1.0)
    skin = (0.68, 0.4, 0.25, 1.0)
    white, black = (0.95, 0.96, 0.98, 1.0), (0.04, 0.05, 0.07, 1.0)
    head, neck = p[:2]
    waist = (p[8] + p[9]) / 2
    chest = (p[2] + p[3]) / 2
    solid(neck, head, 0.065, skin)
    solid(head, head + [0.0, 0.0, 0.04], 0.098, skin)
    brim = head + [0.0, 0.0, 0.073]
    solid(brim, brim, 0.1, white)
    solid(
        brim - [0.0, 0.07, 0.0],
        brim - [0.0, 0.07, 0.018],
        0.107,
        white,
        mj.mjtGeom.mjGEOM_CYLINDER,
    )
    solid(waist, chest, 0.146, shirt)
    solid(
        waist, waist + 0.1 * (chest - waist), 0.149, black, mj.mjtGeom.mjGEOM_CYLINDER
    )
    solid(p[2], p[3], 0.094, shirt)
    solid(p[8], p[9], 0.094, pants)
    for i in (0, 1):
        shoulder, elbow, wrist, hip, knee, ankle, toe = p[i + 2 : 16 : 2]
        solid(hip, knee, 0.079, pants)
        solid(knee, ankle, 0.062, pants)
        solid(ankle, toe, 0.053, white)
        solid(shoulder, elbow, 0.052, skin)
        solid(shoulder, (shoulder + elbow) / 2, 0.067, shirt)
        solid(elbow, wrist, 0.045, skin)
        solid(wrist, p[16], 0.042, white if not i else skin)
    solid(p[16], p[17], 0.009, (0.46, 0.52, 0.54, 1.0))
    solid(p[17], p[17], 0.037, black)
    if np.isfinite(p[_BALL]).all():
        solid(p[_BALL], p[_BALL], 0.024, white)
    if np.linalg.norm(force) > _ARROW.magnitude_floor_n:
        solid(
            p[16],
            p[16] + force * _ARROW.force_scale_m_per_n,
            _ARROW.shaft_radius_m,
            (0.1, 0.93, 0.73, 1.0),
            mj.mjtGeom.mjGEOM_ARROW,
        )


def _label(
    frame: np.ndarray, text: str, x: int, y: int, size: float, color: Color
) -> None:
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        size,
        color,
        1 + int(size >= 0.62),
        cv2.LINE_AA,
    )


def _readout(value: float | None) -> str:
    """One decimal place, never a signed zero; ``--`` for a missing sample."""
    return "--" if value is None else f"{round(float(value), 1) + 0.0:.1f}"


def _open_renderer(model: mj.MjModel, height: int, width: int) -> mj.Renderer:
    """Open an offscreen renderer, raising ``RuntimeError`` without OpenGL."""
    try:
        return mj.Renderer(model, height, width)
    except (mj.FatalError, AttributeError, OSError, RuntimeError) as exc:
        raise RuntimeError(f"No OpenGL; set MUJOCO_GL=egl or osmesa: {exc}") from exc


def _charts(
    base: np.ndarray,
    layout: cli.ShowcaseLayout,
    series: dict[str, np.ndarray],
    frames: int,
    rate: float,
) -> list[np.ndarray]:
    """Plot each series, which ends at impact, on the whole capture's time axis."""
    curves = []
    for key, (name, unit, color) in zip(cli.PANEL_KEYS[3:], _METRICS, strict=True):
        r = layout.panels[key]
        values = series[name]
        low, high = min(0.0, float(values.min())), max(0.0, float(values.max()))
        left, right = r.x + 72, r.x + r.width - 24
        bottom, top = r.y + r.height - 34, r.y + 59
        x = np.linspace(left, right, frames)[: len(values)]
        impact = len(values) - 1
        y = bottom - (values - low) * (bottom - top) / max(high - low, 1e-9)
        base[r.y : r.y + r.height, r.x : r.x + r.width] = (42, 30, 22)
        _label(base, f"{name}   /   {unit}", r.x + 20, r.y + 32, 0.62, color)
        for value, row in zip(
            (low, (low + high) / 2, high),
            (bottom, (bottom + top) // 2, top),
            strict=True,
        ):
            cv2.line(base, (left, row), (right, row), (74, 57, 45))
            _label(base, _readout(value), r.x + 9, row + 5, 0.42, _MUTED)
        _label(base, "0 s", left, bottom + 23, 0.45, _MUTED)
        _label(
            base, f"{(frames - 1) / rate:.2f} s", right - 52, bottom + 23, 0.45, _MUTED
        )
        cv2.line(base, (int(x[impact]), top - 7), (int(x[impact]), bottom), _WHITE, 1)
        curve = np.column_stack((x, y)).astype(np.int32)
        cv2.polylines(base, [curve], False, color, 2, cv2.LINE_AA)
        curves.append(curve)
    return curves


def render_showcase(
    source: Path,
    fit: Path,
    target: Path,
    layout: cli.ShowcaseLayout,
    swing_speed: float,
    flight_speed: float,
) -> None:
    """Render only matched samples, publishing atomically after H.264 finalization."""
    cli.validate_cli_paths(source, target)
    cli.validate_layout(layout)
    if fit.resolve() == target.resolve() or layout.width * layout.height > 3840 * 2160:
        raise ValueError("Expected separate output and at most a 4K canvas")
    rate, impact, points, grip, ground = _read_fit(source, fit)
    times = (np.arange(len(points)) / rate).tolist()
    schedule = cli.build_pacing_schedule(
        times,
        impact,
        fps=layout.fps,
        swing_speed=swing_speed,
        flight_speed=flight_speed,
    )
    signals = (
        np.linalg.norm(grip[:, :3], axis=1),
        np.linalg.norm(grip[:, 3:], axis=1),
        ground[:, 2],
        ground[:, 5],
    )
    series = {m[0]: v for m, v in zip(_METRICS, signals, strict=True)}
    hud = cli.evaluate_hud_timeline({k: v.tolist() for k, v in series.items()}, impact)
    base = np.full((layout.height, layout.width, 3), (28, 19, 13), dtype=np.uint8)
    curves = _charts(base, layout, series, len(points), rate)
    settings = load_attire_settings()
    attire = settings.attire(settings.default)
    rect = layout.panels["face_on_3d"]
    cameras = [_camera(points, rect, i) for i in range(2)]
    model = _course(rect)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    with (
        TemporaryDirectory(dir=target.parent) as folder,
        _open_renderer(model, rect.height, rect.width) as renderer,
    ):
        output = Path(folder) / "video.mp4"
        writer = Mp4Writer(output, layout.fps, (layout.width, layout.height))
        try:
            for tick in schedule:
                t = min(round(tick.source_time_s * rate, 10), len(points) - 1)
                frame = base.copy()
                pose = _pose(points, t)
                # Plots, cursor and HUD hold at impact; the force arrow goes.
                u = min(t, impact)
                a, b = int(u), min(int(u) + 1, impact)
                force = np.zeros(3)
                if t <= impact:
                    force = grip[a, :3] + (grip[b, :3] - grip[a, :3]) * (u - a)
                for axis, title in enumerate(("FACE ON", "DOWN THE LINE")):
                    r = layout.panels[cli.PANEL_KEYS[axis + 1]]
                    renderer.update_scene(data, camera=cameras[axis])
                    _player(renderer.scene, pose, attire, force)
                    frame[r.y : r.y + r.height, r.x : r.x + r.width] = (
                        renderer.render()[:, :, ::-1]
                    )
                    _label(frame, title, r.x + 23, r.y + 41, 0.69, (63, 44, 28))
                _label(frame, f"{tick.source_time_s:.3f} s", 24, 41, 0.7, _WHITE)
                _label(frame, hud[a].status_label, 168, 41, 0.6, _MUTED)
                for k, (name, unit, color) in enumerate(_METRICS):
                    x = 322 + k * ((layout.width - 322) // 4)
                    _label(frame, name, x, 22, 0.51, color)
                    # The readout samples the same instant as the plot dot.
                    value, after = hud[a].values[name], hud[b].values[name]
                    if value is not None and after is not None:
                        value += (after - value) * (u - a)
                    reading = f"{_readout(value)} {unit}"
                    _label(frame, reading, x, 51, 0.76, _WHITE)
                    dot = curves[k][a] + (curves[k][b] - curves[k][a]) * (u - a)
                    cv2.circle(
                        frame, tuple(dot.astype(int)), 6, _WHITE, -1, cv2.LINE_AA
                    )
                writer.write(frame)
        finally:
            writer.release()
        check = cv2.VideoCapture(str(output))
        try:
            count = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            check.release()
        if writer.codec != H264 or count != len(schedule):
            raise RuntimeError("H.264 encoding failed")
        output.replace(target)
