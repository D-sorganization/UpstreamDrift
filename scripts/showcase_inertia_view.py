"""Showcase render option: draw the solids the dynamics use (#18129).

blender -b --factory-startup --python-exit-code 1 -P showcase_inertia_view.py -- \
    --scene SCENE.py --out DIR --inertia-view ghost --view EXPORT_DIR -- SCENE_ARGS

The view is off by default, which renders the scene unchanged. ``solid`` hides the
golfer, ``ghost`` keeps a faint skin. EXPORT_DIR comes from ``inertia_view_export``
with one sample per timeline frame. Every view frame carries the notice.
The render manifest describes only the inertia layer's model. Frame checksums
bind each PNG to this manifest, including when resuming a partial render.
"""

from __future__ import annotations

import argparse
import colorsys
import hashlib
import io
import json
import re
import runpy
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

MODES = ("off", "solid", "ghost")
SKIN = {"off": "unchanged", "solid": "hidden", "ghost": "ghost"}


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """Split our options from the scene's own arguments after ``--``."""
    cut = argv.index("--") if "--" in argv else len(argv)
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inertia-view", choices=MODES, default="off")
    parser.add_argument("--view", type=Path)
    parser.add_argument(
        "--origin",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        help="scene origin in the physics world frame (m)",
    )
    parser.add_argument("--frames", type=int, nargs="*", help="default: all")
    options = parser.parse_args(argv[:cut])
    if options.inertia_view != "off" and options.view is None:
        parser.error("--inertia-view needs --view")
    return options, argv[cut + 1 :]


def visible_layers(mode: str) -> dict[str, Any]:
    """What each mode does to the golfer skin and the inertia solids."""
    if mode not in MODES:
        raise ValueError(f"Unknown inertia view: {mode}")
    return {"skin": SKIN[mode], "solids": mode != "off"}


def ellipsoid_matrix(
    position: np.ndarray, rotation: np.ndarray, semi_axes: np.ndarray
) -> np.ndarray:
    """Transform from the unit sphere to the ellipsoid at its true size."""
    if not np.all(np.asarray(semi_axes) > 0):
        raise ValueError("semi_axes must be positive; draw a flagged marker instead")
    matrix = np.eye(4)
    matrix[:3, :3] = np.asarray(rotation) * np.asarray(semi_axes)
    matrix[:3, 3] = position
    return matrix


def _load_export(view: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Read exactly the bytes pinned by the MuJoCo exporter, before making objects."""
    document = (view / "inertia_view.json").read_bytes()
    poses = (view / "inertia_view.npz").read_bytes()
    view_sha = hashlib.sha256(document).hexdigest()
    npz_sha = hashlib.sha256(poses).hexdigest()
    pins = view / "inertia_view.sha256"
    expected = f"{view_sha}  inertia_view.json\n{npz_sha}  inertia_view.npz\n"
    if not pins.is_file() or pins.read_text("utf-8") != expected:
        raise ValueError(
            "Missing or mismatched inertia export checksums. Export again."
        )
    record = json.loads(document)
    if (
        not re.fullmatch(
            r"bundle:sha256:[a-f0-9]{64}#spec", record.get("spec_path", "")
        )
        or not re.fullmatch(r"[a-f0-9]{64}", record.get("spec_sha256", ""))
        or record.get("engine") != "mujoco"
        or not record.get("engine_version")
        or not record.get("build_settings")
    ):
        raise ValueError("Missing model provenance in inertia export. Export again.")
    record.update(view_sha256=view_sha, npz_sha256=npz_sha)
    with np.load(io.BytesIO(poses), allow_pickle=False) as data:
        if "trunk_motion" in record or "trunk_motion" in data.files:
            motion = record.get("trunk_motion")
            if (
                not isinstance(motion, dict)
                or "trunk_motion" not in data.files
                or data["trunk_motion"].item() != json.dumps(motion, sort_keys=True)
            ):
                raise ValueError("Mismatched trunk motion in inertia export")
        return record, {name: data[name] for name in data.files}


class SolidLayer:
    """The exported solids as Blender objects, coloured by owning body."""

    def __init__(self, scene: dict[str, Any], view: Path, origin: Any) -> None:
        self.document, self.arrays = _load_export(view)
        self.arrays["positions_m"] -= np.asarray(origin)
        ids = [frame["u"] for frame in scene["TLN"]]
        if not np.array_equal(self.arrays["sample_ids"], ids):
            raise ValueError("Export samples do not match the scene timeline")
        bodies = [record["body"] for record in self.document["bodies"]]
        self.objects = []
        for record in self.document["solids"]:
            real = record["semi_axes_m"] is not None and min(record["semi_axes_m"]) > 0
            hue = bodies.index(record["body"]) * 0.618034 % 1.0
            color = colorsys.hsv_to_rgb(hue, 0.88, 0.70) if real else (1.0, 0.0, 0.0)
            self.objects.append((self._object(scene, record, real, color), real))

    @staticmethod
    def _object(scene: dict[str, Any], record: Any, real: bool, color: Any) -> Any:
        """A unit sphere, or a three-axis cross for a solid with no real body."""
        bpy = scene["bpy"]
        if real:
            bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1)
            bpy.ops.object.shade_smooth()
            item = bpy.context.object
        else:
            v = np.kron(np.eye(3), [[1.0], [-1.0]]) * 0.04
            thin = np.concatenate([v + 0.002, v - 0.002])
            faces = [(i, i + 1, i + 7, i + 6) for i in (0, 2, 4)]
            item = scene["mesh"](record["solid"], thin, faces, None, False)
        name = f"inertia_{record['solid']}"
        item.name = name
        item.data.materials.append(scene["simple"](name, color, 0.45))
        return item

    def place(self, index: int) -> None:
        """Move every solid to its exported pose at timeline frame ``index``."""
        from mathutils import Matrix

        for j, (item, real) in enumerate(self.objects):
            size = self.arrays["semi_axes_m"][j] if real else np.ones(3)
            position = self.arrays["positions_m"][index, j]
            turn = self.arrays["rotations"][index, j]
            item.matrix_world = Matrix(ellipsoid_matrix(position, turn, size).tolist())


def ghost_skin(scene: dict[str, Any]) -> None:
    """Give the golfer one faint neutral material seen only at its front surface."""
    material = scene["D"].materials.new("inertia_ghost_skin")
    n = scene["NT"](material)
    clear = n.n("ShaderNodeBsdfTransparent").outputs[0]
    face = n.n("ShaderNodeBsdfDiffuse", {0: (0.55, 0.58, 0.62, 1)}).outputs[0]
    edge = n.n("ShaderNodeLayerWeight", {0: 0.35}).outputs["Facing"]
    weight = n.math("ADD", 0.10, n.math("MULTIPLY", edge, 0.45))
    front = n.math("SUBTRACT", 1.0, n.n("ShaderNodeNewGeometry").outputs["Backfacing"])
    mixed = n.n(
        "ShaderNodeMixShader", {0: n.math("MULTIPLY", weight, front), 1: clear, 2: face}
    )
    n.n("ShaderNodeOutputMaterial", {0: mixed.outputs[0]})
    for item in [entry[0] for entry in scene["SK"]] + scene["GE"]:
        item.data.materials.clear()
        item.data.materials.append(material)
        item.visible_shadow = False
    scene["cy"].transparent_max_bounces = 32


def stamp(settings: Any, document: dict[str, Any]) -> None:
    """Burn the notice into every frame of the view."""
    for name in dir(settings):
        if name.startswith("use_stamp_"):
            setattr(settings, name, name == "use_stamp_note")
    settings.use_stamp = True
    settings.use_stamp_note = True
    settings.stamp_note_text = document["notice"]
    settings.stamp_font_size = 13
    settings.stamp_background = (0, 0, 0, 0.6)


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n"
    ).encode()


def _render_manifest(
    options: argparse.Namespace,
    scene_args: list[str],
    scene: dict[str, Any],
    solids: SolidLayer | None,
) -> str:
    """Pin one render configuration for all panes and frame subsets in this output."""
    settings = scene["sc"].render
    model = None
    if solids is not None:
        keys = (
            "spec_path",
            "spec_sha256",
            "engine",
            "engine_version",
            "build_settings",
            "trajectory_sha256",
            "view_sha256",
            "npz_sha256",
        )
        model = {key: solids.document[key] for key in keys}
        if "trunk_motion" in solids.document:
            model["trunk_motion"] = solids.document["trunk_motion"]
    renderer = {
        "engine": "blender",
        "engine_version": scene["bpy"].app.version_string,
        "build_settings": {
            "engine": settings.engine,
            "samples": scene["cy"].samples if settings.engine == "CYCLES" else None,
            "fps": settings.fps,
            "fps_base": settings.fps_base,
            "resolution_percentage": settings.resolution_percentage,
            "panes": scene["TLJ"]["pane"],
            "image_format": settings.image_settings.file_format,
            "inertia_view": options.inertia_view,
            "origin_m": options.origin if solids is not None else None,
            "scene_sha256": hashlib.sha256(options.scene.read_bytes()).hexdigest(),
            "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "args_sha256": hashlib.sha256(_json_bytes(scene_args)).hexdigest(),
            "timeline_sha256": hashlib.sha256(
                _json_bytes([scene["TLN"], scene["TLJ"]["cam"]])
            ).hexdigest(),
        },
    }
    body = _json_bytes(
        {
            "schema": "showcase-inertia-render/v1",
            "model_scope": "inertia_solids_only" if solids else "unverified_scene",
            "model": model,
            "renderer": renderer,
        }
    )
    out = options.out
    out.mkdir(parents=True, exist_ok=True)
    path = out / "render_manifest.json"
    if path.is_file():
        if path.read_bytes() != body:
            raise ValueError("Render manifest mismatch. Use a fresh output directory.")
    elif any(out.glob("*/*.png")):
        raise ValueError("Frames without a manifest. Use a fresh output directory.")
    else:
        with path.open("xb") as stream:
            stream.write(body)
    return hashlib.sha256(body).hexdigest()


def _render_frame(
    scene: dict[str, Any], path: Path, pane: str, size: Any, manifest_sha: str
) -> None:
    """Only reuse PNGs that still match both their original bytes and this run."""
    receipt = path.with_suffix(".sha256")

    def checksums(image: Path) -> str:
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        return f"{manifest_sha}  render_manifest.json\n{digest}  {pane}/{path.name}\n"

    if path.exists() or receipt.exists():
        if (
            not path.is_file()
            or not receipt.is_file()
            or receipt.read_text("utf-8") != checksums(path)
        ):
            raise ValueError(
                "Unverified or changed frame. Use a fresh output directory."
            )
        return
    scene["camera"](scene["TLJ"]["cam"][pane])
    settings = scene["sc"].render
    settings.resolution_x, settings.resolution_y = size
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        image = Path(staging) / path.name
        settings.filepath = str(image)
        result = scene["bpy"].ops.render.render(write_still=True)
        if "FINISHED" not in result or not image.is_file():
            raise ValueError("Blender did not produce the requested frame")
        with receipt.open("x", encoding="utf-8") as stream:
            stream.write(checksums(image))
        image.replace(path)


def main(argv: list[str]) -> None:
    """Run the scene without its own frames, then render the requested ones."""
    options, scene_args = parse_args(argv)
    layers = visible_layers(options.inertia_view)
    previous_argv = sys.argv
    try:
        sys.argv = [str(options.scene), "--", *scene_args]
        scene = runpy.run_path(str(options.scene))
    finally:
        sys.argv = previous_argv
    settings, solids = scene["sc"].render, None
    if layers["solids"]:
        solids = SolidLayer(scene, options.view, options.origin)
        stamp(settings, solids.document)
    if layers["skin"] == "ghost":
        ghost_skin(scene)
    for item in [entry[0] for entry in scene["SK"]] + scene["GE"]:
        item.hide_render = layers["skin"] == "hidden"
    manifest_sha = _render_manifest(options, scene_args, scene, solids)
    for i in options.frames or range(len(scene["TLN"])):
        frame = scene["TLN"][i]
        scene["golfer"](frame["u"])
        scene["BO"].location = frame["ball"]
        if solids is not None:
            solids.place(i)
        for pane, size in scene["TLJ"]["pane"].items():
            path = options.out / pane / f"{i:05d}.png"
            _render_frame(scene, path, pane, size, manifest_sha)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1 :])
