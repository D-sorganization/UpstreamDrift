"""Render the Tiger 2000 aligned broadcast overlay with the corrected facing (#16056).

Replaces the ad-hoc #15837 driver, which was never committed: the camera
azimuth now comes from ``shadow_tracker.tiger_facing`` and is guarded before
anything is drawn, and the output adds the aligned overlay the showcase lacked
(the side-by-side it already shipped is left to ``native_viewer_export``).

Example (repository root on ``PYTHONPATH``, pinned capture on the local host)::

    MUJOCO_GL=glfw PYTHONPATH=.:src python scripts/render_tiger_2000_compare.py \
        --model-dir D:/historical-capture/live-15837-model/tiger_woods \
        --frame D:/historical-capture/receipt-9i7ok4rVkVM-live-20261128/frame-1081080.png \
        --observations D:/historical-capture/receipt-9i7ok4rVkVM-live-20261128/observations.jsonl \
        --output D:/historical-capture/compare-16056
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

#: registration pair: broadcast landmark name, model body-name suffix
PAIRS = (("head", "/Head"), ("pelvis", "LowerTorso"), ("wrist", "RHandStandoff"))
ELEVATION_DEG = -12.0
DISTANCE_M = 3.6


def _observation(observations: Path, frame_id: str) -> dict[str, dict[str, float]]:
    """Pinned detector landmarks for ``frame_id``, or raise if unusable."""
    with observations.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["frame"]["frame_id"] != frame_id:
                continue
            if record["observation"]["status"] != "detected":
                raise ValueError(f"frame {frame_id} was not detected")
            return record["observation"]["landmarks"]
    raise ValueError(f"{observations.name} has no record for frame {frame_id!r}")


def _frame_pixels(
    landmarks: dict[str, dict[str, float]], size: tuple[int, int]
) -> dict[str, tuple[float, float]]:
    """Broadcast pixels for the registration pairs the detector measured.

    The better-visible wrist is used: the occluded lead wrist of a profile-view
    address is not a trustworthy registration point.
    """
    width, height = size
    wrists = max(
        (n for n in ("left_wrist", "right_wrist") if n in landmarks),
        key=lambda n: landmarks[n]["visibility"],
        default="",
    )
    if not wrists or landmarks[wrists]["visibility"] < 0.5:
        raise ValueError("no wrist landmark above 0.5 visibility to register on")

    def pixel(name: str) -> tuple[float, float]:
        return (landmarks[name]["x"] * width, landmarks[name]["y"] * height)

    left, right = landmarks["left_hip"], landmarks["right_hip"]
    return {
        "head": pixel("nose"),
        "pelvis": (
            (left["x"] + right["x"]) / 2.0 * width,
            (left["y"] + right["y"]) / 2.0 * height,
        ),
        "wrist": pixel(wrists),
    }


def _project(
    model: Any,
    data: Any,
    *,
    azimuth: float,
    lookat: tuple[float, float, float],
    size: tuple[int, int],
) -> dict[str, tuple[float, float]]:
    """Render-pixel positions of the model landmarks under the same camera.

    Uses the same :func:`tiger_facing.camera_basis_deg` the free camera was set
    from, so the registration target cannot drift from the rendered pixels.
    """
    from src.shared.python.shadow_tracker.tiger_facing import camera_basis_deg

    right, down, forward = camera_basis_deg(azimuth, ELEVATION_DEG)
    eye = tuple(lookat[i] - DISTANCE_M * forward[i] for i in range(3))
    focal = (size[1] / 2.0) / math.tan(
        math.radians(float(model.vis.global_.fovy)) / 2.0
    )
    names = [model.body(i).name or "" for i in range(model.nbody)]
    out: dict[str, tuple[float, float]] = {}
    for label, suffix in PAIRS:
        index = next(i for i, n in enumerate(names) if n.endswith(suffix))
        offset = [float(data.xpos[index][i]) - eye[i] for i in range(3)]
        depth = sum(forward[i] * offset[i] for i in range(3))
        if depth <= 1e-9:
            raise ValueError(f"landmark {label!r} projects behind the camera")
        out[label] = (
            focal * sum(right[i] * offset[i] for i in range(3)) / depth + size[0] / 2.0,
            focal * sum(down[i] * offset[i] for i in range(3)) / depth + size[1] / 2.0,
        )
    return out


def _model_layer(
    model: Any, data: Any, camera: Any, size: tuple[int, int], *, lift_m: float = 30.0
) -> tuple[np.ndarray, np.ndarray]:
    """RGB of the posed model and its exact silhouette, over a transparent sky.

    The skin is textured, so zeroing ``geom_rgba`` leaves shirt and trousers
    visible. The reference frame is made instead by hiding the static worldbody
    floor and lifting the body chain out of view: what differs is exactly the
    model, and with no floor to receive it the cast shadow cannot leak into the
    broadcast grass either.

    Raises:
        KeyError: the model has no ``TranslationInputZ`` root slide to lift by.
    """
    import mujoco

    address = int(model.joint("TranslationInputZ").qposadr[0])
    model.vis.global_.offwidth, model.vis.global_.offheight = size
    option = mujoco.MjvOption()
    option.flags[mujoco.mjtVisFlag.mjVIS_STATIC] = False
    keep = float(data.qpos[address])
    renderer = mujoco.Renderer(model, size[1], size[0])
    try:
        renderer.update_scene(data, camera=camera, scene_option=option)
        front = renderer.render().copy()
        data.qpos[address] = keep + lift_m
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=camera, scene_option=option)
        sky = renderer.render().copy()
    finally:
        data.qpos[address] = keep
        mujoco.mj_forward(model, data)
        renderer.close()
    mask = np.abs(front.astype(np.int16) - sky.astype(np.int16)).max(axis=2) > 8
    return front, (mask * 255).astype(np.uint8)[:, :, None]


def _facing_block(
    facing_xy: tuple[float, float], *, azimuth: float, source_facing: str
) -> dict[str, Any]:
    """Receipt block naming the chosen azimuth and what a half-turn would show.

    The #15837 showcase driver was never committed, so its azimuth is not
    recoverable as a measurement; recorded instead is the azimuth the broadcast
    requires, and the predicates a half-turn away from it fails.
    """
    from src.shared.python.shadow_tracker import tiger_facing

    reversed_az = (azimuth + 180.0) % 360.0
    return {
        "facing_axis_xy": list(facing_xy),
        "facing_axis_azimuth_deg": tiger_facing.facing_azimuth_deg(facing_xy),
        "source_facing": source_facing,
        "corrected_azimuth_deg": azimuth,
        "corrected_screen_facing": tiger_facing.screen_facing(facing_xy, azimuth),
        "corrected_shows_face": tiger_facing.shows_face(facing_xy, azimuth),
        "reversed_azimuth_deg": reversed_az,
        "reversed_shows_face": tiger_facing.shows_face(facing_xy, reversed_az),
        "one_eighty_error_rejected": not tiger_facing.shows_face(
            facing_xy, reversed_az
        ),
    }


def _alignment_block(fit: Any, *, gate_px: float) -> dict[str, Any]:
    """Receipt block for one registration, gated on a disclosed pixel budget."""
    return {
        "scale": fit.scale,
        "offset_px": [fit.offset_x_px, fit.offset_y_px],
        "residual_px": fit.residual_px,
        "landmark_pairs": fit.pair_count,
        "gate_px": gate_px,
        "aligned": fit.residual_px <= gate_px,
    }


def main(argv: list[str] | None = None) -> int:
    """Write the aligned overlay and a receipt naming the chosen camera."""
    from src.shared.python.shadow_tracker import tiger_compare, tiger_facing

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--frame", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gate-px", type=float, default=40.0)
    args = parser.parse_args(argv)

    import imageio.v3 as iio
    import mujoco

    from scripts.export_player_models import _load_scene, _validated_review_pose

    xml = args.model_dir / "model.xml"
    spec = json.loads((args.model_dir / "model.json").read_text(encoding="utf-8"))
    pose = json.loads((args.model_dir / "review_pose.json").read_text(encoding="utf-8"))
    model, data = _load_scene(
        xml, spec, _validated_review_pose(pose, spec, xml.read_bytes())
    )[:2]

    frame = iio.imread(args.frame)[:, :, :3]
    size = (int(frame.shape[1]), int(frame.shape[0]))
    target = _frame_pixels(_observation(args.observations, args.frame.stem), size)
    source_facing = tiger_facing.source_facing_from_forward_lean(
        target["head"], target["pelvis"]
    )
    facing_xy = tiger_compare.model_facing_xy(model, data)
    azimuth = tiger_facing.facing_camera_azimuth_deg(facing_xy, source_facing)
    tiger_facing.assert_matches_source(facing_xy, azimuth, source_facing)

    pelvis = next(
        i
        for i in range(model.nbody)
        if (model.body(i).name or "").endswith("LowerTorso")
    )
    lookat = (float(data.xpos[pelvis][0]), float(data.xpos[pelvis][1]), 1.05)
    cam = mujoco.MjvCamera()
    cam.type, cam.lookat[:] = mujoco.mjtCamera.mjCAMERA_FREE, lookat
    cam.distance, cam.azimuth, cam.elevation = DISTANCE_M, azimuth, ELEVATION_DEG
    rgb, alpha = _model_layer(model, data, cam, size)
    fit = tiger_compare.fit_similarity(
        _project(model, data, azimuth=azimuth, lookat=lookat, size=size), target
    )

    args.output.mkdir(parents=True, exist_ok=True)
    iio.imwrite(
        args.output / "aligned_overlay.png",
        tiger_compare.compose_aligned_overlay(
            frame, np.concatenate((rgb, alpha), axis=2), fit
        ),
    )
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    receipt = {
        "schema_version": "tiger-2000-compare/1.0.0",
        "issue": 16056,
        "refs_issue": 15837,
        "frame": str(args.frame),
        "frame_sha256": sha(args.frame),
        "model_xml_sha256": sha(xml),
        "review_pose_sha256": sha(args.model_dir / "review_pose.json"),
        "source_facing_evidence": "pinned detector head-versus-pelvis offset",
        "registration_pairs": [label for label, _suffix in PAIRS],
        "facing": _facing_block(
            facing_xy, azimuth=azimuth, source_facing=source_facing
        ),
        "camera": {
            "azimuth_deg": azimuth,
            "elevation_deg": ELEVATION_DEG,
            "distance_m": DISTANCE_M,
            "lookat_m": lookat,
            "fovy_deg": float(model.vis.global_.fovy),
        },
        "alignment": _alignment_block(fit, gate_px=args.gate_px),
        "qualification": "image_observations_only",
        "physical_time_verified": False,
        "timebase": "unverified",
        "mujoco_version": mujoco.__version__,
    }
    (args.output / "receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {k: receipt[k] for k in ("facing", "alignment")}, indent=2, sort_keys=True
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
