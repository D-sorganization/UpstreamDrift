"""Tiger Woods 2000 Track C render with measured facing and aligned overlay (#16056).

Replaces the ad-hoc showcase recipe whose fixed +90 profile azimuth rendered
the MuJoCo golfer 180 degrees reversed against the broadcast source
(9i7ok4rVkVM). Facing is derived from the pinned observations, verified
against the projected model through the renderer's own camera frame, and the
azimuth is flipped when they disagree. Adds the owner-requested overlay: the
projected model skeleton aligned onto each broadcast frame by a measured
similarity fit with reported residuals, alongside side-by-side stills.

Honesty is carried in the receipt: Track C targets are re-derived here with
a disclosed 2D proxy mapping, phase labels are auto-derived hints rather
than reviewed annotations, and the timebase stays unverified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import mujoco  # noqa: E402

from src.shared.python.shadow_tracker import tiger_broadcast_facing as tbf  # noqa: E402
from src.shared.python.shadow_tracker import tiger_trajectory_fitter as ttf  # noqa: E402
from src.shared.python.shadow_tracker.projection import (  # noqa: E402
    project_point_to_pixel,
)

ZIP_ENTRY = "sized/tiger_woods/"
WIDTH, HEIGHT = 1280, 720
KIN = "solid_reference:GolfSwing3D_Kinetic/"
BODIES = {
    "nose": "GolfSwing3D_Kinetic/Head",
    "left_shoulder": KIN + "HubtoLS",
    "right_shoulder": KIN + "HubtoRS",
    "left_elbow": KIN + "Left Elbow Joint/Spherical Solid",
    "right_elbow": KIN + "Right Elbow Joint/Spherical Solid1",
    "left_wrist": KIN + "Left Forearm/LLowerForearm",
    "right_wrist": KIN + "Right Forearm/RLowerForearm",
    "left_hip": "femur_l",
    "right_hip": "femur_r",
    "left_ankle": "talus_l",
    "right_ankle": "talus_r",
    "clubhead": KIN + "Club/Clubface Vector/Shaft Link 3",
}
FIT_COLS = ("nose",) + tuple(
    f"{s}_{p}" for s in ("left", "right") for p in ("shoulder", "wrist", "hip", "ankle")
)
EDGES = [
    ("nose", "shoulder_mid"),
    ("shoulder_mid", "hip_mid"),
    ("left_wrist", "right_wrist"),
    ("right_wrist", "clubhead"),
    ("left_shoulder", "right_shoulder"),
] + [
    (f"{s}_{a}", f"{s}_{b}")
    for s in ("left", "right")
    for a, b in (("shoulder", "elbow"), ("elbow", "wrist"), ("hip", "ankle"))
]
# joint name -> clip limit, in the shipped #15837 delta-from-address order
_JOINTS = (
    ("HipInputX", 1.8),
    ("HipInputY", 0.8),
    ("HipInputZ", 0.8),
    ("TorsoInput", 0.8),
    ("SpineInputX", 0.8),
    ("SpineInputY", 0.8),
    ("LSInputY", 2.2),
    ("LEInput", 2.0),
    ("RSInputY", 2.2),
    ("REInput", 2.0),
    ("knee_angle_l", 2.2),
    ("knee_angle_r", 2.2),
    ("hip_flexion_l", 1.5),
    ("hip_flexion_r", 1.5),
    ("ankle_angle_r", 1.0),
)


def load_rows(capture: Path) -> list[dict]:
    lines = (capture / "observations.jsonl").read_text("utf-8").splitlines()
    return [json.loads(ln) for ln in lines if ln.strip()]


def _lm(row: dict, key: str) -> np.ndarray:
    p = row["observation"]["landmarks"][key]
    return np.array([p["x"] * WIDTH, p["y"] * HEIGHT], dtype=float)


def _mid(a, b):
    return 0.5 * (np.asarray(a) + np.asarray(b))


def _angle_at(a, b, c, fs: float) -> float:
    v1, v2 = np.asarray(a) - np.asarray(b), np.asarray(c) - np.asarray(b)
    return fs * math.atan2(v1[0] * v2[1] - v1[1] * v2[0], float(v1 @ v2))


def _seg_from_down(a, b) -> float:
    v = np.asarray(b) - np.asarray(a)
    return math.atan2(v[0], v[1])


def source_facing(rows: list[dict]) -> str:
    votes = [
        tbf.source_facing_from_landmarks(r["observation"]["landmarks"])
        for r in rows
        if r["observation"].get("status") == "detected"
    ]
    return max(("left", "right"), key=votes.count)


def build_targets(rows: list[dict], facing: str) -> tuple[np.ndarray, np.ndarray]:
    """12-column Track C targets from 2D landmarks (disclosed proxy mapping).

    Lateral lean and axial rotation are not observable in this near-profile
    view and stay zero. The coupled shoulder-mid -> wrist-mid elevation and
    the elbow sign were validated against the broadcast frames at address,
    top, impact and finish (#16056): they keep the club up at top of
    backswing and the clubhead at the ball at impact.
    """
    fs = 1.0 if facing == "right" else -1.0
    spine = [
        _mid(_lm(r, "left_shoulder"), _lm(r, "right_shoulder"))
        - _mid(_lm(r, "left_hip"), _lm(r, "right_hip"))
        for r in rows
    ]
    scale = 0.55 / max(float(np.median([math.hypot(*v) for v in spine])), 1e-6)
    tgt = np.zeros((len(rows), 12))
    a0, r0 = _lm(rows[0], "left_ankle"), _lm(rows[0], "right_ankle")
    for i, r in enumerate(rows):
        tgt[i, 0] = math.atan2(spine[i][0] * fs, -spine[i][1])
        arm = _lm(r, "left_wrist") + _lm(r, "right_wrist")
        arm -= _lm(r, "left_shoulder") + _lm(r, "right_shoulder")
        tgt[i, 3] = tgt[i, 5] = math.atan2(arm[0] * fs, arm[1])
        for side, s in ((3, "left"), (5, "right")):
            tgt[i, side + 1] = _angle_at(
                _lm(r, f"{s}_shoulder"), _lm(r, f"{s}_elbow"), _lm(r, f"{s}_wrist"), fs
            )
        la, ra = _lm(r, "left_ankle"), _lm(r, "right_ankle")
        tgt[i, 7], tgt[i, 8] = (la[0] - a0[0]) * fs * scale, (a0[1] - la[1]) * scale
        tgt[i, 9], tgt[i, 10] = (ra[0] - r0[0]) * fs * scale, (r0[1] - ra[1]) * scale
        tgt[i, 11] = max(0.0, tgt[i, 10])
    conf = np.array([r["observation"].get("confidence", 0.0) for r in rows], float)
    return tgt, conf


def derive_phases(rows: list[dict]) -> tuple[list[str], dict[str, int]]:
    """Auto-derived wrist-height phase hints plus representative still frames.

    Image y grows downward, so top is the smallest wrist-sum y within the
    first 60% of the clip (hands peak twice, top and finish) and impact is
    the largest wrist-sum y after it but before the 80% mark; these remain
    programmatic hints, not reviewed annotations.
    """
    hands_y = np.array(
        [_lm(r, "left_wrist")[1] + _lm(r, "right_wrist")[1] for r in rows]
    )
    n = len(rows)
    top = int(np.argmin(hands_y[: int(0.6 * n)]))
    impact = top + 3 + int(np.argmax(hands_y[top + 3 : int(0.8 * n)]))
    phases = [
        "top"
        if i == top
        else "impact"
        if i == impact
        else "address"
        if i < 0.15 * top
        else "backswing"
        if i < top
        else "downswing"
        if i < impact
        else "finish"
        for i in range(n)
    ]
    return phases, {"address": 0, "top": top, "impact": impact, "finish": n - 1}


def pose_driver(model, data, review: dict):
    """Delta-from-address driving, per the validated #15837 recipe."""
    base = np.zeros(model.nq)
    for name, val in zip(review["coordinate_order"], review["q"], strict=True):
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if j >= 0:
            base[int(model.jnt_qposadr[j])] = float(val)
    adr = {}
    for name, _lim in _JOINTS:
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        adr[name] = int(model.jnt_qposadr[j]) if j >= 0 else None
    missing = [k for k, v in adr.items() if v is None]

    def apply(i, q_fit, knee, hip, addr_i=0):
        data.qpos[:] = base
        dq = q_fit[i] - q_fit[addr_i]
        lum, thor = (
            dq[:3] * np.array(ttf.BRUNO_LUMBAR),
            dq[:3] * np.array(ttf.BRUNO_THORACIC),
        )
        vals = (
            lum[0],
            lum[1],
            lum[2],
            thor[1],
            thor[2],
            thor[0],
            dq[3],
            dq[4],
            dq[5],
            dq[6],
            knee[0][i] - knee[0][addr_i],
            knee[1][i] - knee[1][addr_i],
            hip[0][i] - hip[0][addr_i],
            hip[1][i] - hip[1][addr_i],
            (q_fit[i, 11] - q_fit[addr_i, 11]) / 0.05,
        )
        for (name, lim), value in zip(_JOINTS, vals, strict=True):
            if adr[name] is not None:
                data.qpos[adr[name]] += float(np.clip(value, -lim, lim))
        mujoco.mj_forward(model, data)

    return apply, base, missing


def camera_frame(data, cam) -> tbf.CameraFrame:
    pos, fwd, up, right = (np.zeros((3, 1)) for _ in range(4))
    mujoco.mjv_cameraFrame(pos, fwd, up, right, data, cam)
    vec = lambda a: tuple(float(c) for c in a.ravel())  # noqa: E731
    return tbf.CameraFrame(
        position=vec(pos), forward=vec(fwd), up=vec(up), right=vec(right)
    )


def skeleton_world(model, data) -> dict:
    def pos(name):
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        return data.xpos[b].copy() if b >= 0 else np.full(3, np.nan)

    pts = {k: pos(v) for k, v in BODIES.items()}
    pts["shoulder_mid"] = _mid(pts["left_shoulder"], pts["right_shoulder"])
    pts["hip_mid"] = _mid(pts["left_hip"], pts["right_hip"])
    return pts


def label(text: str, width: int) -> np.ndarray:
    band = np.zeros((30, width, 3), np.uint8)
    cv2.putText(
        band,
        text,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return band


def leg_series(rows: list[dict], fs: float) -> tuple:
    knees, hips = [], []
    for s in ("left", "right"):
        knees.append(
            np.array(
                [
                    abs(
                        _angle_at(
                            _lm(r, f"{s}_hip"),
                            _lm(r, f"{s}_knee"),
                            _lm(r, f"{s}_ankle"),
                            fs,
                        )
                    )
                    for r in rows
                ]
            )
        )
        hips.append(
            np.array(
                [_seg_from_down(_lm(r, f"{s}_hip"), _lm(r, f"{s}_knee")) for r in rows]
            )
        )
    return tuple(knees), tuple(hips)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--model-zip",
        type=Path,
        default=REPO / "assets/player_models/player-models.zip",
    )
    ap.add_argument("--azimuth", type=float, default=90.0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.capture)
    facing = source_facing(rows)
    fs = 1.0 if facing == "right" else -1.0
    tgt, conf = build_targets(rows, facing)
    phases, stills = derive_phases(rows)
    fids = tuple(r["frame"]["frame_id"] for r in rows)
    res = ttf.fit_tiger_trajectory(
        ttf.FitterObservationInput(
            "A_only",
            fids,
            tuple(phases),
            tuple(tuple(float(v) for v in row) for row in tgt),
            tuple(float(c) for c in conf),
        )
    )
    q_fit = np.asarray(res.fitted_angles, float)
    knee, hip = leg_series(rows, fs)

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        with zipfile.ZipFile(args.model_zip) as z:
            (tdp / "model.xml").write_bytes(z.read(ZIP_ENTRY + "model.xml"))
            review = json.loads(z.read(ZIP_ENTRY + "review_pose.json"))
        model = mujoco.MjModel.from_xml_path(str(tdp / "model.xml"))
        model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
        data = mujoco.MjData(model)
        apply_pose, base_qpos, missing = pose_driver(model, data, review)
        renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
        cam = mujoco.MjvCamera()
        cam.type = 0
        cam.azimuth, cam.elevation, cam.distance = args.azimuth, -12.0, 2.6
        cam.lookat[:] = [float(base_qpos[0]), 0.0, 1.0]

        def pinhole() -> tbf.PinholeCameraModel:
            return tbf.camera_frame_to_pinhole(
                camera_frame(data, cam),
                camera_id="tiger-2000-profile",
                width_px=WIDTH,
                height_px=HEIGHT,
                fovy_deg=float(model.vis.global_.fovy),
            )

        def pose(i: int) -> None:
            apply_pose(i, q_fit, knee, hip)

        # Facing gate: measure the model under the requested camera, flip 180
        # degrees when it disagrees with the source; keep the resolved azimuth.
        pose(0)
        cam0, pts0, cam_px = cam.azimuth, skeleton_world(model, data), pinhole()
        model_facing = tbf.model_facing_from_pixels(
            project_point_to_pixel(tuple(pts0["nose"]), cam_px)[:2],
            project_point_to_pixel(tuple(pts0["hip_mid"]), cam_px)[:2],
        )
        cam.azimuth = tbf.resolve_profile_azimuth(cam.azimuth, model_facing, facing)

        align = {}
        for i in stills.values():
            pose(i)
            src = cv2.imread(str(args.capture / rows[i]["image"]))
            renderer.update_scene(data, camera=cam)
            img = renderer.render()[:, :, ::-1].copy()
            cam_px, pts = pinhole(), skeleton_world(model, data)
            px = {k: project_point_to_pixel(tuple(v), cam_px) for k, v in pts.items()}
            pairs = [(px[k][:2], tuple(_lm(rows[i], k))) for k in FIT_COLS if px[k][2]]
            fit = tbf.fit_similarity_transform(
                [p for p, _ in pairs], [s for _, s in pairs]
            )
            proj = {
                k: fit.transform.apply([px[k][:2]])[0]
                for k in px
                if not math.isnan(px[k][0])
            }
            overlay = src.copy()
            for a, b in EDGES:
                if a in proj and b in proj:
                    cv2.line(
                        overlay,
                        tuple(map(int, proj[a])),
                        tuple(map(int, proj[b])),
                        (255, 255, 0),
                        2,
                    )
            for k in FIT_COLS:
                if k in proj:
                    cv2.circle(overlay, tuple(map(int, proj[k])), 4, (0, 255, 255), -1)
            tag = (
                f"{fids[i]} {phases[i]} | aligned overlay | facing gate "
                f"{cam0:.0f}->{cam.azimuth:.0f} (model was {model_facing}, "
                f"source {facing}) | residual mean/max "
                f"{fit.mean_residual_px:.1f}/{fit.max_residual_px:.1f} px"
            )
            cv2.imwrite(
                str(args.out / f"tiger_2000_overlay_{phases[i]}.png"),
                np.vstack([overlay, label(tag, WIDTH)]),
            )
            cv2.imwrite(
                str(args.out / f"tiger_2000_side_by_side_{phases[i]}.png"),
                np.vstack([np.hstack([src, img]), label(tag, 2 * WIDTH)]),
            )
            align[phases[i]] = {
                "frame_id": fids[i],
                "scale": fit.transform.scale,
                "tx": fit.transform.tx,
                "ty": fit.transform.ty,
                "mean_residual_px": fit.mean_residual_px,
                "max_residual_px": fit.max_residual_px,
            }
        card = res.to_scorecard_dict()
        receipt = {
            "provenance": (
                f"UpstreamDrift @ {platform.python_version()} mujoco "
                f"{mujoco.__version__} | capture {args.capture} | "
                f"observations_sha256 "
                f"{hashlib.sha256((args.capture / 'observations.jsonl').read_bytes()).hexdigest()} "
                f"| model {args.model_zip.name}:{ZIP_ENTRY}"
            ),
            "source_facing": facing,
            "model_facing_at_requested_azimuth": model_facing,
            "azimuth_requested_deg": float(cam0),
            "azimuth_resolved_deg": float(cam.azimuth),
            "unmapped_joints": missing,
            "fit": {
                k: card.get(k)
                for k in (
                    "mode",
                    "claim_label",
                    "mean_2d_reprojection_rmse",
                    "config_sha256",
                    "scorecard_sha256",
                    "timebase",
                    "qualification",
                )
            },
            "overlay_alignment": align,
            "disclosures": {
                "targets": "12-column Track C targets re-derived from pinned 2D "
                "landmarks with a disclosed 0.55 m hip->shoulder proxy scale and "
                "zero lateral/axial (unobservable in this near-profile view); not "
                "byte-identical to the deleted lane derivation",
                "phases": "auto-derived hints from wrist height, not reviewed "
                "human annotations",
                "timebase": "unverified; image-observations-only qualification",
                "overlay": "skeleton aligned by measured similarity fit; residuals "
                "reported per phase, never assumed",
            },
        }
        (args.out / "tiger_2000_facing_overlay_receipt.json").write_text(
            json.dumps(receipt, indent=1), "utf-8"
        )
        print(
            json.dumps(
                {
                    "source_facing": facing,
                    "azimuth": [float(cam0), float(cam.azimuth)],
                    "rmse": card["mean_2d_reprojection_rmse"],
                    "phases": sorted(align),
                },
                indent=1,
            )
        )


if __name__ == "__main__":
    main()
