"""Tiger Woods 2000 Track C render with measured facing and aligned overlay (#16056).

Replaces the ad-hoc showcase recipe whose fixed +90 profile azimuth rendered
the MuJoCo golfer 180 degrees reversed against the broadcast source
(9i7ok4rVkVM). Facing is derived from the pinned observations, verified
against the projected model through the renderer's own camera frame, and the
azimuth is flipped when they disagree. Adds the owner-requested overlay: the
projected model skeleton aligned onto each broadcast frame by a measured
similarity fit with reported residuals, alongside side-by-side stills.

Honesty is carried in the receipt: Track C targets are re-derived with a
disclosed 2D proxy mapping and the timebase stays unverified. The five visual-QC
keyframes come from the reviewed held-out annotation frames when that frozen set
covers this capture and from the wrist-height hints otherwise, with the choice
named; the model digest is verified against the fitted review pose and the gate
pin, and the receipt states the sourced 2000 975D against the club carried.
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Final

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import mujoco  # noqa: E402

from src.shared.python.motion_matching import club_models  # noqa: E402
from src.shared.python.shadow_tracker import heldout_phase_annotations as hpa  # noqa: E402
from src.shared.python.shadow_tracker import markerless_scorecard as msc  # noqa: E402
from src.shared.python.shadow_tracker import tiger_broadcast_facing as tbf  # noqa: E402
from src.shared.python.shadow_tracker import tiger_overlay_render as tor  # noqa: E402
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
# The visual QC delivery gate inspects exactly these five swing keyframes.
VISUAL_QC_KEYFRAMES: Final[tuple[str, ...]] = (
    "address",
    "top",
    "early_downswing",
    "impact",
    "follow_through",
)
# Early downswing is taken a quarter of the way from top to impact, the first
# part of the descent rather than the acceleration through the ball.
_EARLY_DOWNSWING_FRACTION: Final[float] = 0.25
#: Which annotated phase supplies each visual-QC keyframe. The gate names early
#: downswing and follow-through; the frozen set uses the fitter vocabulary,
#: where downswing onset and finish are exactly those two frames.
_KEYFRAME_PHASES: Final[dict[str, str]] = {
    "address": "address",
    "top": "top",
    "early_downswing": "downswing",
    "impact": "impact",
    "follow_through": "finish",
}
#: The one held-out blocker that does not void frame placement: it bounds
#: scoring precision, not which frame was labelled (#15837).
_NOISE_BLOCKER: Final[str] = "annotator_noise_floor_unmeasured"
# joint name -> clip limit, in the shipped #15837 delta-from-address order.
# The shoulder-elevation clips track the fitter's widened +/-3.2 bound: a
# driver clip below the bound would silently re-freeze the late-phase arms.
_JOINTS = (
    ("HipInputX", 1.8),
    ("HipInputY", 0.8),
    ("HipInputZ", 0.8),
    ("TorsoInput", 0.8),
    ("SpineInputX", 0.8),
    ("SpineInputY", 0.8),
    ("LSInputY", 3.2),
    ("LEInput", 2.0),
    ("RSInputY", 3.2),
    ("REInput", 2.0),
    ("knee_angle_l", 2.2),
    ("knee_angle_r", 2.2),
    ("hip_flexion_l", 1.5),
    ("hip_flexion_r", 1.5),
    ("ankle_angle_r", 1.0),
)


def load_rows(capture: Path) -> list[dict]:
    """Read the capture's pinned observation records in file order."""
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
    """Majority vote of the landmark facing over detected frames ('left'/'right')."""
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


def _require_ordered(stills: dict[str, int], origin: str) -> dict[str, int]:
    """Guard the five-keyframe contract shared by both placement paths.

    A sheet that repeats a frame certifies the count and not the coverage the
    visual QC gate asks for, so the frames must be distinct and in swing
    order (#16073).
    """
    picked = [stills[name] for name in VISUAL_QC_KEYFRAMES]
    if any(
        later <= earlier for earlier, later in zip(picked, picked[1:], strict=False)
    ):
        raise ValueError(
            f"visual QC needs {len(picked)} distinct keyframes in swing order, "
            f"{origin} gave {picked}"
        )
    return stills


def keyframes_from_annotations(
    rows: list[dict], annotations: hpa.HeldoutPhaseAnnotations
) -> tuple[dict[str, int], str]:
    """Place the five QC keyframes from the frozen held-out set, or decline it.

    ``"auto_derived_hints"`` keeps the honest wrist-height recipe for a clip
    nobody has reviewed yet. A reviewable set citing a frame absent from this
    capture, or resolving out of swing order, raises rather than falling back --
    that would let a stale or foreign set certify the gate, which is what the
    ``frame_sha256`` binding exists to prevent. Onset (min) is taken, so early
    downswing is the first frame labelled downswing.
    """
    if set(annotations.scoreability_blockers()) - {_NOISE_BLOCKER}:
        return derive_phases(rows)[1], "auto_derived_hints"
    by_digest = {
        r["frame"]["frame_sha256"]: i
        for i, r in enumerate(rows)
        if (r.get("frame") or {}).get("frame_sha256")
    }
    stills: dict[str, int] = {}
    for key, phase in _KEYFRAME_PHASES.items():
        hit = []
        for rec in sorted(
            (r for r in annotations.frames if r.phase == phase),
            key=lambda r: r.frame_index,
        ):
            if rec.frame_sha256 not in by_digest:
                raise ValueError(
                    f"held-out annotation for frame {rec.frame_index} cites digest "
                    f"{rec.frame_sha256[:12]}... absent from the capture, so its "
                    "reviewed placement cannot be honoured here"
                )
            hit.append(by_digest[rec.frame_sha256])
        if hit:
            stills[key] = min(hit)
    return _require_ordered(stills, "the held-out annotations"), "heldout_annotations"


def annotation_record(annotations: hpa.HeldoutPhaseAnnotations) -> dict:
    """Receipt metadata naming the set the keyframes came from."""
    return {
        "annotation_set_id": annotations.annotation_set_id,
        "status": annotations.status,
        "content_sha256": annotations.content_sha256,
        "annotator": annotations.annotator,
        "reviewer": annotations.review.reviewer,
        "frames": len(annotations.frames),
        "blockers": sorted(annotations.scoreability_blockers()),
    }


def verify_pinned_model(
    xml_digest: str, review_pose: dict, gate_pins: dict
) -> dict[str, Any]:
    """Bind the unpacked model to the review pose and the governed gate pin.

    The fitted ``review_pose.json`` is only valid on the exact model it was
    fitted to and the scorecard gate pins that digest independently; neither was
    ever checked, so a drifted archive would have rendered and still reported
    pinned provenance it did not have (#15837).
    """
    bound = review_pose.get("target_model_xml_sha256")
    if bound != xml_digest:
        raise ValueError(
            f"review pose is bound to model {str(bound)[:12]}... but the archive "
            f"carries {xml_digest[:12]}...; the fitted motion cannot drive this model"
        )
    pinned = gate_pins.get("model_xml_sha256")
    if pinned != xml_digest:
        raise ValueError(
            f"archive model {xml_digest[:12]}... disagrees with the gate pin "
            f"{str(pinned)[:12]}...; the gate no longer describes this render"
        )
    return {
        "model_xml_sha256": xml_digest,
        "review_pose_bound": True,
        "gate_pin_matched": True,
        "physics_spec_sha256": review_pose.get("target_physics_spec_sha256"),
    }


def club_identity_block(archive_club: dict[str, Any]) -> dict[str, Any]:
    """Report which club the scene carries against the sourced 975D (#16097).

    The overlay is driven by a motion fitted to the pinned archive, so the
    archive's club is what appears on screen; stating it with numbers stops a
    reader taking a 45.5 in graphite-driver silhouette for Tiger's 43.5 in steel
    975D. The flag flips by itself once #16097 item 3 re-pins the archive.
    """
    length, total = archive_club.get("length_m"), archive_club.get("total_mass_kg")
    if not isinstance(length, (int, float)) or not isinstance(total, (int, float)):
        raise ValueError(
            "archive club record needs length_m and total_mass_kg to be compared "
            f"against the sourced 975D, got {sorted(archive_club)}"
        )
    spec = club_models.TIGER_2000_975D_X100
    prov = club_models.TIGER_2000_975D_PROVENANCE
    # 1 mm / 1 g: inside any real club difference, wide enough that float
    # round-tripping through the spec cannot flip the flag.
    applied = (
        abs(length - spec.length_m) <= 1e-3 and abs(total - spec.total_mass_kg) <= 1e-3
    )
    return {
        "sourced_length_m": spec.length_m,
        "sourced_total_mass_kg": spec.total_mass_kg,
        "sourced_shaft": prov["shaft_model"],
        "pinned_length_m": float(length),
        "pinned_total_mass_kg": float(total),
        "length_divergence_m": float(length) - spec.length_m,
        "mass_divergence_kg": float(total) - spec.total_mass_kg,
        "restatement_applied": applied,
        "head_mass_status": prov["head_mass_status"],
        "reason": "archive club is the sourced 975D"
        if applied
        else "the pinned archive still carries the catalogue driver and the fit is "
        "hash-bound to it, so this render does not swap the fitted club: #16097 "
        "item 3 (archive re-pin) stays deferred on the steel shaft-material gap",
    }


def derive_phases(rows: list[dict]) -> tuple[list[str], dict[str, int]]:
    """Auto-derived wrist-height phase hints plus the five visual-QC keyframes.

    Image y grows downward, so top is the smallest wrist-sum y within the
    first 60% of the clip (hands peak twice, top and finish) and impact is
    the largest wrist-sum y after it but before the 80% mark; these remain
    programmatic hints, not reviewed annotations. The still selection is the
    set the visual QC gate inspects, so it must stay five distinct frames in
    swing order -- a sheet that quietly repeats a frame certifies the count
    and not the coverage (#16073 acceptance criteria).
    """
    hands_y = np.array(
        [_lm(r, "left_wrist")[1] + _lm(r, "right_wrist")[1] for r in rows]
    )
    n = len(rows)
    top = int(np.argmin(hands_y[: int(0.6 * n)]))
    impact = top + 3 + int(np.argmax(hands_y[top + 3 : int(0.8 * n)]))
    early = top + max(1, round(_EARLY_DOWNSWING_FRACTION * (impact - top)))
    stills = {
        "address": 0,
        "top": top,
        "early_downswing": early,
        "impact": impact,
        "follow_through": n - 1,
    }
    _require_ordered(stills, "derived")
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
    return phases, stills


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
    """Snapshot MuJoCo's live camera frame into the shared CameraFrame record."""
    pos, fwd, up, right = (np.zeros((3, 1)) for _ in range(4))
    mujoco.mjv_cameraFrame(pos, fwd, up, right, data, cam)
    vec = lambda a: tuple(float(c) for c in a.ravel())  # noqa: E731
    return tbf.CameraFrame(
        position=vec(pos), forward=vec(fwd), up=vec(up), right=vec(right)
    )


def skeleton_world(model, data) -> dict:
    """World positions of the BODIES landmarks plus shoulder/hip midpoints."""

    def pos(name):
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        return data.xpos[b].copy() if b >= 0 else np.full(3, np.nan)

    pts = {k: pos(v) for k, v in BODIES.items()}
    pts["shoulder_mid"] = _mid(pts["left_shoulder"], pts["right_shoulder"])
    pts["hip_mid"] = _mid(pts["left_hip"], pts["right_hip"])
    return pts


def label(text: str, width: int) -> np.ndarray:
    """White-on-black caption band of the given width, for still footers."""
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
    """Per-side (left, right) knee flexion magnitudes and hip->knee angles."""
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


@dataclass(frozen=True)
class Swing:
    """Fitted clip state shared by the render stages."""

    facing: str
    phases: list[str]
    stills: dict[str, int]
    phase_source: str
    annotation: dict[str, Any]
    fids: tuple[Any, ...]
    res: ttf.TigerFitResult
    q_fit: np.ndarray
    knee: tuple[Any, ...]
    hip: tuple[Any, ...]


@dataclass
class Scene:
    """Live MuJoCo model/data/renderer/camera plus the validated pose driver."""

    model: mujoco.MjModel
    data: mujoco.MjData
    renderer: mujoco.Renderer
    cam: mujoco.MjvCamera
    apply_pose: Callable[..., None]
    base_qpos: np.ndarray
    missing: list[str]
    club: dict[str, Any]
    pinned_model: dict[str, Any]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI: capture dir, output dir, pinned model zip and requested azimuth."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--model-zip",
        type=Path,
        default=REPO / "assets/player_models/player-models.zip",
    )
    ap.add_argument(
        "--heldout-annotations",
        type=Path,
        default=hpa.DEFAULT_HELDOUT_PATH,
        help="frozen held-out phase annotation set driving the QC keyframes",
    )
    ap.add_argument("--azimuth", type=float, default=90.0)
    return ap.parse_args(argv)


def fit_swing(rows: list[dict], annotations: hpa.HeldoutPhaseAnnotations) -> Swing:
    """Derive facing, Track C targets, the QC keyframes and the fitted trajectory.

    The per-frame phase labels stay the derived hints: they are solver inputs,
    so swapping them would change the fit the pinned review pose and hashes were
    produced from. Only the still selection moves to the reviewed frames.
    """
    facing = source_facing(rows)
    fs = 1.0 if facing == "right" else -1.0
    tgt, conf = build_targets(rows, facing)
    phases, _ = derive_phases(rows)
    stills, phase_source = keyframes_from_annotations(rows, annotations)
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
    knee, hip = leg_series(rows, fs)
    return Swing(
        facing=facing,
        phases=phases,
        stills=stills,
        phase_source=phase_source,
        annotation=annotation_record(annotations),
        fids=fids,
        res=res,
        q_fit=np.asarray(res.fitted_angles, float),
        knee=knee,
        hip=hip,
    )


def open_scene(tdp: Path, model_zip: Path, azimuth: float) -> Scene:
    """Unpack the pinned model into tdp; build renderer, profile camera, driver.

    The archive digest is verified against the fitted review pose and the gate
    pin before anything renders, and the club the archive carries is reported
    against the sourced 975D (#15837, #16097).
    """
    with zipfile.ZipFile(model_zip) as z:
        raw = z.read(ZIP_ENTRY + "model.xml")
        (tdp / "model.xml").write_bytes(raw)
        review = json.loads(z.read(ZIP_ENTRY + "review_pose.json"))
        archive_spec = json.loads(z.read(ZIP_ENTRY + "model.json"))
    pinned = verify_pinned_model(
        hashlib.sha256(raw).hexdigest(),
        review,
        msc.load_scorecard_gates().pinned_reference,
    )
    club = club_identity_block(archive_spec.get("club") or {})
    model = mujoco.MjModel.from_xml_path(str(tdp / "model.xml"))
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
    data = mujoco.MjData(model)
    apply_pose, base_qpos, missing = pose_driver(model, data, review)
    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    cam = mujoco.MjvCamera()
    cam.type = 0
    cam.azimuth, cam.elevation, cam.distance = azimuth, -12.0, 2.6
    cam.lookat[:] = [float(base_qpos[0]), 0.0, 1.0]
    return Scene(
        model=model,
        data=data,
        renderer=renderer,
        cam=cam,
        apply_pose=apply_pose,
        base_qpos=base_qpos,
        missing=missing,
        club=club,
        pinned_model=pinned,
    )


def pinhole(scene: Scene) -> tbf.PinholeCameraModel:
    """Scene's live camera pose as a pinhole model, via the renderer's frame."""
    return tbf.camera_frame_to_pinhole(
        camera_frame(scene.data, scene.cam),
        camera_id="tiger-2000-profile",
        width_px=WIDTH,
        height_px=HEIGHT,
        fovy_deg=float(scene.model.vis.global_.fovy),
    )


def apply_frame(scene: Scene, swing: Swing, i: int) -> None:
    """Drive the model to fitted frame i with the delta-from-address recipe."""
    scene.apply_pose(i, swing.q_fit, swing.knee, swing.hip)


def apply_facing_gate(scene: Scene, swing: Swing) -> tuple[float, str, dict]:
    """Measure model facing at the requested azimuth; flip 180 degrees if wrong.

    Returns the requested azimuth, the pre-flip model facing witness and the
    ``gate_facing_evidence`` record, which re-measures facing through the
    resolved camera after the flip: a gate that never checks its own output
    certifies intent, not the render (#16073 relay). The camera is left at the
    resolved azimuth so the gate is applied once (#16056).
    """
    apply_frame(scene, swing, 0)
    cam0 = float(scene.cam.azimuth)
    cam_px = pinhole(scene)
    pts0 = skeleton_world(scene.model, scene.data)
    model_facing = tbf.model_facing_from_pixels(
        project_point_to_pixel(tuple(pts0["nose"]), cam_px)[:2],
        project_point_to_pixel(tuple(pts0["hip_mid"]), cam_px)[:2],
    )
    scene.cam.azimuth = tbf.resolve_profile_azimuth(
        scene.cam.azimuth, model_facing, swing.facing
    )
    cam_px1 = pinhole(scene)
    pts1 = skeleton_world(scene.model, scene.data)
    after = tbf.model_facing_from_pixels(
        project_point_to_pixel(tuple(pts1["nose"]), cam_px1)[:2],
        project_point_to_pixel(tuple(pts1["hip_mid"]), cam_px1)[:2],
    )
    evidence = tbf.gate_facing_evidence(
        source_facing=swing.facing,
        model_facing_at_request=model_facing,
        azimuth_requested_deg=cam0,
        azimuth_resolved_deg=float(scene.cam.azimuth),
        model_facing_after_gate=after,
    )
    return cam0, model_facing, evidence


def render_stills(
    scene: Scene,
    swing: Swing,
    rows: list[dict],
    capture: Path,
    out: Path,
    cam0: float,
    model_facing: str,
) -> dict:
    """Write overlay and side-by-side stills per visual-QC keyframe; return fits.

    Each keyframe projects the skeleton through the live camera, aligns it
    onto the broadcast landmarks with a measured similarity fit and reports
    the residuals in the caption and alignment record. Files are named by
    keyframe, not by the auto-derived phase label, so the five frames the
    delivery gate inspects are addressable. The overlay itself is composited
    through the shared mirror-free compositor
    ``tor.composite_aligned_broadcast_overlay`` (#16073 blocker 4).
    """
    align: dict = {}
    for name, i in swing.stills.items():
        apply_frame(scene, swing, i)
        src = cv2.imread(str(capture / rows[i]["image"]))
        scene.renderer.update_scene(scene.data, camera=scene.cam)
        img = scene.renderer.render()[:, :, ::-1].copy()
        cam_px, pts = pinhole(scene), skeleton_world(scene.model, scene.data)
        px = {k: project_point_to_pixel(tuple(v), cam_px) for k, v in pts.items()}
        pairs = [(px[k][:2], tuple(_lm(rows[i], k))) for k in FIT_COLS if px[k][2]]
        sim = tbf.fit_similarity_transform([p for p, _ in pairs], [s for _, s in pairs])
        proj = {
            k: sim.transform.apply([px[k][:2]])[0]
            for k in px
            if not math.isnan(px[k][0])
        }
        overlay = tor.composite_aligned_broadcast_overlay(
            src,
            np.zeros_like(src),
            skeleton_segments=[
                (tuple(proj[a]), tuple(proj[b]))
                for a, b in EDGES
                if a in proj and b in proj
            ],
            config=tor.OverlayBlendConfig(
                skeleton_color_bgr=(255, 255, 0), skeleton_thickness_px=2
            ),
        )
        overlay = tor.composite_aligned_broadcast_overlay(
            overlay,
            np.zeros_like(src),
            skeleton_segments=[(proj[k], proj[k]) for k in FIT_COLS if k in proj],
            config=tor.OverlayBlendConfig(
                skeleton_color_bgr=(0, 255, 255), skeleton_thickness_px=9
            ),
        )
        tag = (
            f"{swing.fids[i]} {name} ({swing.phases[i]}) | aligned overlay | "
            f"facing gate "
            f"{cam0:.0f}->{scene.cam.azimuth:.0f} (model was {model_facing}, "
            f"source {swing.facing}) | residual mean/max "
            f"{sim.mean_residual_px:.1f}/{sim.max_residual_px:.1f} px"
        )
        cv2.imwrite(
            str(out / f"tiger_2000_overlay_{name}.png"),
            np.vstack([overlay, label(tag, WIDTH)]),
        )
        cv2.imwrite(
            str(out / f"tiger_2000_side_by_side_{name}.png"),
            np.vstack([np.hstack([src, img]), label(tag, 2 * WIDTH)]),
        )
        align[name] = {
            "frame_id": swing.fids[i],
            "phase_label": swing.phases[i],
            "scale": sim.transform.scale,
            "tx": sim.transform.tx,
            "ty": sim.transform.ty,
            "mean_residual_px": sim.mean_residual_px,
            "max_residual_px": sim.max_residual_px,
        }
    return align


def build_receipt(
    args: argparse.Namespace,
    swing: Swing,
    scene: Scene,
    cam0: float,
    model_facing: str,
    align: dict,
    evidence: dict,
) -> dict:
    """Receipt: provenance, facing-gate numbers, scorecard and disclosures."""
    card = swing.res.to_scorecard_dict()
    return {
        "provenance": (
            f"UpstreamDrift @ {platform.python_version()} mujoco "
            f"{mujoco.__version__} | capture {args.capture} | "
            f"observations_sha256 "
            f"{hashlib.sha256((args.capture / 'observations.jsonl').read_bytes()).hexdigest()} "
            f"| model {args.model_zip.name}:{ZIP_ENTRY}"
        ),
        "source_facing": swing.facing,
        "visual_qc_keyframes": list(VISUAL_QC_KEYFRAMES),
        "phase_source": swing.phase_source,
        "heldout_annotation_set": swing.annotation,
        "model_facing_at_requested_azimuth": model_facing,
        "azimuth_requested_deg": float(cam0),
        "azimuth_resolved_deg": float(scene.cam.azimuth),
        "facing_evidence": evidence,
        "pinned_model": scene.pinned_model,
        "club": scene.club,
        "unmapped_joints": scene.missing,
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
            "phases": "reviewed held-out annotation frames placed the five QC "
            "keyframes; the per-frame labels handed to the fitter remain the "
            "derived hints so the pinned fit is unchanged"
            if swing.phase_source == "heldout_annotations"
            else "auto-derived hints from wrist height, not reviewed "
            "human annotations; the early-downswing keyframe is the frame a "
            "quarter of the way from top to impact, not a measured transition",
            "timebase": "unverified; image-observations-only qualification",
            "club": "the overlay silhouette is the club the hash-pinned archive "
            "carries, which is not yet the sourced 975D restatement; see the "
            "club block for the measured divergence",
            "overlay": "skeleton aligned by measured similarity fit; residuals "
            "reported per phase, never assumed",
            "facing": "image-horizontal-frame gate evidence re-measured after "
            "the flip; the compositor never mirrors pixels",
        },
    }


def render_session(
    tdp: Path,
    args: argparse.Namespace,
    rows: list[dict],
    annotations: hpa.HeldoutPhaseAnnotations,
) -> None:
    """Facing gate, phase stills, side-by-sides and receipt for one capture."""
    swing = fit_swing(rows, annotations)
    scene = open_scene(tdp, args.model_zip, args.azimuth)
    cam0, model_facing, evidence = apply_facing_gate(scene, swing)
    if not (evidence["gate_consistent"] and evidence["post_gate_verified"]):
        raise RuntimeError(
            f"facing gate failed its own verification: required "
            f"{evidence['required_flip_deg']} deg, applied "
            f"{evidence['applied_flip_deg']} deg, post-gate dot "
            f"{evidence['post_gate_dot']}"
        )
    align = render_stills(
        scene, swing, rows, args.capture, args.out, cam0, model_facing
    )
    receipt = build_receipt(args, swing, scene, cam0, model_facing, align, evidence)
    (args.out / "tiger_2000_facing_overlay_receipt.json").write_text(
        json.dumps(receipt, indent=1), "utf-8"
    )
    card = swing.res.to_scorecard_dict()
    print(
        json.dumps(
            {
                "source_facing": swing.facing,
                "azimuth": [cam0, float(scene.cam.azimuth)],
                "facing_evidence": evidence,
                "rmse": card["mean_2d_reprojection_rmse"],
                "keyframes": sorted(align),
                "phase_source": swing.phase_source,
                "club_restated": scene.club["restatement_applied"],
            },
            indent=1,
        )
    )


def main() -> None:
    """Entry point: load the capture, then render under a temporary model dir."""
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.capture)
    annotations = hpa.load_heldout_annotations(args.heldout_annotations)
    with tempfile.TemporaryDirectory() as td:
        render_session(Path(td), args, rows, annotations)


if __name__ == "__main__":
    main()
