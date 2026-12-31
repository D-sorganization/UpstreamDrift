"""Render each fitted Necromatcher legend's solved swing on its own model.

Per golfer: five visual-QC keyframe stills (face-on | profile), a contact
sheet, a slow-motion face-on MP4 and a receipt with QC and artifact SHA-256.
The swing is solved from the golfer's profile, not captured; the receipt carries
the profile's evidence tier and sources. A golfer without a profile is refused::

    py -3.12 scripts/render_necromatcher_matched_swing.py --out <dir>

Renders stay out of git (Refs #15837, #16432).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
TOOLS_SRC = REPO / "vendor" / "ud-tools" / "src"
if str(TOOLS_SRC) not in sys.path:
    # Ahead of site-packages: an installed ``shared`` package without sidekick
    # would otherwise be used instead of the pinned Tools tree.
    sys.path.insert(1, str(TOOLS_SRC))

import cv2  # noqa: E402
import mujoco  # noqa: E402

from src.engines.physics_engines.mujoco.python import legend_swing_replay as mj  # noqa: E402
from src.shared.python.motion_matching import golfer_swing_schema as gss  # noqa: E402
from src.shared.python.motion_matching import legend_swing_replay as lsr  # noqa: E402

WIDTH, HEIGHT, BAND = 960, 720, 40
VIEWS = {"face_on": 0.0, "profile": 90.0}
VIDEO_STRIDE, VIDEO_FPS = 4, 30
DISCLOSURE = " ".join((lsr.__doc__ or "").split())


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _caption(img: np.ndarray, text: str) -> np.ndarray:
    band = np.full((BAND, img.shape[1], 3), 20, np.uint8)
    cv2.putText(band, text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235,) * 3, 1)
    return np.vstack([img, band])


def _stage(replay: lsr.LegendSwingReplay) -> Callable[[int, float], np.ndarray]:
    """Offscreen renderer: (frame, azimuth) -> BGR image, camera fixed on address."""
    model = mujoco.MjModel.from_xml_string(replay.model_xml)
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
    data, renderer = mujoco.MjData(model), mujoco.Renderer(model, HEIGHT, WIDTH)
    cam = mujoco.MjvCamera()
    cam.elevation, cam.distance = -8.0, 3.6
    cam.lookat[:] = [*replay.qpos[0][:2], 1.0]

    def frame(i: int, azimuth: float) -> np.ndarray:
        data.qpos[:] = replay.qpos[i]
        mujoco.mj_forward(model, data)
        cam.azimuth = azimuth
        renderer.update_scene(data, camera=cam)
        return renderer.render()[:, :, ::-1].copy()

    return frame


def swing_record(
    profile: gss.GolferSwingProfileV1, replay: lsr.LegendSwingReplay
) -> dict:
    """What backs the swing of ``replay`` and when its keyframes fall."""
    authored = profile.evidence_tier == gss.AUTHORED_ESTIMATE
    return {
        **({"evidence_note": gss.AUTHORED_ESTIMATE_NOTE} if authored else {}),
        "evidence_tier": profile.evidence_tier,
        "sources": list(profile.sources),
        "timing_uncertainty_ms": profile.timing_uncertainty_ms,
        "trajectory_sha256": replay.trajectory_sha256,
        "dt_s": replay.dt_s,
        "keyframes_t_s": {k: i * replay.dt_s for k, i in replay.keyframes.items()},
        "video_slow_motion_factor": VIDEO_FPS * VIDEO_STRIDE * replay.dt_s,
    }


def render_golfer(
    snapshot: gss.SwingProfileSnapshot, replay: lsr.LegendSwingReplay, out: Path
) -> dict:
    """Render and QC the ``replay`` solved from ``snapshot``; return its receipt."""
    profile = snapshot.profile
    golfer = profile.golfer_slug
    if replay.golfer != golfer:
        raise ValueError(f"{replay.golfer!r} replay given for {golfer!r}'s profile")
    frame, files, tiles = _stage(replay), [], []
    for n, key in enumerate(lsr.KEYFRAMES):
        i = replay.keyframes[key]
        still = _caption(
            np.hstack([frame(i, az) for az in VIEWS.values()]),
            f"{golfer} | {key} | t={i * replay.dt_s:.3f} s | "
            f"grip gap {replay.closure_mm[key]:.1f} mm",
        )
        files.append(out / f"{golfer}_{n}_{key}.png")
        cv2.imwrite(str(files[-1]), still)
        tiles.append(cv2.resize(still, (still.shape[1] // 2, still.shape[0] // 2)))
    files.append(out / f"{golfer}_keyframes_contact_sheet.png")
    cv2.imwrite(str(files[-1]), np.vstack(tiles))
    files.append(out / f"{golfer}_matched_swing_face_on.mp4")
    size, fourcc = (WIDTH, HEIGHT + BAND), cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(files[-1]), fourcc, VIDEO_FPS, size)
    for i in range(0, len(replay.qpos), VIDEO_STRIDE):
        text = f"{golfer} t={i * replay.dt_s:.3f} s"
        writer.write(_caption(frame(i, VIEWS["face_on"]), text))
    writer.release()
    return {
        "golfer": golfer,
        "model": ":".join(lsr.LEGEND_MODELS[golfer]),
        "swing_profile_sha256": snapshot.sha256,
        **swing_record(profile, replay),
        "stature_scale": replay.stature_scale,
        "max_grip_gap_mm_all_frames": replay.max_closure_mm_all_frames,
        "automated_qc": replay.keyframe_qc(),
        "artifacts_sha256": {f.name: _sha(f) for f in files},
    }


def main(argv: list[str] | None = None) -> int:
    """Render every requested legend and write the receipt; 0 when QC passes."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--golfer", choices=sorted(lsr.LEGEND_MODELS), action="append")
    args = ap.parse_args(argv)
    try:
        snapshots = [
            gss.load_golfer_swing_snapshot(g) for g in args.golfer or lsr.LEGEND_MODELS
        ]
        replays = [mj.replay_swing_profile(s.profile) for s in snapshots]
    except ValueError as error:  # unfitted, another golfer's, invalid or a miss
        ap.error(str(error))
    args.out.mkdir(parents=True, exist_ok=True)
    golfers = [
        render_golfer(snapshot, replay, args.out)
        for snapshot, replay in zip(snapshots, replays, strict=True)
    ]
    verdict = {g["golfer"]: g["automated_qc"]["passed"] for g in golfers}
    receipt = {
        "record": "Necromatcher matched-swing MuJoCo render (Refs #15837, #16432)",
        "provenance": {
            "python": platform.python_version(),
            "mujoco": mujoco.__version__,
            "source_spec_sha256": _sha(REPO / lsr.SOURCE_SPEC),
        },
        "disclosure": DISCLOSURE,
        "passed": all(verdict.values()),
        "golfers": golfers,
    }
    path = args.out / "necromatcher_matched_swing_receipt.json"
    path.write_text(json.dumps(receipt, indent=1), "utf-8")
    print(json.dumps(verdict))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
