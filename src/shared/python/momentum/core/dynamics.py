"""Build a comparison Swing from a rigid-body dynamics archive (npz mapping).

Command line, writing comparison.json and comparison_b.json (keep real capture
outputs on the local machine):

python -m src.shared.python.momentum.core.dynamics SUBJECT.npz REFERENCE.npz
    --out DIR --subject-height 1.8 --reference-height 1.8
"""

import argparse
import json
import logging
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np

from .compare import EVENTS, BodyScale, Swing, compare, to_wire
from .physics import compute, preset, vec

HANDS = ("lead", "trail")


def _shift(x: np.ndarray) -> np.ndarray:
    return (x * x).sum(-1)[:, None, None] * np.eye(3) - x[:, :, None] * x[:, None, :]


def _bodies(d: Mapping[str, np.ndarray]) -> tuple:
    """Split the hands out of the grip body so they join the arm group."""
    names = [str(v) for v in d["body_names"]]
    m, r, rot, inertia = (
        d[f"body_{k}"].copy() for k in ("mass", "com", "R", "inertia")
    )
    j = names.index("hands_grip")
    first, old = m[j] * r[:, j], r[:, j].copy()
    for side in HANDS:
        mass = float(d[f"{side}_hand_mass"])
        com, own = d[f"{side}_hand_com"], d[f"{side}_hand_inertia"]
        first = first - mass * com
        m[j] -= mass
        inertia[:, j] -= own + mass * _shift(com - old)
        names.append(f"{side}_hand")
        m = np.append(m, mass)
        r = np.concatenate((r, com[:, None]), 1)
        rot = np.concatenate((rot, rot[:, j : j + 1]), 1)
        inertia = np.concatenate((inertia, own[:, None]), 1)
    names[j] = "grip"
    r[:, j] = first / m[j]
    inertia[:, j] -= m[j] * _shift(r[:, j] - old)
    return tuple(names), m, r, rot, inertia


def _event_times(d: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Times of the required events; fractional ``ev_frames`` are interpolated.

    Raises ``ValueError`` if one is missing, non-finite or outside the archive.
    """
    names = (str(v) for v in d["ev_names"])
    frames = dict(zip(names, d["ev_frames"], strict=True))
    last = len(d["t"]) - 1
    for name in EVENTS:
        if name not in frames or not 0 <= frames[name] <= last:
            raise ValueError(
                f"ev_frames needs {name!r} in [0, {last}], got {frames.get(name)}"
            )
    rows = np.arange(len(d["t"]))
    return {k: float(np.interp(frames[k], rows, d["t"])) for k in EVENTS}


def swing_from_dynamics(
    d: Mapping[str, np.ndarray],
    *,
    choice: str = "A",
    height_m: float,
    estimated_body: bool = False,
    timing_sigma_s: float = 0.01,
) -> Swing:
    """Archive keys follow the fit export: body_*, joint_pos, ev_frames, t."""
    names, mass, r, rot, inertia = _bodies(d)
    p = preset(names)
    joints = [str(v) for v in d["joint_names"]]

    def mid(a: str, b: str) -> np.ndarray:
        pos = d["joint_pos"]
        return (pos[:, joints.index(a)] + pos[:, joints.index(b)]) / 2

    upper = p["torso"] + p["arms"] + p["club"]
    cuts = {
        "hands": (p["club"], d["hands_pos"], False),
        "shoulders": (p["arms"] + p["club"], mid("l_shoulder", "r_shoulder"), False),
        "thoracic": (upper, mid("thoracic", "thoracic"), True),
        "hips": (upper + p["hips"], mid("l_hip", "r_hip"), False),
        "ground": (names, d["sys_com"], False),
    }
    visuals = compute(
        d["t"],
        names,
        mass,
        r,
        rot,
        inertia,
        preset(names, choice),
        synthetic=False,
        cuts=cuts,
        trusted=(int(d["first_valid"]), int(d["last_trusted"])),
        external_moment=d["grf_M_com_minus_residual"],
    )
    for frame in visuals.frames:
        if "hips" in frame.interfaces:  # report pelvis on legs
            load = frame.interfaces["hips"]
            frame.interfaces["hips"] = replace(
                load,
                force=vec(-np.array(load.force)),
                moment=vec(-np.array(load.moment)),
            )
    residual = (float(d["fit_residual_rms_N"]), float(d["fit_residual_M_rms_Nm"]))
    return Swing(
        visuals,
        _event_times(d),
        BodyScale(float(mass.sum()), height_m, estimated_body),
        timing_sigma_s,
        {"hips": residual, "ground": residual},
    )


def main(argv: list[str] | None = None) -> None:
    """Write both presets' comparison payloads from two dynamics archives."""
    parser = argparse.ArgumentParser(description="Build two-swing payloads.")
    parser.add_argument("subject", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--subject-height", type=float, required=True)
    parser.add_argument("--reference-height", type=float, required=True)
    parser.add_argument("--subject-body-estimated", action="store_true")
    parser.add_argument("--reference-body-estimated", action="store_true")
    parser.add_argument("--limit", action="append", default=[])
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    with (
        np.load(args.subject, allow_pickle=False) as a,
        np.load(args.reference, allow_pickle=False) as b,
    ):
        for choice, filename in (("A", "comparison"), ("B", "comparison_b")):
            result = compare(
                swing_from_dynamics(
                    dict(a),
                    choice=choice,
                    height_m=args.subject_height,
                    estimated_body=args.subject_body_estimated,
                ),
                swing_from_dynamics(
                    dict(b),
                    choice=choice,
                    height_m=args.reference_height,
                    estimated_body=args.reference_body_estimated,
                ),
                limits=tuple(args.limit),
            )
            path = args.out / f"{filename}.json"
            path.write_text(json.dumps(to_wire(result), allow_nan=False))
            logging.getLogger(__name__).info("wrote %s", path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
