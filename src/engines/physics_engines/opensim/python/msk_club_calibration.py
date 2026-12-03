"""Address calibration of the two-hand club grip on the Rajagopal models (OSV-9).

The captured address pose reaches the musculoskeletal models through the
generated full-body model, which is matched to the same capture (capture A
for the driver, capture B for the 7-iron; ``tests/fixtures/club_face/
address_poses.json``):

1. The generated model's own OpenSim forward kinematics at its address pose
   gives the club pose and body landmarks (hip, knee, ankle, shoulder and
   elbow centres) in the native world (Z up, golfer facing -X, target -Y).
2. The native world maps to the Rajagopal world (Y up, golfer facing +X) by
   :data:`NATIVE_TO_OPENSIM`; the native floor (lowest head-mesh point at
   address, where the sole rests) maps to y = 0.
3. Inverse kinematics over the Rajagopal coordinates (bounded by their
   ranges) puts each hand's :data:`msk_club.HAND_GRIP_POINT_M` on its grip
   point on the shaft (2 mm weight), turns each hand to its specified grip
   rotation (:func:`grip_hand_rotation`, 0.05 rad weight: the shaft diagonal
   across the palm toward the thumb, the trail palm facing the target with
   its fingers wrapping under the shaft and the lead palm facing away from
   it, #12306), keeps the wrists in their physiological deviation range and
   follows the landmarks (4 cm weight), with a weak pull toward the neutral
   pose.
4. Each hand-side grip frame is the club grip frame seen from that hand at
   the solution (within a degree of the specified rotation; the report
   records the residual and the coordinates left at a range bound), so both
   welds are exact at the address pose and the club
   sits exactly where the generated model holds it: with the shared face
   roll the face reproduces the capture's own address face (open or closed,
   #12117), which the tests check by OpenSim FK.

This module needs OpenSim and SciPy; :mod:`msk_club` reads its output.
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.engines.physics_engines.opensim.python import club_visuals, golf_joint_limits
from src.engines.physics_engines.opensim.python import msk_club as mc
from src.shared.python.engine_core.opensim_runtime import import_opensim
from src.shared.python.model_appearance import club_assembly as ca
from src.shared.python.model_appearance import club_face as cf
from src.shared.python.model_appearance.grip_pose import DEFAULT_GRIP_POSE, Hand

logger = logging.getLogger(__name__)

#: Rotation taking native-world vectors (Z up, facing -X, target -Y) to the
#: Rajagopal world (Y up, facing +X, target -Z).
NATIVE_TO_OPENSIM = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
ADDRESS_POSES = mc.REPO_ROOT / "tests" / "fixtures" / "club_face" / "address_poses.json"
#: Generated-model body -> Rajagopal body whose origins are the same joint
#: centre. The generated model's knees and ankles are not followed: its feet
#: are unobserved in the capture and leave the floor (ankles 0.14-0.5 m up,
#: 0.35 m behind the hips at address), so the feet are planted instead.
LANDMARKS = {
    "femur_r": "femur_r",
    "femur_l": "femur_l",
    "RS": "humerus_r",
    "LS": "humerus_l",
    "RE": "ulna_r",
    "LE": "ulna_l",
}
#: Planted feet: ankle centres this far either side of the address hip
#: midpoint along the target line, under the hips, feet flat and square.
STANCE_HALF_WIDTH_M = 0.22
#: Rajagopal foot body origins relative to the ankle centre with the foot
#: flat (x toward the ball, z toward the trail side); y is height above floor.
FOOT_TEMPLATE = {
    "talus": (0.0, 0.080, 0.0),
    "calcn": (-0.044, 0.038, 0.008),
    "toes": (0.118, 0.036, 0.009),
}
FOOT_WEIGHT_M = 0.01
GENERATED_CLUB_BODY = "Clubhead"
GRIP_WEIGHT_M = 0.002
#: Weight (rad) of each hand's orientation toward its specified grip
#: rotation (:func:`grip_hand_rotation`), about 3 deg.
GRIP_ORIENTATION_WEIGHT_RAD = 0.05
LANDMARK_WEIGHT_M = 0.04
NEUTRAL_WEIGHT_RAD = 2.0
#: Rajagopal hand side -> shared grip-pose hand (lead = left, trail = right).
SIDE_HANDS = {"L": Hand.LEAD, "R": Hand.TRAIL}
#: Radial (thumb) axis of each Rajagopal hand frame: -z left, +z right.
RADIAL_AXIS = {"L": np.array([0.0, 0.0, -1.0]), "R": np.array([0.0, 0.0, 1.0])}
#: Distal (fingertip) axis of both Rajagopal hand frames.
DISTAL_AXIS = np.array([0.0, -1.0, 0.0])
#: Direction of the head end of the shaft (club +y) in each hand frame: the
#: radial axis tilted toward the fingers by the shared palm diagonal
#: (``grip_pose.GripPose.palm_diagonal_deg``; no OpenSim-only angle, #11728).
THUMB_AXIS = {
    side: DEFAULT_GRIP_POSE.shaft_direction_in_hand(
        hand, RADIAL_AXIS[side], DISTAL_AXIS
    )
    for side, hand in SIDE_HANDS.items()
}
#: Palm normal in both Rajagopal hand frames: the palmar side, toward which the
#: phalanges curl and on which the pisiform sits (hand meshes, #12306).
PALM_AXIS = np.array([1.0, 0.0, 0.0])
#: Horizontal target direction in the Rajagopal world (native target -Y).
TARGET_DIRECTION = NATIVE_TO_OPENSIM @ np.array([0.0, -1.0, 0.0])
#: Side of the grip each palm faces, from the shared grip pose: the trail palm
#: faces the target, the lead palm faces away from it, so the palms are
#: parallel and opposed.
PALM_FACING = {
    side: DEFAULT_GRIP_POSE.palm_target_sign(hand) for side, hand in SIDE_HANDS.items()
}
#: Static address limits narrower than the golf models' swing ranges: the
#: Rajagopal physiological wrist deviation (the golf models widen it to
#: +/-45 deg for the swing, #10003), so the address pose also loads in the
#: muscle model, which keeps the physiological range.
#: Distance (rad or m) from a range bound below which the report lists a
#: coordinate as sitting at that bound.
BOUND_MARGIN = 0.01
#: The forearm entries are the golf models' own range (no narrower address
#: limit), taken from the one source so the reported bound check follows it
#: (#12315).
ADDRESS_RANGES = {
    "wrist_dev_r": (-0.43633231, 0.61086524),
    "wrist_dev_l": (-0.43633231, 0.61086524),
    "pro_sup_r": golf_joint_limits.GOLF_COORDINATE_RANGES["pro_sup_r"],
    "pro_sup_l": golf_joint_limits.GOLF_COORDINATE_RANGES["pro_sup_l"],
}
_SCALED_WRIST = (
    "the scaled skeleton misses the generated landmarks by 4-7 cm (straight "
    "knees, shorter reach) and reaches the grip only at the physiological "
    "wrist deviation limit; it sat there before #12306 too"
)
#: Recorded reasons, by model, for an address coordinate of
#: :data:`ADDRESS_RANGES` that the calibration leaves at its bound.
ADDRESS_BOUND_REASONS = {
    "golf_humanoid_scaled": {
        "wrist_dev_l": _SCALED_WRIST,
        "wrist_dev_r": _SCALED_WRIST,
    },
}


def grip_hand_rotation(side: str, shaft: Sequence[float] | np.ndarray) -> np.ndarray:
    """Specified ground rotation of hand ``side`` holding a shaft along ``shaft``.

    ``shaft`` points from the grip to the head (club +y). The hand's
    :data:`THUMB_AXIS` lies along the shaft (the shaft diagonal across the
    palm, thumb down the shaft) and its :data:`PALM_AXIS` faces
    :data:`PALM_FACING` times the target direction, projected square to the
    shaft: the trail palm faces the target with its fingers wrapping under the
    shaft, the lead palm faces away from it. Postcondition: a proper rotation
    with ``R @ THUMB_AXIS[side]`` the unit shaft. Raises ``ValueError`` for an
    unknown side, a non-finite or zero shaft, or a shaft along the target line.
    """
    if side not in THUMB_AXIS:
        raise ValueError(f"side must be 'L' or 'R', got {side!r}")
    axis = np.asarray(shaft, dtype=float)
    if axis.shape != (3,) or not np.isfinite(axis).all():
        raise ValueError("shaft must be a finite 3-vector")
    norm = float(np.linalg.norm(axis))
    if norm == 0.0:
        raise ValueError("shaft must be non-zero")
    axis = axis / norm
    palm = PALM_FACING[side] * TARGET_DIRECTION
    palm = palm - (palm @ axis) * axis
    if np.linalg.norm(palm) < 1e-6:
        raise ValueError("shaft is parallel to the target line")
    palm = palm / np.linalg.norm(palm)
    thumb = THUMB_AXIS[side]
    ground = np.column_stack([axis, palm, np.cross(axis, palm)])
    hand = np.column_stack([thumb, PALM_AXIS, np.cross(thumb, PALM_AXIS)])
    return ground @ hand.T


def planted_feet(hips: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Rajagopal foot-body targets under ``hips`` (``femur_r``/``femur_l``)."""
    middle = 0.5 * (np.asarray(hips["femur_r"]) + np.asarray(hips["femur_l"]))
    feet = {}
    for suffix, side in (("r", 1.0), ("l", -1.0)):
        for body, (x, y, z) in FOOT_TEMPLATE.items():
            centre_z = middle[2] + side * STANCE_HALF_WIDTH_M
            feet[f"{body}_{suffix}"] = np.array([middle[0] + x, y, centre_z + side * z])
    return feet


def landmark_weight(body: str) -> float:
    """Residual weight (m) of a landmark target on Rajagopal ``body``."""
    return FOOT_WEIGHT_M if body.split("_")[0] in FOOT_TEMPLATE else LANDMARK_WEIGHT_M


def _osim() -> Any:
    opensim = import_opensim()

    return opensim


def native_to_opensim(transform: np.ndarray, floor_z: float) -> np.ndarray:
    """4x4 native-world pose to the Rajagopal world (floor to y = 0)."""
    mat = np.asarray(transform, dtype=float)
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        raise ValueError("transform must be a finite 4x4 matrix")
    out = np.eye(4)
    out[:3, :3] = NATIVE_TO_OPENSIM @ mat[:3, :3]
    out[:3, 3] = NATIVE_TO_OPENSIM @ (mat[:3, 3] - np.array([0.0, 0.0, floor_z]))
    return out


def opensim_to_native_vector(vector: Sequence[float]) -> np.ndarray:
    """Rajagopal-world direction to the native world (inverse rotation)."""
    return NATIVE_TO_OPENSIM.T @ np.asarray(vector, dtype=float)


class PoseProbe:
    """Set coordinates and read body poses of a loaded OpenSim model (LOD wrapper)."""

    def __init__(self, model_path: Path) -> None:
        osim = _osim()
        club_visuals.register_geometry_path()
        self.model = osim.Model(str(model_path))
        self.state = self.model.initSystem()
        self._coords = self.model.getCoordinateSet()
        self._bodies = self.model.getBodySet()

    def set(self, values: Mapping[str, float]) -> None:
        """Set coordinate values (no constraint projection) and realise positions."""
        for name, value in values.items():
            self._coords.get(name).setValue(self.state, float(value), False)
        self.model.realizePosition(self.state)

    def body(self, name: str) -> np.ndarray:
        """4x4 pose of body ``name`` in ground."""
        return transform_in_ground(self._bodies.get(name), self.state)

    def coordinate_range(self, name: str) -> tuple[float, float]:
        """Return the ``(min, max)`` range of coordinate ``name``."""
        coord = self._coords.get(name)
        return float(coord.getRangeMin()), float(coord.getRangeMax())

    def values(self) -> dict[str, float]:
        """Return every coordinate value in the current state, keyed by name."""
        return {c.getName(): float(c.getValue(self.state)) for c in self._coords}


def transform_in_ground(frame: Any, state: Any) -> np.ndarray:
    """4x4 pose of an OpenSim frame in ground."""
    xform = frame.getTransformInGround(state)
    rot, pos = xform.R(), xform.p()
    out = np.eye(4)
    out[:3, :3] = [[rot.get(i, j) for j in range(3)] for i in range(3)]
    out[:3, 3] = [pos.get(i) for i in range(3)]
    return out


@dataclass(frozen=True)
class AddressTargets:
    """Club pose and landmark positions in the Rajagopal world at address."""

    club_in_ground: np.ndarray
    landmarks: dict[str, np.ndarray]
    floor_native_z: float


class GeneratedSwing:
    """The generated full-body model of ``club``, posed by its own OpenSim FK.

    Gives the club pose and landmarks in the Rajagopal world at any generated
    pose; the floor is fixed at the address pose (lowest head-mesh point).
    """

    def __init__(self, club: str) -> None:
        from src.engines.physics_engines.opensim.python.full_body_osim import (
            ClubVisuals,
            export_full_body_osim,
        )

        spec_bytes = mc.spec_path(club).read_bytes()
        address = json.loads(ADDRESS_POSES.read_text(encoding="utf-8"))["poses"][club]
        self.coordinate_order: list[str] = list(address["coordinate_order"])
        xml, _ = export_full_body_osim(spec_bytes, club=ClubVisuals(""))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "generated.osim"
            path.write_text(xml, encoding="utf-8")
            self._probe = PoseProbe(path)
        assembly = ca.assembly_from_spec(json.loads(spec_bytes))
        if assembly is None:
            raise ValueError(f"{club} spec has no club assembly")
        self._head = ca.assembly_meshes(assembly)["head"].vertices
        self._probe.set(self._pose(address["q_rad"]))
        club_native = self._probe.body(GENERATED_CLUB_BODY)
        head = self._head @ club_native[:3, :3].T + club_native[:3, 3]
        self.floor_native_z = float(head[:, 2].min())
        self._feet = planted_feet(self._landmarks())

    def _landmarks(self) -> dict[str, np.ndarray]:
        floor = self.floor_native_z
        return {
            target: native_to_opensim(self._probe.body(source), floor)[:3, 3]
            for source, target in LANDMARKS.items()
        }

    def _pose(self, row: Sequence[float]) -> dict[str, float]:
        return dict(zip(self.coordinate_order, map(float, row), strict=True))

    def body_origins(
        self, row: Sequence[float], bodies: Sequence[str]
    ) -> dict[str, np.ndarray]:
        """Native-world origins of generated-model ``bodies`` at pose ``row``."""
        self._probe.set(self._pose(row))
        return {name: self._probe.body(name)[:3, 3] for name in bodies}

    def targets(self, row: Sequence[float]) -> AddressTargets:
        """Club pose and landmarks (Rajagopal world) at generated pose ``row``."""
        self._probe.set(self._pose(row))
        floor = self.floor_native_z
        landmarks = {**self._landmarks(), **self._feet}
        club = native_to_opensim(self._probe.body(GENERATED_CLUB_BODY), floor)
        return AddressTargets(club, landmarks, floor)


def generated_address_targets(club: str) -> AddressTargets:
    """Targets from the generated model's OpenSim FK at its address pose."""
    address = json.loads(ADDRESS_POSES.read_text(encoding="utf-8"))["poses"][club]
    return GeneratedSwing(club).targets(address["q_rad"])


def grip_frames(club: mc.MskClub, club_in_ground: np.ndarray) -> dict[str, np.ndarray]:
    """Return the ground-frame grip pose of each hand on ``club``."""
    frames = {}
    for side in mc.HAND_BODIES:
        grip = np.eye(4)
        grip[:3, :3] = club.grip_rotation
        grip[:3, 3] = club.grip_points[side]
        frames[side] = club_in_ground @ grip
    return frames


def _rotation_error(actual: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rotation vector (rad) taking ``target`` to ``actual`` (3x3 rotations)."""
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(target.T @ actual).as_rotvec()


class _Residual:
    """Weighted IK residual over the free coordinates."""

    def __init__(
        self,
        probe: PoseProbe,
        names: list[str],
        targets: AddressTargets,
        grips: dict[str, np.ndarray],
    ) -> None:
        self.probe, self.names, self.targets, self.grips = probe, names, targets, grips
        shaft = targets.club_in_ground[:3, 1]
        self.orientations = {s: grip_hand_rotation(s, shaft) for s in mc.HAND_BODIES}
        self.landmarks = targets.landmarks
        self.rotational = np.array([not n.startswith("pelvis_t") for n in names])

    def __call__(self, q: np.ndarray) -> np.ndarray:
        self.probe.set(dict(zip(self.names, q, strict=True)))
        parts: list[np.ndarray] = []
        for side, hand in mc.HAND_BODIES.items():
            pose = self.probe.body(hand)
            point = pose[:3, :3] @ mc.hand_grip_point(side) + pose[:3, 3]
            parts.append((point - self.grips[side][:3, 3]) / GRIP_WEIGHT_M)
            parts.append(
                _rotation_error(pose[:3, :3], self.orientations[side])
                / GRIP_ORIENTATION_WEIGHT_RAD
            )
        for body, target in self.landmarks.items():
            residual = self.probe.body(body)[:3, 3] - target
            parts.append(residual / landmark_weight(body))
        parts.append(np.asarray(q)[self.rotational] / NEUTRAL_WEIGHT_RAD)
        return np.concatenate(parts)


def free_coordinates(model_xml: mc.Element) -> list[str]:
    """Return unlocked coordinates, excluding the ``_beta`` couplers."""
    return [n for n in mc.unlocked_coordinates(model_xml) if not n.endswith("_beta")]


def _address_range(probe: PoseProbe, name: str) -> tuple[float, float]:
    """``name``'s range in the skeleton, narrowed by :data:`ADDRESS_RANGES`."""
    low, high = probe.coordinate_range(name)
    limit = ADDRESS_RANGES.get(name, (low, high))
    return max(low, limit[0]), min(high, limit[1])


_PELVIS_AXES = {"pelvis_tx": 0, "pelvis_ty": 1, "pelvis_tz": 2}


def initial_guess(
    names: Sequence[str],
    bounds: np.ndarray,
    hips: np.ndarray,
    previous: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Start point of the address IK, inside ``bounds``.

    Zero pose with the pelvis at ``hips``, overridden by ``previous`` (an
    earlier solve of the same model and club) where it names a coordinate. A
    warm start keeps a re-solve after a range change in the basin of the
    accepted pose instead of a far local minimum (#12777). Raises
    ``ValueError`` when ``bounds`` is not one ``(low, high)`` row per name.
    """
    lims = np.asarray(bounds, dtype=float)
    if lims.shape != (len(names), 2):
        raise ValueError(f"bounds must be {(len(names), 2)}, got {lims.shape}")
    q0 = np.zeros(len(names))
    for name, axis in _PELVIS_AXES.items():
        if name in names:
            q0[list(names).index(name)] = hips[axis]
    for i, name in enumerate(names):
        if previous is not None and name in previous:
            q0[i] = float(previous[name])
    return np.clip(q0, lims[:, 0], lims[:, 1])


def solve_address(
    skeleton_path: Path,
    targets: AddressTargets,
    club: mc.MskClub,
    previous: Mapping[str, float] | None = None,
) -> tuple[dict[str, float], dict[str, np.ndarray], dict[str, Any]]:
    """IK of the club-less skeleton; returns ``(q, hand_frames, report)``.

    ``previous`` warm-starts the solve (:func:`initial_guess`).
    """
    from defusedxml import ElementTree as SafeET
    from scipy.optimize import least_squares

    names = free_coordinates(SafeET.parse(str(skeleton_path)).getroot())
    probe = PoseProbe(skeleton_path)
    bounds = np.array([_address_range(probe, n) for n in names])
    grips = grip_frames(club, targets.club_in_ground)
    residual = _Residual(probe, names, targets, grips)
    hips = 0.5 * (targets.landmarks["femur_r"] + targets.landmarks["femur_l"])
    q0 = initial_guess(names, bounds, hips, previous)
    fit = least_squares(
        residual, q0, bounds=(bounds[:, 0], bounds[:, 1]), x_scale="jac", max_nfev=4000
    )
    q = dict(zip(names, (float(v) for v in fit.x), strict=True))
    probe.set(q)
    hand_frames, gaps, turns = {}, {}, {}
    for side, hand in mc.HAND_BODIES.items():
        pose = probe.body(hand)
        hand_frames[side] = np.linalg.inv(pose) @ grips[side]
        point = pose[:3, :3] @ mc.hand_grip_point(side) + pose[:3, 3]
        gaps[side] = float(np.linalg.norm(point - grips[side][:3, 3]))
        error = _rotation_error(pose[:3, :3], residual.orientations[side])
        turns[side] = float(np.degrees(np.linalg.norm(error)))
    landmark_rms = float(
        np.sqrt(
            np.mean(
                [
                    np.sum((probe.body(b)[:3, 3] - t) ** 2)
                    for b, t in targets.landmarks.items()
                ]
            )
        )
    )
    at_bounds = sorted(
        name
        for name, value, (low, high) in zip(names, fit.x, bounds, strict=True)
        if min(value - low, high - value) < BOUND_MARGIN
    )
    report = {
        "status": int(fit.status),
        "coordinates_at_bounds": at_bounds,
        "nfev": int(fit.nfev),
        "hand_grip_point_gap_m": gaps,
        "grip_orientation_error_deg": turns,
        "landmark_rms_m": landmark_rms,
        "floor_native_z_m": targets.floor_native_z,
    }
    return q, hand_frames, report


def skeleton_without_club(model_path: Path, out_dir: Path) -> Path:
    """Write ``model_path`` minus its club to ``out_dir``; returns the new path."""
    from defusedxml import ElementTree as SafeET

    tree = SafeET.parse(str(model_path))
    model = tree.getroot().find("Model")
    if model is None:
        raise ValueError(f"{model_path} has no <Model>")
    mc.strip_club(model)
    out = Path(out_dir) / f"{Path(model_path).stem}_skeleton.osim"
    tree.write(out, encoding="utf-8", xml_declaration=True)
    return out


def calibrate(
    model_path: Path, club: str = "driver", *, warm_start: bool = True
) -> mc.GripCalibration:
    """Grip calibration of the Rajagopal model at ``model_path`` for ``club``.

    With ``warm_start`` the solve starts from the committed calibration of the
    same model and club when there is one.
    """
    shared = mc.load_msk_club(club)
    targets = generated_address_targets(club)
    previous = None
    if warm_start:
        try:
            previous = mc.load_calibration(Path(model_path).stem, club).address_q
        except KeyError:
            previous = None
    with tempfile.TemporaryDirectory() as tmp:
        skeleton = skeleton_without_club(Path(model_path), Path(tmp))
        q, frames, report = solve_address(skeleton, targets, shared, previous)
    return mc.GripCalibration(
        model=Path(model_path).stem,
        club=club,
        hand_frames=frames,
        address_q=q,
        club_in_ground=targets.club_in_ground,
        report=report,
    )


def face_angle_deg(model: Any, state: Any, club: mc.MskClub) -> float:
    """Open-positive face angle of the rendered head by OpenSim FK of ``model``.

    The head mesh normal (shared ``clubface_vector``, rolled like the mesh) is
    carried to ground by the ``Club`` body pose and measured in the native
    world with ``club_face.horizontal_face_angle_deg``.
    """
    body = model.getBodySet().get(mc.CLUB_BODY)
    pose = transform_in_ground(body, state)
    normal = pose[:3, :3] @ ca.clubface_vector(club.assembly)
    return cf.horizontal_face_angle_deg(opensim_to_native_vector(normal))


def main(argv: Sequence[str] | None = None) -> int:
    """Calibrate models and store the result in the committed calibration file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+", type=Path, help="Rajagopal .osim files")
    parser.add_argument("--club", default="driver", choices=("driver", "iron7"))
    parser.add_argument("--out", type=Path, default=mc.CALIBRATION_PATH)
    parser.add_argument(
        "--cold-start", action="store_true", help="ignore the committed calibration"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    for path in args.models:
        calibration = calibrate(path, args.club, warm_start=not args.cold_start)
        mc.store_calibration(calibration, args.out)
        logger.info("%s %s: %s", calibration.model, args.club, calibration.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
