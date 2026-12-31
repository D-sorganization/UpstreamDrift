"""Sample the rigid mount once on each flexible shaft tip pose."""

from dataclasses import dataclass

import numpy as np

from src.shared.python.club_data.address import Address, Vector


def _fixed(array: np.ndarray) -> np.ndarray:
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite head sample")
    return np.frombuffer(array.astype(float).tobytes(), dtype=float).reshape(
        array.shape
    )


@dataclass(frozen=True, slots=True, eq=False)
class SampledHeadPose:
    """One native-to-world transform and landmarks in metres."""

    rotation: np.ndarray
    origin_m: np.ndarray
    face: np.ndarray
    center_m: np.ndarray
    cg_m: np.ndarray
    toe_local_m: np.ndarray
    toe_m: np.ndarray
    tip_to_cg_m: np.ndarray

    @classmethod
    def compose(
        cls,
        mount: Address,
        shaft: np.ndarray,
        tip: Vector,
        center: Vector,
        cg: Vector,
        half_width_m: float,
    ) -> "SampledHeadPose":
        """Use the solver's terminal rotation including bend, droop and twist."""
        if np.shape(tip) != (3,) or not np.isfinite(half_width_m) or half_width_m <= 0:
            raise ValueError("Expected a shaft tip and positive half-width")
        r = shaft @ np.asarray(mount.shaft_to_head).T
        if (
            r.shape != (3, 3)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-10, rtol=0)
            or np.linalg.det(r) < 0
        ):
            raise ValueError("Expected a proper shaft rotation")
        face = np.asarray(mount.face_frame)
        origin = tip - r @ mount.tip_m
        toe = center - half_width_m * face[:, 1]
        return cls(
            _fixed(r),
            _fixed(origin),
            _fixed(r @ face),
            _fixed(origin + r @ center),
            _fixed(origin + r @ cg),
            _fixed(toe),
            _fixed(origin + r @ toe),
            _fixed(r @ np.subtract(cg, mount.tip_m)),
        )
