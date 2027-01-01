"""Address-only priors for the two-axis hub links in the full-body model."""

from collections.abc import Callable, Mapping

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float64]
COORDINATES = ("LScapInputX", "LScapInputY", "RScapInputX", "RScapInputY")


def angles_deg(
    thorax: Vector, hub: Vector, shoulder: Vector, side: str
) -> tuple[float, float]:
    """Protraction and elevation of hub-to-GH in anterior/left/superior axes."""
    if (
        side not in ("L", "R")
        or thorax.shape != (3, 3)
        or hub.shape != (3,)
        or shoulder.shape != (3,)
        or not np.allclose(thorax.T @ thorax, np.eye(3), atol=1e-7)
        or not np.isclose(np.linalg.det(thorax), 1)
    ):
        raise ValueError("Expected a proper thorax rotation, two points and L or R")
    delta = thorax.T @ (shoulder - hub)
    x, y, z = delta
    lateral = y if side == "L" else -y
    if not np.isfinite(delta).all() or lateral <= 0:
        raise ValueError("Shoulder must lie on the named side of the hub")
    return float(np.degrees(np.arctan2(x, lateral))), float(
        np.degrees(np.arctan2(z, np.hypot(x, y)))
    )


def neutral_response(measure: Callable[[Vector], Vector]) -> Vector:
    """Probe FK in radians. Rows are L protraction, L elevation, R equivalents."""
    step = 1e-5
    if not np.allclose(measure(np.zeros(4)), np.zeros(4), atol=1e-7):
        raise ValueError("Unexpected shoulder neutral")
    return np.column_stack(
        [(measure(d) - measure(-d)) / (2 * step) for d in step * np.eye(4)]
    )


def address_prior(response: Vector) -> dict[str, tuple[float, float]]:
    """Return SolvePoseOptions posture rows only after checking neutral FK.

    PMC9937811 Fig. 4 shows forward clavicle motion with little elevation
    during isolated protraction. The 10 degree excursion from model neutral
    is a fitting assumption, not a measured golf angle. Weight in m²/rad².
    """
    expected = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]])
    if response.shape != (4, 4) or not np.allclose(response, expected, atol=1e-5):
        raise ValueError("Check scapular axes and side mapping before fitting")
    return {
        name: (0.0 if name.endswith("X") else float(np.radians(-10)), 0.0025)
        for name in COORDINATES
    }


def checked_address_prior(
    measure: Callable[[Vector], Vector],
    attachments: Mapping[str, tuple[str, tuple[float, ...]]],
) -> dict[str, tuple[float, float]]:
    """Check fixed marker assignments before probing the model's FK.

    Missing observations are handled separately by the solver mask. A
    missing or contralateral attachment must never be repaired by a prior.
    """
    for side, sign in (("L", 1), ("R", -1)):
        for location in ("Top", "Back"):
            name = f"{side}Shoulder{location}"
            if name not in attachments:
                raise ValueError(f"Missing attachment for {name}")
            body, offset = attachments[name]
            if (
                body != f"{side}Scap"
                or len(offset) != 3
                or not np.isfinite(offset).all()
                or sign * offset[1] <= 0
            ):
                raise ValueError(f"Invalid attachment for {name}")
    return address_prior(neutral_response(measure))
