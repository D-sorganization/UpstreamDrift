"""Video 09 registration in course coordinates (metres), before camera projection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from src.shared.python.club_fitting.record_comparison import FlexComparison


_MESHES = (
    "0_grip",
    "0_shaft",
    "7_shaft_link0",
    "8_shaft_link1",
    "9_shaft_link2",
    "10_shaft_link3",
)


def rendered_mesh(
    directory: Path, name: str, rotation: np.ndarray, origin: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return pose samples and one visual mesh's course-frame vertices per pose."""
    geoms = json.loads((directory / "static_fitting.json").read_text(encoding="utf-8"))[
        "geoms"
    ]
    names = [g["name"] for g in geoms]
    j = names.index(f"visual_vmesh_{name}")  # ValueError if the mesh is absent
    vertices = np.asarray(geoms[j]["verts"], dtype=float)
    with np.load(directory / "mesh_fitting.npz") as mesh:
        us, positions, rotations = mesh["us"], mesh["X"], mesh["R"]
    world = positions[:, j, None, :] + vertices @ rotations[:, j].reshape(
        -1, 3, 3
    ).transpose(0, 2, 1)
    return us, (world - origin) @ rotation.T


def rendered_chains(
    directory: Path, rotation: np.ndarray, origin: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Recover the Blender butt, four hinges and shaft/head seam at each pose."""
    geoms = json.loads((directory / "static_fitting.json").read_text(encoding="utf-8"))[
        "geoms"
    ]
    indices = {g["name"]: i for i, g in enumerate(geoms)}
    with np.load(directory / "mesh_fitting.npz") as mesh:
        us, positions, rotations = mesh["us"], mesh["X"], mesh["R"]
    segments: list[np.ndarray] = []
    for name in _MESHES:
        j = indices[f"visual_vmesh_{name}"]
        v = np.asarray(geoms[j]["verts"], dtype=float)
        # MuJoCo principal-axis meshes have asymmetric tapers. Use cap
        # centroids, not the geom position or half the bounding box.
        z = v[:, 2]
        caps = []
        for end in (z.min(), z.max()):
            ring = v[np.abs(z - end) < 1e-5]
            if len(ring) < 3:
                raise ValueError("expected a capped shaft mesh")
            caps.append(ring.mean(axis=0))
        world = positions[:, j, None, :] + np.asarray(caps) @ rotations[:, j].reshape(
            -1, 3, 3
        ).transpose(0, 2, 1)
        segment = (world - origin) @ rotation.T
        if segments:
            gap = np.linalg.norm(segment - segments[-1][:, 1:2], axis=-1)
            if gap[0, 1] < gap[0, 0]:
                segment = segment[:, ::-1]
                gap = gap[:, ::-1]
            if not np.all(gap[:, 0] < 1e-5):
                raise ValueError("disconnected rendered shaft")
        segments.append(segment)
    # The grip and rigid extension are one straight element.
    return us, np.stack([segments[0][:, 0], *(s[:, 1] for s in segments[1:])], axis=1)


def register_curves(rendered: np.ndarray, curves: np.ndarray) -> np.ndarray:
    """Register four physical curves and a rigid reference to the Senior mesh.

    Keep each flex's displacement relative to Senior at every hinge. Intersect
    the last link with the rendered hosel plane instead of drawing through the head.
    """
    if rendered.shape != (6, 3) or curves.shape != (5, 6, 3):
        raise ValueError("expected six stations for four flexes and rigid reference")
    if not np.isfinite(rendered).all() or not np.isfinite(curves).all():
        raise ValueError("nonfinite shaft coordinates")
    if not np.allclose(curves[:, :2], curves[3, :2], rtol=0, atol=1e-7):
        raise ValueError("inconsistent prescribed grip")
    delta = curves - curves[3]
    result = rendered + delta
    result[:, :2] = rendered[:2]
    normal = rendered[-1] - rendered[-2]
    length = np.linalg.norm(normal)
    if length < 1e-6:
        raise ValueError("missing rendered hosel")
    normal /= length
    # Correct the common pose error of the ODE terminal link before clipping.
    links = curves[:, -1] - curves[:, -2]
    lengths = np.linalg.norm(links, axis=1)
    if np.any(lengths < length):
        raise ValueError("terminal link shorter than visible shaft")
    directions = links / lengths[:, None]
    directions += normal - directions[3]
    depth = directions @ normal
    if np.any(depth <= 0):
        raise ValueError("terminal link points away from head")
    distance = ((rendered[-1] - result[:, -2]) @ normal) / depth
    if np.any(distance < 0) or np.any(distance > lengths):
        raise ValueError("head plane outside terminal link")
    result[:, -1] = result[:, -2] + distance[:, None] * directions
    if not np.allclose(result[3], rendered, atol=1e-9, rtol=0):
        raise ArithmeticError("Senior curve lost mesh registration")
    return result


def load_video09_records(path: Path) -> FlexComparison:
    """Load an ordered v2 JSON array paired with the saved curve series."""
    from src.shared.python.club_fitting.record_comparison import FlexComparison
    from src.shared.python.club_fitting.replay_sweep import ShaftFitRecord

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not all(
        isinstance(r, dict) and r.get("schema_version") == 2 for r in raw
    ):
        raise ValueError("Expected an array of v2 shaft fit records")
    return FlexComparison.from_records([ShaftFitRecord.from_dict(r) for r in raw])


def register_recorded_curves(
    comparison: FlexComparison,
    rendered: np.ndarray,
    curves: np.ndarray,
    rigid: np.ndarray,
) -> np.ndarray:
    """Register saved curves, which are unnamed and in the Video 09 legend order.

    Records must be in that same order; any other order would mislabel curves.
    """
    order = comparison.indices(("X-Stiff", "Stiff", "Regular", "Senior"))
    if order != tuple(range(len(order))):
        raise ValueError("Records must be in the saved curve order, X-Stiff to Senior")
    if curves.shape != (len(order), 6, 3) or rigid.shape != (6, 3):
        raise ValueError(
            "Expected one six-station curve per saved flex and a rigid twin"
        )
    return register_curves(rendered, np.stack([*curves, rigid]))
