"""Pure motion capture CIR transforms."""

from typing import Any

import numpy as np

from ..contracts import MarkerFrame, MarkerTrajectory, RotationMatrix
from ..pose_contracts import TRIAD_LENGTH_M, triad_parameters
from .cluster_poses import reconstruct_clusters

__all__ = ["decode_triads", "reconstruct_clusters"]


def _origins(tag: Any) -> list[str]:
    """Require the complete UD v1 contract, never infer poses from suffixes."""
    expected = triad_parameters([])
    del expected["LABELS"], expected["LENGTH"]
    if not isinstance(tag, dict) or any(tag.get(k) != v for k, v in expected.items()):
        raise ValueError("Missing or incompatible triad schema")
    lengths = tag.get("LENGTH")
    if (
        not isinstance(lengths, list)
        or len(lengths) != 1
        or not isinstance(lengths[0], (float, np.floating))
        or not np.isclose(lengths[0], TRIAD_LENGTH_M, atol=1e-8, rtol=0)
    ):
        raise ValueError("Invalid triad length")
    labels = tag.get("LABELS")
    if (
        not isinstance(labels, list)
        or not labels
        or not all(isinstance(s, str) and s.strip() for s in labels)
        or len(set(labels)) != len(labels)
        or labels != [s + suffix for s in labels[::3] for suffix in ("", "_X", "_Y")]
    ):
        raise ValueError("Invalid triad labels")
    return labels[::3]


def _rotation(frame: MarkerFrame, name: str) -> RotationMatrix:
    """Check both 100 mm axes before removing float32 quantization error."""
    points = []
    for suffix in ("", "_X", "_Y"):
        marker = frame.markers.get(name + suffix)
        if marker is None or marker.occluded:
            raise ValueError("Incomplete triad")
        points.append([marker.x, marker.y, marker.z])
    x, y = (np.array(points[1:]) - points[0]) / TRIAD_LENGTH_M
    axes = np.stack((x, y))
    if not np.allclose(axes @ axes.T, np.eye(2), atol=1e-4, rtol=0):
        raise ValueError("Invalid triad axis lengths or orthogonality")
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    z /= np.linalg.norm(z)
    return np.column_stack((x, np.cross(z, x), z)).tolist()


def decode_triads(stream: MarkerTrajectory) -> MarkerTrajectory:
    """Replace tagged endpoints with local-to-world rotations, preserving origins."""
    if stream.rotations is not None:
        raise ValueError("Cannot overwrite rotations with triad data")
    names = _origins(stream.metadata.get("ud_triad"))
    endpoints = {s + suffix for s in names for suffix in ("_X", "_Y")}
    data = stream.model_dump()
    data["rotations"] = [
        {s: _rotation(frame, s) for s in names} for frame in stream.frames
    ]
    for frame in data["frames"]:
        for key in endpoints:
            del frame["markers"][key]
    metadata = data["metadata"]
    del metadata["ud_triad"]
    metadata["fidelity"] = "encoded"
    return MarkerTrajectory.model_validate(data)
