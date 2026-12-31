"""Estimate segment poses from explicitly registered local marker coordinates."""

from collections.abc import Mapping, Sequence
from typing import Annotated

import numpy as np
from pydantic import Field, StringConstraints, TypeAdapter, ValidationError

from src.shared.python.body_part_viz.fitters._kabsch import kabsch_rotation

from ..contracts import Marker, MarkerFrame, MarkerTrajectory
from ..pose_contracts import PoseScalar, RotationMatrix
from ..sinks.base import LossyConversionError

_Label = Annotated[str, StringConstraints(strict=True, pattern=r"\S")]
_Point = tuple[PoseScalar, PoseScalar, PoseScalar]
_Cluster = Annotated[dict[_Label, _Point], Field(min_length=3)]
_Templates = Annotated[dict[_Label, _Cluster], Field(min_length=1)]
_TEMPLATES: TypeAdapter[_Templates] = TypeAdapter(_Templates)

# Spread across the cluster's long axis relative to spread along it. Roll error
# about that axis grows as marker noise divided by the cross-axis spread, so a
# thinner cluster magnifies noise more than 20 times over its own length.
MIN_CLUSTER_WIDTH_RATIO = 0.05


def _is_nearly_collinear(centered: np.ndarray) -> bool:
    """Report whether centered points lie too close to one line to fix roll."""
    length, width, _ = np.linalg.svd(centered, compute_uv=False)
    return bool(width <= MIN_CLUSTER_WIDTH_RATIO * length)


def _fit(
    frame: MarkerFrame, segment: str, cluster: _Cluster
) -> tuple[Marker, RotationMatrix, float]:
    """Fit only corresponding visible points, in template order."""
    local, world = [], []
    for label, point in cluster.items():
        marker = frame.markers.get(label)
        if marker is None or marker.occluded:
            continue
        if marker.name != label:
            raise ValueError(f"marker label mismatch for {label}")
        local.append(point)
        world.append((marker.x, marker.y, marker.z))
    if len(local) < 3:
        raise ValueError("need at least three visible template markers")
    p, q = np.asarray(local), np.asarray(world, dtype=float)
    if not np.isfinite(q).all():
        raise ValueError("non-finite marker coordinates")
    p0, q0 = p.mean(axis=0), q.mean(axis=0)
    a, b = p - p0, q - q0
    # Rank two suffices for a proper rotation. Check the correspondence
    # matrix, since even two noncollinear clouds can give an ambiguous fit.
    covariance = a.T @ b
    _, middle, smallest = np.linalg.svd(covariance, compute_uv=False)
    # Centering can leave roundoff proportional to the original coordinates.
    # Propagate that scale from each cloud through the covariance A.T @ B.
    scale = np.linalg.norm(p) * np.linalg.norm(b)
    scale += np.linalg.norm(a) * np.linalg.norm(q)
    tolerance = len(local) * np.finfo(float).eps * scale
    if middle <= tolerance or _is_nearly_collinear(a) or _is_nearly_collinear(b):
        raise ValueError("degenerate or collinear template correspondences")
    # A reflection correction needs a unique least-constrained axis.
    if middle - smallest <= tolerance and np.linalg.slogdet(covariance)[0] < 0:
        raise ValueError("ambiguous reflected cluster")
    rotation = kabsch_rotation(a, b)
    x, y, z = q0 - rotation @ p0
    errors = a @ rotation.T - b
    rms = float(np.sqrt(np.mean(np.sum(errors**2, axis=1))))
    return Marker(name=segment, x=x, y=y, z=z), rotation.tolist(), rms


def reconstruct_clusters(
    stream: MarkerTrajectory,
    templates: Mapping[str, Mapping[str, Sequence[float]]],
    *,
    allow_lossy: bool = False,
) -> MarkerTrajectory:
    """Replace raw markers with fitted origins and local-to-world rotations.

    Templates map each segment to its marker labels and local XYZ in metres.
    Each frame must independently determine every pose. No gaps are filled.
    """
    if allow_lossy is not True:
        raise LossyConversionError(
            "Estimated poses require a cluster template and allow_lossy=True"
        )
    if "ud_triad" in stream.metadata:
        raise ValueError("Use decode_triads for tagged triad data")
    if any(
        v is not None
        for v in (stream.rotations, stream.sensor_frames, stream.neutral_frame)
    ):
        raise ValueError("Cannot replace existing pose or mount data")
    try:
        clusters = _TEMPLATES.validate_python(templates)
    except ValidationError as exc:
        raise ValueError(
            "Provide a cluster template with at least three named XYZ points per segment"
        ) from exc

    frames, rotations, residuals = [], [], []
    for i, frame in enumerate(stream.frames):
        origins, bases, rms = {}, {}, {}
        for name, cluster in clusters.items():
            try:
                with np.errstate(over="raise", invalid="raise"):
                    origins[name], bases[name], rms[name] = _fit(frame, name, cluster)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                raise ValueError(f"{name} at frame {i}: {exc}") from exc
        frames.append(
            MarkerFrame(
                timestamp=frame.timestamp,
                frame_index=frame.frame_index,
                markers=origins,
            )
        )
        rotations.append(bases)
        residuals.append(rms)
    return MarkerTrajectory(
        id=stream.id,
        frames=frames,
        rotations=rotations,
        calibration=stream.calibration,
        subject_id=stream.subject_id,
        metadata={
            **stream.metadata,
            "fidelity": "reconstructed",
            "cluster_rms_m": residuals,
        },
    )
