from __future__ import annotations

import json
from typing import Any

import numpy as np


class MotionPrimitiveLibrary:
    """Library of motion primitives for golf swing composition.

    This stores and retrieves pre-computed motion primitives that can be
    combined to create new swings.
    """

    def __init__(self) -> None:
        """Initialize empty library."""
        self.primitives: dict[str, np.ndarray] = {}
        self.metadata: dict[str, dict] = {}

    def add_primitive(
        self,
        name: str,
        trajectory: np.ndarray,
        metadata: dict | None = None,
    ) -> None:
        """Add a motion primitive to library.

        Args:
            name: Primitive name
            trajectory: Joint trajectory
            metadata: Additional metadata
        """
        if name is None:
            raise ValueError("name must be provided")
        self.primitives[name] = trajectory
        self.metadata[name] = metadata if metadata is not None else {}

    def get_primitive(self, name: str) -> np.ndarray | None:
        """Get primitive by name.

        Args:
            name: Primitive name

        Returns:
            Trajectory or None if not found
        """
        return self.primitives.get(name)

    def blend_primitives(
        self,
        names: list[str],
        weights: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Blend multiple primitives.

        Args:
            names: List of primitive names
            weights: One finite coefficient per requested name. Unknown names
                and their coefficients are skipped. By default, average the
                trajectories that were found.

        Returns:
            Blend truncated to the shortest track, or None if none were found.
        """
        if names is None:
            raise ValueError("names must be provided")
        if weights is not None:
            weights = np.asarray(weights)
            if (
                weights.shape != (len(names),)
                or weights.dtype.kind not in "iuf"
                or not np.all(np.isfinite(weights))
            ):
                raise ValueError("weights must contain one finite real number per name")

        tracks = [
            (i, self.primitives[name])
            for i, name in enumerate(names)
            if name in self.primitives
        ]
        if not tracks:
            return None

        joint_shape = tracks[0][1].shape[1:]
        if any(p.ndim == 0 or p.shape[1:] != joint_shape for _, p in tracks):
            raise ValueError("primitive trajectories must have matching joint shapes")
        min_len = min(p.shape[0] for _, p in tracks)
        blended = np.zeros((min_len, *joint_shape), dtype=float)
        for index, trajectory in tracks:
            weight = 1.0 / len(tracks) if weights is None else float(weights[index])
            blended += weight * trajectory[:min_len]

        return blended

    def save_library(self, filename: str) -> None:
        """Save library to file.

        Args:
            filename: Output filename (.npz)
        """
        if filename is None:
            raise ValueError("filename must be provided")
        metadata_str = json.dumps(self.metadata)
        save_dict: dict[str, Any] = dict(self.primitives)
        save_dict["metadata"] = metadata_str
        np.savez(filename, **save_dict)  # type: ignore[arg-type]

    def load_library(self, filename: str) -> None:
        """Load library from file.

        Args:
            filename: Input filename (.npz)
        """
        if filename is None:
            raise ValueError("filename must be provided")
        data = np.load(filename, allow_pickle=False)

        for key in data:
            if key == "metadata":
                metadata_value = data[key]
                if isinstance(metadata_value, str):
                    self.metadata = json.loads(metadata_value)
                else:
                    self.metadata = json.loads(metadata_value.item())
            else:
                self.primitives[key] = data[key]
