"""Shared mesh helpers for the #16387 clubhead-candidate contract tests.

Single source for the binary-STL read (delegating parsing to
``src.shared.python.model_appearance.mesh_io.read_stl_bytes``), vertex
welding, edge-closure checks, and the brand sweep, so the staged-candidate
test modules cannot fork a unit or sign convention between copies.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from src.shared.python.model_appearance.mesh_io import read_stl_bytes

BRAND_RE = re.compile(
    r"callaway|taylormade|titleist|\bping\b|cobra|mizuno|srixon|cleveland|"
    r"wilson|pxg|honma|xxio|nike|adidas|yonex|bridgestone",
    re.IGNORECASE,
)


def read_stl_triangles(path: Path) -> np.ndarray:
    """Return the (n, 3, 3) float triangle soup of a binary STL file."""
    if not path.is_file():
        raise AssertionError(f"staged mesh is missing: {path}")
    mesh = read_stl_bytes(path.read_bytes())
    return mesh.vertices[mesh.faces]


def welded(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weld coincident vertices (9-decimal rounding) of a triangle soup."""
    verts, inverse = np.unique(
        tris.reshape(-1, 3).round(9), axis=0, return_inverse=True
    )
    return verts, inverse.reshape(-1, 3)


def is_closed(faces: np.ndarray) -> bool:
    """True when every undirected edge is shared by exactly two triangles."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    return bool(np.all(counts == 2))
