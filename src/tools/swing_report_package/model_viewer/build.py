"""Put a scene and the viewer program into one HTML file that loads nothing."""

from __future__ import annotations

import base64
import hashlib
from importlib.resources import files
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from .scene import Scene, segment_shapes

_EXPORT = re.compile(r"^export (?=function|const)", re.MULTILINE)
_IMPORT = re.compile(r"^import .*;$", re.MULTILINE)
_TOKEN = re.compile(r"@@([a-z]+)@@")


def _packed(array: np.ndarray) -> Any:
    """Text and small arrays as lists; the rest as little-endian base64."""
    if array.dtype.kind == "U":
        return array.tolist()
    kind = "u4" if array.dtype.kind in "iu" else "f4"
    data = base64.b64encode(array.astype(f"<{kind}").tobytes()).decode()
    return {"shape": list(array.shape), "type": kind, "data": data}


def render_viewer(scene: Scene) -> str:
    """The viewer page of a scene from :func:`~.scene.validate_scene`.

    Postcondition: the page loads nothing, and its content policy allows only the
    script it carries. Equal scenes give equal text.
    """
    page = {name: _packed(array) for name, array in scene.items()}
    if "segment_mass_kg" in scene:
        semi_axes, axes = segment_shapes(scene)
        page |= {
            "segment_semi_axes_m": _packed(semi_axes),
            "segment_axes": _packed(axes),
        }
    here = files(__package__)
    # The camera formula is the RW3 viewer's own file, taken whole (#17836).
    camera = files("src").joinpath("motion_capture/rw3_viewer/core.mjs")
    sources = [camera, here / "geometry.mjs", here / "viewer.mjs"]
    text = "\n".join(source.read_text("utf-8") for source in sources)
    script = _EXPORT.sub("", _IMPORT.sub("", text))
    data = json.dumps(page, allow_nan=False, sort_keys=True, separators=(",", ":"))
    tokens = {
        "policy": base64.b64encode(hashlib.sha256(script.encode()).digest()).decode(),
        "script": script,
        "scene": data.replace("<", "\\u003c"),
    }
    template = (here / "viewer.html").read_text("utf-8")
    return _TOKEN.sub(lambda match: tokens[match[1]], template)


def write_viewer(scene: Scene, out: Path) -> int:
    """Write the page and return its size in bytes."""
    page = render_viewer(scene).encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(page)
    return len(page)
