"""Non-identifying build record for injected native renderers."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

ASSUMED_TRUNK_MOTION = {
    "source": "prior:bruno2015_regional@1",
    "regional_motion": "assumed",
    "joint_power": "assumed",
    "markers_resolve_thorax": False,
}


def synthetic_build(engine: str, path: Path | None = None) -> dict[str, Any]:
    """Return a complete build record for a renderer that emits test bytes."""
    digest = hashlib.sha256(path.read_bytes() if path else b"bundle").hexdigest()
    return {
        "engine": engine,
        "engine_version": "test-renderer-1",
        "spec_path": f"bundle:sha256:{digest}#spec",
        "spec_sha256": "a" * 64,
        "build_settings": {"builder": "synthetic"},
    }
