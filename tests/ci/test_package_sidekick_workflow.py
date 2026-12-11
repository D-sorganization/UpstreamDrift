"""The pre-compressed wheel and sdist must not be recompressed on upload.

The wheel is already a zip archive and the sdist is already gzipped
tar, so ``actions/upload-artifact`` at its default compression level
recompresses hundreds of megabytes for no size gain and stretches
the blob-storage upload window. Storing them uncompressed
(``compression-level: 0``) keeps the transfer identical while
removing that wasted CPU and I/O.
"""

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/package-standalone-sidekick.yml"


def _upload_steps() -> dict[str, dict]:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["build-wheel"]["steps"]
    return {
        step["with"]["name"]: step
        for step in steps
        if str(step.get("uses", "")).startswith("actions/upload-artifact@")
    }


def test_wheel_and_sdist_uploads_store_without_recompression() -> None:
    uploads = _upload_steps()
    assert uploads["sidekick-wheel"]["with"]["compression-level"] == 0
    assert uploads["sidekick-sdist"]["with"]["compression-level"] == 0
