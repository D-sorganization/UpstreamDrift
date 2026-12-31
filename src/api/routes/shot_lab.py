"""Shot Lab endpoints shared by the web and local desktop servers."""

import anyio
from fastapi import APIRouter, HTTPException

from src.api.middleware.error_handler import handle_api_errors
from src.shared.python.physics.rust_kernel import is_rust_available
from src.tools.shot_pattern_analysis.shot_lab_preview import (
    LabControls,
    LabPreview,
    LabRequest,
    controls,
    preview,
)

router = APIRouter(prefix="/tools/shot-lab", tags=["shot-lab"])


@router.get("/controls")
def get_controls() -> LabControls:
    """List editable ranges, assumed spreads and illustrative presets."""
    return controls()


@router.post("/preview")
@handle_api_errors
async def preview_shots(request: LabRequest) -> LabPreview:
    """Run bounded paired previews off the event loop, including all contact outcomes."""
    if not is_rust_available():
        raise HTTPException(503, "Shot Lab requires a current upstream_physics wheel.")
    try:
        return await anyio.to_thread.run_sync(preview, request)
    except ImportError as exc:
        raise HTTPException(
            503, "Shot Lab requires Matplotlib and the physics wheel."
        ) from exc
