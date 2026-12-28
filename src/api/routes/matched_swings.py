"""Matched-swing results API routes (MS-85, #10358).

Read-only, local-only endpoints exposing the matched-swing run ledger,
individual receipts, candidate NPZ packages, parity reports, and GIF
animations for the web/Tauri Results page.

Routes
------
- ``GET /matched-swings`` — ledger index
- ``GET /matched-swings/{id}`` — receipt JSON
- ``GET /matched-swings/{id}/candidate`` — NPZ stream or preview JSON
- ``GET /matched-swings/{id}/error-map`` — observed marker distances
- ``GET /matched-swings/{id}/parity`` — parity report JSON
- ``GET /matched-swings/{id}/report`` — fit-quality report download (Markdown or PDF)
- ``GET /matched-swings/{id}/video`` — candidate marker-overlay video download (GIF or MP4)
- ``GET /matched-swings/{id}/animation.gif`` — GIF stream
- ``GET /matched-swings/{id}/animation/frames`` — GIF frame count/durations/size
- ``GET /matched-swings/{id}/animation/frames/{index}`` — one decoded GIF frame (PNG)
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal, NoReturn

import anyio.to_thread
from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, status
from fastapi.responses import FileResponse, Response

from src.api.services.matched_swings_service import (
    MatchedSwingJobError,
    MatchedSwingsService,
)
from src.shared.python.contracts import precondition
from src.shared.python.motion_matching.output_policy import output_policy_payload

router = APIRouter(prefix="/matched-swings", tags=["matched-swings"])

_LOCAL_CLIENT_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


def _is_local_request_client(request: Request) -> bool:
    """Return True when the request originates from the server's own machine."""
    client = request.client
    if client is None:
        return True
    return client.host in _LOCAL_CLIENT_HOSTS


@precondition(lambda request: request is not None)
def require_local_client(request: Request) -> None:
    """Fail closed when a remote client attempts to read local evidence."""
    if not _is_local_request_client(request):
        raise HTTPException(
            status_code=403,
            detail=(
                "Matched-swing evidence routes are local-only. "
                "Connect from the machine running the API server."
            ),
        )


@lru_cache(maxsize=1)
def _default_service() -> MatchedSwingsService:
    """Cache the process-level ledger service across requests."""
    return MatchedSwingsService()


def get_matched_swings_service() -> MatchedSwingsService:
    """FastAPI dependency returning the process-level matched-swings service."""
    return _default_service()


def _raise_job_error(error: MatchedSwingJobError, status_code: int) -> NoReturn:
    """Convert a structured job error into an HTTP error response."""
    raise HTTPException(
        status_code=status_code,
        detail={"message": error.message, "error": error.to_dict()},
    )


def _safe_export_message(exc: Exception, fallback: str) -> str:
    """Return an error message safe to return to API clients.

    The export validation errors (e.g. missing marker trajectories) raised by
    ``_validate_candidate_for_video`` never carry filesystem paths, so a
    ``ValueError`` message is returned verbatim. Other failure kinds
    (missing file, writer/OS failures) may embed an absolute path from a
    temporary export directory, so they collapse to ``fallback``, which names
    only the failure kind.
    """
    return str(exc) if isinstance(exc, ValueError) else fallback


def _attachment_response(result: tuple[bytes, str, str]) -> Response:
    """Attach exported content with its media type and suggested filename."""
    content, filename, media_type = result
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("")
async def list_matched_swings(
    capture: str | None = Query(
        default=None, description="Filter by capture profile (e.g. driver, iron)"
    ),
    drive_mode: str | None = Query(
        default=None, description="Filter by drive mode (e.g. torque_driven)"
    ),
    profile: Literal["dynamic", "kinematic"] | None = Query(
        default=None, description="Filter by candidate profile (dynamic or kinematic)"
    ),
    ranked: bool = Query(
        default=False, description="When true, rank candidates in ascending RMSE order"
    ),
    _local: None = Depends(require_local_client),
    service: MatchedSwingsService = Depends(get_matched_swings_service),
) -> dict[str, Any]:
    """Return the matched-swing ledger as public run summaries."""
    runs = service.list_runs(
        capture=capture, drive_mode=drive_mode, profile=profile, ranked=ranked
    )
    return {
        "schema_version": "matched-swing-api/1",
        "total": len(runs),
        "runs": [run.to_dict() for run in runs],
    }


@router.get("/{run_id}")
async def get_matched_swing_receipt(
    run_id: str,
    _local: None = Depends(require_local_client),
    service: MatchedSwingsService = Depends(get_matched_swings_service),
) -> dict[str, Any]:
    """Return the receipt JSON for a single matched-swing run."""
    try:
        summary = service.get_run_summary(run_id)
        receipt = service.get_receipt(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (FileNotFoundError, ValueError) as exc:
        _raise_job_error(
            MatchedSwingJobError(code="receipt_unavailable", message=str(exc)),
            status_code=404,
        )
    return {
        "id": summary.id,
        "receipt": receipt,
        "output_policy": output_policy_payload(receipt),
        "summary": summary.to_dict(),
        "candidate_sha256": summary.candidate_sha256,
        "capabilities": summary.capabilities.to_dict(),
    }


@router.get("/{run_id}/error-map")
def get_marker_error_map(
    run_id: str,
    response: Response,
    _local: None = Depends(require_local_client),
    service: MatchedSwingsService = Depends(get_matched_swings_service),
) -> dict[str, Any]:
    """Produce a bounded distance map in FastAPI's worker thread pool."""
    response.headers["Cache-Control"] = "no-store"
    try:
        return service.marker_error_map(run_id)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail="Candidate not found.") from exc
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "error_map_unavailable",
                "message": "This map needs a readable paired recording and explicit marker mask within the display limits.",
            },
        ) from exc


@router.get("/{run_id}/residuals")
async def get_matched_swing_residuals(
    run_id: str,
    _local: None = Depends(require_local_client),
    service: MatchedSwingsService = Depends(get_matched_swings_service),
) -> dict[str, Any]:
    """Return comprehensive residual summary across all frames and markers for a run."""
    try:
        return service.candidate_preview_residual_summary(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (FileNotFoundError, ValueError) as exc:
        _raise_job_error(
            MatchedSwingJobError(code="residuals_unavailable", message=str(exc)),
            status_code=404,
        )


@router.get("/{run_id}/candidate", response_model=None)
async def get_matched_swing_candidate(
    run_id: str,
    preview_frame: int | None = Query(
        default=None,
        ge=0,
        description="When set, return JSON marker joints and observed dots for 3D preview.",
    ),
    _local: None = Depends(require_local_client),
    service: MatchedSwingsService = Depends(get_matched_swings_service),
) -> FileResponse | dict[str, Any]:
    """Stream the candidate NPZ or return a JSON preview frame for 3D replay."""
    if preview_frame is not None:
        try:
            return service.candidate_preview_frame(run_id, preview_frame)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (FileNotFoundError, ValueError, IndexError) as exc:
            _raise_job_error(
                MatchedSwingJobError(code="candidate_unavailable", message=str(exc)),
                status_code=404,
            )

    try:
        path = service.resolve_artifact_path(run_id, "candidate")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        _raise_job_error(
            MatchedSwingJobError(code="candidate_unavailable", message=str(exc)),
            status_code=404,
        )
    return FileResponse(
        path,
        media_type="application/octet-stream",
        filename=f"{run_id[:12]}_candidate.npz",
    )


@router.get("/{run_id}/parity")
async def get_matched_swing_parity(
    run_id: str,
    _local: None = Depends(require_local_client),
    service: MatchedSwingsService = Depends(get_matched_swings_service),
) -> dict[str, Any]:
    """Return the cross-engine parity report JSON for a run."""
    try:
        path = service.resolve_artifact_path(run_id, "parity")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        _raise_job_error(
            MatchedSwingJobError(code="parity_unavailable", message=str(exc)),
            status_code=404,
        )
    import json

    data: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise HTTPException(
            status_code=500, detail="Parity report is not a JSON object"
        )
    return dict(data)


@router.get("/{run_id}/report")
async def get_matched_swing_report(
    run_id: str,
    format: Literal["md", "pdf"] = Query(
        default="md", description="Report format: Markdown or PDF"
    ),
    _local: None = Depends(require_local_client),
    service: MatchedSwingsService = Depends(get_matched_swings_service),
) -> Response:
    """Download the fit-quality report for a run, Markdown or PDF (desktop parity)."""
    try:
        result: tuple[bytes, str, str] = await anyio.to_thread.run_sync(
            service.export_report_file, run_id, format
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Matched-swing report export is unavailable in this runtime "
                f"(optional dependencies missing): {exc}"
            ),
        ) from exc
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        _raise_job_error(
            MatchedSwingJobError(
                code="report_unavailable",
                message=_safe_export_message(
                    exc, "Report export is unavailable for this run."
                ),
            ),
            status_code=404,
        )
    return _attachment_response(result)


@router.get("/{run_id}/video")
async def get_matched_swing_video(
    run_id: str,
    format: Literal["gif", "mp4"] = Query(
        default="gif", description="Video format: GIF or MP4"
    ),
    _local: None = Depends(require_local_client),
    service: MatchedSwingsService = Depends(get_matched_swings_service),
) -> Response:
    """Download the candidate marker-overlay video for a run (desktop parity).

    Rendering is CPU-bound (matplotlib frames), so it runs off the event
    loop via ``anyio.to_thread.run_sync``.
    """
    try:
        result: tuple[bytes, str, str] = await anyio.to_thread.run_sync(
            service.export_video_file, run_id, format
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Matched-swing video export is unavailable in this runtime "
                f"(optional dependencies missing): {exc}"
            ),
        ) from exc
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        _raise_job_error(
            MatchedSwingJobError(
                code="video_unavailable",
                message=_safe_export_message(
                    exc, "Video export is unavailable for this run."
                ),
            ),
            status_code=404,
        )
    return _attachment_response(result)


@router.get("/{run_id}/animation.gif")
async def get_matched_swing_animation(
    run_id: str,
    _local: None = Depends(require_local_client),
    service: MatchedSwingsService = Depends(get_matched_swings_service),
) -> FileResponse:
    """Stream the kinematic GIF animation for a run."""
    try:
        path = service.resolve_artifact_path(run_id, "gif")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(path, media_type="image/gif", filename=f"{run_id[:12]}.gif")


@router.get("/{run_id}/animation/frames")
async def get_matched_swing_animation_frames(
    run_id: str,
    _local: None = Depends(require_local_client),
    service: MatchedSwingsService = Depends(get_matched_swings_service),
) -> dict[str, Any]:
    """Return GIF frame count, per-frame durations, and size for a run.

    Lets a browser client implement frame-exact Play/Pause/Restart, which an
    ``<img>``-based GIF cannot do (desktop parity with the QMovie controls
    in ``gui.py``).
    """
    try:
        info = await anyio.to_thread.run_sync(service.animation_frame_info, run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (FileNotFoundError, ValueError) as exc:
        _raise_job_error(
            MatchedSwingJobError(code="animation_unavailable", message=str(exc)),
            status_code=404,
        )
    return {"schema_version": "matched-swing-animation/1", **info}


@router.get("/{run_id}/animation/frames/{index}")
async def get_matched_swing_animation_frame(
    run_id: str,
    index: int = Path(..., ge=0, description="GIF frame index (0-based)"),
    _local: None = Depends(require_local_client),
    service: MatchedSwingsService = Depends(get_matched_swings_service),
) -> Response:
    """Return one decoded GIF frame as a PNG image."""
    try:
        png_bytes = await anyio.to_thread.run_sync(
            service.animation_frame_png, run_id, index
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (FileNotFoundError, ValueError, IndexError) as exc:
        _raise_job_error(
            MatchedSwingJobError(code="animation_unavailable", message=str(exc)),
            status_code=404,
        )
    return Response(content=png_bytes, media_type="image/png")
