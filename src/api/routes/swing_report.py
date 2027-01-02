"""Swing report web routes (issue #12330): React parity with #12329.

The PyQt ``SwingReportDialog`` is canonical. These routes expose the same
``ReportViewModel`` to the web dialog so both surfaces list identical rows and
share one selection and export implementation (DRY):

* ``POST /swing-report/view`` validates a ``swing-report-v1`` document and
  returns the text-only rows plus the default Custom selection.
* ``POST /swing-report/export`` resolves a Full or Custom selection through
  ``select_plots`` and returns the S4 package (``export_package``) as a zip.

These routes serve the capture reports of #17825 through the same service as the
``swing-report`` command. They take documents only and never open a file:

* ``POST /swing-report/capture`` validates one swing and returns its report.
* ``POST /swing-report/compare`` returns the Impact-aligned comparison of two.
* ``POST /swing-report/rate-of-closure`` returns the closure measures (#18584).
* ``POST /swing-report/portfolio`` returns the page data of a portfolio (#17826).

The swing report package needs ``jsonschema`` and ``matplotlib``; it is
imported inside the handlers so route discovery never depends on them, and a
runtime without them answers 503.
"""

from __future__ import annotations

from collections.abc import Callable, Coroutine
import io
import logging
import math
from pathlib import Path
import re
import tempfile
from types import ModuleType
from typing import Any
import zipfile

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from fastapi.routing import APIRoute
import numpy as np

from src.api.models.swing_report import (
    MAX_HTTP_BODY_BYTES,
    MAX_JSON_DEPTH,
    RateOfClosureRequest,
    RateOfClosureResponse,
    SwingCaptureReport,
    SwingCaptureReportRequest,
    SwingComparisonReport,
    SwingComparisonRequest,
    SwingPortfolioPage,
    SwingPortfolioRequest,
    SwingReportExportRequest,
    SwingReportPlotRow,
    SwingReportViewRequest,
    SwingReportViewResponse,
)
from src.shared.python.reporting.curve_limits import json_depth_exceeded

logger = logging.getLogger(__name__)

_CONTENT_LENGTH_RE = re.compile(r"\A[0-9]+\Z", re.ASCII)


def _json_depth_exceeded(body: bytes) -> bool:
    """True when JSON brackets nest past ``MAX_JSON_DEPTH`` (strings skipped)."""
    return json_depth_exceeded(body, MAX_JSON_DEPTH)


async def _enforce_body_cap(request: Request) -> None:
    """413 past ``MAX_HTTP_BODY_BYTES``; 400 on a malformed Content-Length.

    Reads ``request.stream()`` in bounded chunks so chunked transfer cannot
    bypass the cap, then caches the body for FastAPI's own parsing.
    """
    raw_lengths = request.headers.getlist("content-length")
    if len(raw_lengths) > 1:
        raise HTTPException(status_code=400, detail="invalid Content-Length")
    if len(raw_lengths) == 1:
        raw_length = raw_lengths[0]
        if not _CONTENT_LENGTH_RE.fullmatch(raw_length):
            raise HTTPException(status_code=400, detail="invalid Content-Length")
        declared = int(raw_length)
        if declared > MAX_HTTP_BODY_BYTES:
            raise HTTPException(status_code=413, detail="request body too large")
    parts: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_HTTP_BODY_BYTES:
            raise HTTPException(status_code=413, detail="request body too large")
        parts.append(chunk)
    body = b"".join(parts)
    request._body = body  # Starlette cache consumed by the route handler
    if _json_depth_exceeded(body):
        raise HTTPException(status_code=422, detail="request body is nested too deeply")


class _CappedRoute(APIRoute):
    """Route whose body cap runs before FastAPI parses the payload (#17870)."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        """Return FastAPI's handler wrapped so the body cap is enforced first."""
        original = super().get_route_handler()

        async def capped(request: Request) -> Any:
            await _enforce_body_cap(request)
            return await original(request)

        return capped


router = APIRouter()
_capture_router = APIRouter(route_class=_CappedRoute)

_UNSAFE_FILENAME = re.compile(r"[^A-Za-z0-9_.-]")


def package_filename(report_id: str) -> str:
    """Download name for a report package; only ``[A-Za-z0-9_.-]`` survive."""
    return f"swing-report-{_UNSAFE_FILENAME.sub('_', report_id)}.zip"


def _unavailable(exc: ImportError) -> HTTPException:
    logger.warning("Swing report runtime unavailable: %s", exc)
    return HTTPException(
        status_code=503,
        detail=f"Swing report support is unavailable in this runtime: {exc}",
    )


def _swing_report_modules() -> tuple[ModuleType, ModuleType]:
    """Return the ``(validator, view_model)`` modules, or raise 503."""
    try:
        from src.shared.python.reporting.swing_report import validator, view_model
    except ImportError as exc:
        raise _unavailable(exc) from exc
    return validator, view_model


def _capture_modules() -> tuple[ModuleType, ModuleType]:
    """Return the ``(capture_report, capture_comparison)`` modules, or raise 503."""
    try:
        from src.shared.python.reporting.swing_report import (
            capture_comparison,
            capture_report,
        )
    except ImportError as exc:
        raise _unavailable(exc) from exc
    return capture_report, capture_comparison


def _portfolio_module() -> ModuleType:
    """Return the ``portfolio`` module, or raise 503."""
    try:
        from src.shared.python.reporting.swing_report import portfolio
    except ImportError as exc:
        raise _unavailable(exc) from exc
    return portfolio


def _load_model(doc: dict[str, Any]) -> Any:
    """Validate ``doc`` and wrap it in a ``ReportViewModel`` (422 if invalid)."""
    validator, view_model = _swing_report_modules()
    try:
        report = validator.validate_swing_report(doc)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return view_model.ReportViewModel(report)


@router.post("/swing-report/view", response_model=SwingReportViewResponse)
def view_swing_report(request: SwingReportViewRequest) -> SwingReportViewResponse:
    """Rows of a validated report, exactly as the PyQt dialog lists them.

    Postconditions: ``rows`` equal the Python ``ReportViewModel`` rows (text
    only); ``default_custom_ids`` holds only enabled plot ids.
    """
    model = _load_model(request.report)
    rows = [
        SwingReportPlotRow.model_validate(r, from_attributes=True) for r in model.rows
    ]
    model.set_mode("custom")
    report_id = request.report["report_id"]
    return SwingReportViewResponse(
        report_id=report_id,
        package_filename=package_filename(report_id),
        rows=rows,
        default_custom_ids=list(model.selected_ids),
        plot_choice_keys=model.plot_choice_keys,
    )


def _zip_directory(root: Path) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            archive.write(path, path.relative_to(root).as_posix())
    return buffer.getvalue()


@router.post("/swing-report/export")
def export_swing_report(request: SwingReportExportRequest) -> Response:
    """Export the Full or Custom selection as a zipped S4 package.

    Preconditions: the report is valid and every Custom id is an enabled
    (non-withheld) plot, else 422.
    Postcondition: the zip unpacks to a package ``load_package`` accepts.
    """
    model = _load_model(request.report)
    try:
        if request.mode == "custom":
            model.set_custom_selection(request.plot_ids)
        model.set_mode(request.mode)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "package"
            model.export(out)
            payload = _zip_directory(out)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    name = package_filename(request.report["report_id"])
    return Response(
        content=payload,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


def _require_model(request: Any, model: type, what: str) -> Any:
    """Fail closed on bool/wrong-type direct calls (#17870), never coerce."""
    if isinstance(request, bool) or not isinstance(request, model):
        raise TypeError(f"{what} must be a {model.__name__}")
    return request


@_capture_router.post("/swing-report/capture", response_model=SwingCaptureReport)
def read_capture_report(request: SwingCaptureReportRequest) -> dict[str, Any]:
    """Validate one swing report or capture manifest and return the full report.

    An averaged reference is not a swing, so it answers 422 here.
    """
    _require_model(request, SwingCaptureReportRequest, "capture request")
    reports, _ = _capture_modules()
    try:
        reading = reports.read_report(request.input)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if reading.kind != reports.SWING:
        raise HTTPException(
            status_code=422,
            detail="an averaged reference can only be compared with a swing",
        )
    document: dict[str, Any] = reading.document
    return document


@_capture_router.post("/swing-report/compare", response_model=SwingComparisonReport)
def compare_capture_reports(request: SwingComparisonRequest) -> dict[str, Any]:
    """Compare two reports; every difference is comparison minus baseline."""
    _require_model(request, SwingComparisonRequest, "comparison request")
    _, comparisons = _capture_modules()
    try:
        result: dict[str, Any] = comparisons.compare_reports(
            request.baseline, request.comparison, pairing=request.pairing
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return result


@router.post("/swing-report/portfolio", response_model=SwingPortfolioPage)
def read_portfolio(request: SwingPortfolioRequest) -> dict[str, Any]:
    """Validate a portfolio and return everything its page shows."""
    try:
        page: dict[str, Any] = _portfolio_module().build_portfolio(request.document)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return page


def _finite_or_none(value: float | None, scale: float) -> float | None:
    return None if value is None or not math.isfinite(value) else value * scale


@_capture_router.post(
    "/swing-report/rate-of-closure", response_model=RateOfClosureResponse
)
def read_rate_of_closure(request: RateOfClosureRequest) -> dict[str, Any]:
    """Handle twist, swing plane and clubhead closing velocity of one swing."""
    _require_model(request, RateOfClosureRequest, "rate-of-closure request")
    try:
        from src.shared.python.biomechanics import conventions
        from src.shared.python.biomechanics.rate_of_closure import rate_of_closure
        from src.shared.python.biomechanics.rate_of_closure_inputs import (
            club_from_quaternions,
        )
    except ImportError as exc:
        raise _unavailable(exc) from exc
    try:
        plane = conventions.fit_functional_swing_plane(
            request.times_s, request.clubhead_positions_m, request.plane_window_s
        )
        if request.club_quat_wxyz is not None:
            club = club_from_quaternions(
                request.club_quat_wxyz, request.grip_to_head_local
            )
        else:
            club = conventions.SegmentRotation(
                np.asarray(request.club_rotations, dtype=float),
                np.asarray(request.grip_to_head_local, dtype=float),
            )
        result = rate_of_closure(
            request.times_s,
            club,
            plane,
            handedness=request.handedness,
            impact_time_s=request.impact_time_s,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    degrees = math.degrees(1.0)
    at = result.at_impact
    impact = {
        "handle_twist_deg_s": at.handle_twist_rad_s,
        "swing_plane_deg_s": at.swing_plane_rad_s,
        "closing_deg_s": at.closing_rad_s,
        "figure_8_closing_deg_s": at.figure_8_closing_rad_s,
        "shaft_elevation_deg": at.shaft_elevation_rad,
    }
    series = {
        "handle_twist_deg_s": result.handle_twist_rad_s,
        "swing_plane_deg_s": result.swing_plane_rad_s,
        "closing_deg_s": result.closing_rad_s,
        "figure_8_closing_deg_s": result.figure_8_closing_rad_s,
    }
    return {
        "definitions": "Cheetham (2014); see docs/biomechanics/rate_of_closure.md",
        **{
            name: [_finite_or_none(float(v), degrees) for v in values]
            for name, values in series.items()
        },
        "twist_release_time_s": result.twist_release_time_s,
        "plane_rms_m": plane.rms_m,
        "at_impact": {
            **{name: _finite_or_none(v, degrees) for name, v in impact.items()},
            "twist_to_closing_ratio": at.twist_to_closing_ratio,
        },
    }


router.include_router(_capture_router)
