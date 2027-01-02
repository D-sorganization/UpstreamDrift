"""The one set of Momentum Visuals controls (#18496, #18508).

The web page, API, MCP tool and command line all build ``MomentumControls`` and
call ``run``. The renderers are imported only when a run starts.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import zipfile
import zlib
from collections.abc import Callable, Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SINGLE_VIEWS: tuple[str, ...] = (
    "torus",
    "tornado",
    "gears",
    "linear",
    "force_torque",
    "side_by_side",
    "surfboard",
    "wrist_wheel",
    "highlight",
    "hide",
    "shoulder_plot",
    "wrist_plot",
)
COMPARE_VIEWS: tuple[str, ...] = (
    "torus",
    "tornado",
    "gears",
    "linear",
    "shoulder_plane",
    "wrist_wheel",
    "connectors",
    "highlight",
)
ALL_VIEWS: tuple[str, ...] = tuple(dict.fromkeys(SINGLE_VIEWS + COMPARE_VIEWS))
LAYOUTS: tuple[str, ...] = ("side", "overlay")
EVENTS: tuple[str, ...] = ("top", "delivery", "impact")
OUTPUT_ENV = "UPSTREAMDRIFT_MOMENTUM_OUTPUT"
_RENDER = "src.shared.python.momentum."
_SWINGS = ("subject", "reference")
_SINGLE_ONLY = ("pose", "payload", "split_payload")
_COMPARE_INPUTS = ("comparison", "subject_pose", "reference_pose")
_COMPARE_ONLY = (*_COMPARE_INPUTS, "layouts", "events", "scale")
_SUFFIXES = {
    "pose": ".npz",
    "payload": ".json",
    "split_payload": ".json",
    "comparison": ".json",
    "subject_pose": ".npz",
    "reference_pose": ".npz",
}


def _pose_times(path: Path) -> list[float]:
    """The pose archive's clock (``t`` seconds per row), or a contract error."""
    import numpy as np

    try:
        with np.load(path, allow_pickle=False) as data:
            times = data["t"]
            if times.ndim != 1:
                raise ValueError(f"t must be one-dimensional, got {times.ndim}-D")
            return [float(value) for value in times]
    # TypeError: a bare .npy file; EOFError: an empty file.
    except (
        EOFError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        zipfile.BadZipFile,
        zlib.error,
    ) as exc:
        raise ValueError(
            f"pose must be an .npz archive carrying a t array: {exc}"
        ) from exc


def _frame_times(document: Mapping[str, Any]) -> list[float]:
    """The ``frames[].time`` seconds of one decoded payload."""
    return [float(frame["time"]) for frame in document["frames"]]


_JSON_ERRORS = (KeyError, OSError, OverflowError, TypeError, ValueError)


def _payload_times(path: Path) -> list[float]:
    """One payload's clock, or a contract error."""
    try:
        return _frame_times(json.loads(path.read_text(encoding="utf-8")))
    except _JSON_ERRORS as exc:
        raise ValueError(
            f"payload must be JSON carrying frames[].time values: {exc}"
        ) from exc


def _comparison_times(path: Path) -> dict[str, list[float]]:
    """Both swings' clocks from a comparison file, or a contract error."""
    try:
        wire = json.loads(path.read_text(encoding="utf-8"))
        return {swing: _frame_times(wire[swing]) for swing in _SWINGS}
    except _JSON_ERRORS as exc:
        raise ValueError(
            "comparison must be JSON carrying subject and reference "
            f"frames[].time values: {exc}"
        ) from exc


def _require_same_clock(name: str, times: list[float], pose_times: list[float]) -> None:
    """One recording means one clock: same rows, same finite times (within 1 us)."""
    # NaN and inf compare False against any tolerance, so refuse them first.
    if not all(map(math.isfinite, [*times, *pose_times])):
        raise ValueError(f"{name} and pose clock times must all be finite")
    if len(times) != len(pose_times) or any(
        abs(value - reference) > 1e-6
        for value, reference in zip(times, pose_times, strict=True)
    ):
        raise ValueError(
            f"{name} clock does not match the pose clock "
            f"({len(times)} payload rows vs {len(pose_times)} pose rows); "
            "give pose and payload from one recording"
        )


class MomentumControls(BaseModel):
    """Every control. With no input files the renderers draw synthetic data."""

    # Keep this docstring short: it is the pinned MCP input-schema description.
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    mode: Literal["single", "compare"] = "single"
    views: list[str] = Field(default_factory=list, description="Empty means all.")
    layouts: list[str] = Field(default_factory=lambda: list(LAYOUTS), min_length=1)
    events: list[str] = Field(default_factory=lambda: list(EVENTS), min_length=1)
    scale: float = Field(default=1.0, gt=0.0, le=1.0)
    clips: list[str] = Field(default_factory=list, description="Views to animate.")
    pose: str = ""
    payload: str = ""
    split_payload: str = ""
    comparison: str = ""
    subject_pose: str = ""
    reference_pose: str = ""
    output_name: str = Field(
        default="momentum", pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
    )

    @model_validator(mode="after")
    def _consistent(self) -> MomentumControls:
        single = self.mode == "single"
        known = SINGLE_VIEWS if single else COMPARE_VIEWS
        for label, chosen, allowed in (
            ("views", self.views, known),
            ("clips", self.clips, known),
            ("layouts", self.layouts, LAYOUTS),
            ("events", self.events, EVENTS),
        ):
            if unknown := sorted(set(chosen) - set(allowed)):
                raise ValueError(f"unknown {label} in {self.mode} mode: {unknown}")
        other = _COMPARE_ONLY if single else _SINGLE_ONLY
        if unused := sorted(set(other) & self.model_fields_set - self._defaulted()):
            raise ValueError(f"{unused} do not apply in {self.mode} mode")
        group = ("pose", "payload") if single else _COMPARE_INPUTS
        if single and self.split_payload and not (self.pose and self.payload):
            raise ValueError(
                "split_payload is a second preset for the pose+payload "
                "recording; give pose, payload and split_payload together"
            )
        if len({bool(getattr(self, name)) for name in group}) > 1:
            raise ValueError(f"give {', '.join(group)} together")
        for name, suffix in _SUFFIXES.items():
            value = getattr(self, name)
            if value and not (value.lower().endswith(suffix) and Path(value).is_file()):
                raise ValueError(f"{name} must be an existing {suffix} file")
        if single and self.pose:
            self._check_single_clocks()
        elif not single and self.comparison:
            self._check_comparison_clocks()
        return self

    def _check_single_clocks(self) -> None:
        """Each payload must share the pose recording's clock.

        ``pose``, ``payload`` and the optional ``split_payload`` are one
        recording. Mixing it with synthetic data, or pairing equal-length
        files from different recordings, is refused here, not at render time.
        """
        pose_times = _pose_times(Path(self.pose))
        for name in ("payload", "split_payload"):
            if value := getattr(self, name):
                _require_same_clock(name, _payload_times(Path(value)), pose_times)

    def _check_comparison_clocks(self) -> None:
        """Each swing's frames must share its own pose recording's clock."""
        clocks = _comparison_times(Path(self.comparison))
        for swing, times in clocks.items():
            pose_times = _pose_times(Path(getattr(self, f"{swing}_pose")))
            _require_same_clock(f"comparison {swing}", times, pose_times)

    def _defaulted(self) -> set[str]:
        """Fields still at their default, as a form sends every field."""
        fields = type(self).model_fields
        return {
            name
            for name, field in fields.items()
            if getattr(self, name) == field.get_default(call_default_factory=True)
        }


Renderer = Callable[[MomentumControls, Path], None]


def _module(name: str) -> Any:
    try:
        return importlib.import_module(_RENDER + name)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"the Momentum Visuals renderer is not installed: {exc.name}"
        ) from exc


def _render_single(request: MomentumControls, out: Path) -> None:
    capture = _module("render.capture")
    pose_module, context = _module("render.pose"), _module("render.context")
    load = _module("render.payload").load_payload
    pose = (
        pose_module.load_pose(Path(request.pose))
        if request.pose
        else pose_module.synthetic_pose()
    )
    payload = load(Path(request.payload)) if request.payload else None
    built = context.Context.build(pose, payload)
    written = capture.capture(built, out, request.views or None)
    if request.split_payload:
        split = context.Context.build(pose, load(Path(request.split_payload)))
        written += capture.capture(split, out, capture.SPLIT_VIEWS, suffix="_split")
    _module("render.layout").contact_sheet(written, columns=3).save(
        out / "contact_sheet.png"
    )
    for view in request.clips:
        capture.clip(built, out / f"{view}.mp4", view)


def _render_compare(request: MomentumControls, out: Path) -> None:
    capture = _module("compare_views.capture")
    if request.comparison:
        wire = json.loads(Path(request.comparison).read_text(encoding="utf-8"))
        load = _module("render.pose").load_pose
        subject = load(Path(request.subject_pose))
        reference = load(Path(request.reference_pose))
    else:
        core = _module("core.compare")
        comparison = core.compare(*core.synthetic_pair())
        wire = core.to_wire(comparison)
        rows = len(comparison.subject.frames)
        subject = reference = _module("render.pose").synthetic_pose(rows)
    pair = _module("compare_views.data").Pair.build(wire, subject, reference)
    capture.capture(
        pair,
        out,
        request.views or None,
        request.layouts,
        events=request.events,
        scale=request.scale,
    )
    for view in request.clips:
        for layout in request.layouts:
            capture.clip(pair, out / f"{view}_{layout}.mp4", view, layout)


def render(request: MomentumControls, out: Path) -> None:
    """Draw the requested stills and clips into ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    draw = _render_single if request.mode == "single" else _render_compare
    draw(request, out)


def output_root() -> Path:
    """Folder that holds every run, set by ``UPSTREAMDRIFT_MOMENTUM_OUTPUT``."""
    return Path(os.environ.get(OUTPUT_ENV) or "momentum_renders").resolve()


def run(
    request: MomentumControls,
    root: Path | None = None,
    *,
    renderer: Renderer | None = None,
) -> Mapping[str, Any]:
    """Publish this render's files and return only their names."""
    out = (root or output_root()) / request.output_name
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as staging:
        folder = Path(staging)
        (renderer or render)(request, folder)
        files = sorted(path.name for path in folder.iterdir() if path.is_file())
        for name in files:
            (folder / name).replace(out / name)
    return {"output_directory": str(out), "files": files}
