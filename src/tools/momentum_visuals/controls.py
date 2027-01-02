"""The one set of Momentum Visuals controls (#18496, #18508).

The web page, API, MCP tool and command line all build ``MomentumControls`` and
call ``run``. The renderers are imported only when a run starts.
"""

from __future__ import annotations

import importlib
import json
import os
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


class MomentumControls(BaseModel):
    """Every control. With no input files the renderers draw synthetic data."""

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
        if len({bool(getattr(self, name)) for name in group}) > 1:
            raise ValueError(f"give {', '.join(group)} together")
        for name, suffix in _SUFFIXES.items():
            value = getattr(self, name)
            if value and not (value.lower().endswith(suffix) and Path(value).is_file()):
                raise ValueError(f"{name} must be an existing {suffix} file")
        return self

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
