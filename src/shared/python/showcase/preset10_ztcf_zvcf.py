"""Preset 10 layout and deterministic plans for an injected Blender regenerator."""

from __future__ import annotations

import hashlib
import json
import re
import struct
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np

SCHEMA_VERSION = "1.0"
PRESET_ID = "10_ZTCF_ZVCF_Hand_Forces"
VIDEO_FILENAME = PRESET_ID + ".mp4"
MANIFEST_FILENAME = "preset10_manifest.json"
REPORT_MANIFEST_FILENAME = "preset10_report_manifest.json"
BLENDER_VERSION = "5.1.0"
WIDTH_4K, HEIGHT_4K = 3840, 2160
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_IHDR_HEADER = b"\x00\x00\x00\rIHDR"
MAX_CONFIG_DEPTH = 16
SUPPORTED_DATASETS = ("tour_average", "owner_gears")
Frames = tuple[tuple[str, int], ...]


class Preset10ContractError(ValueError):
    def __init__(self, message: str, *, code: str):
        super().__init__(message)
        self.code = code


def _require(ok: bool, code: str) -> None:
    if not ok:
        raise Preset10ContractError(code, code=code)


@dataclass(frozen=True, slots=True)
class PanelSpec:
    panel_id: str
    column: str
    x_norm: float
    y_norm: float
    w_norm: float
    camera: str
    channel: str
    h_norm: float = 0.5


@dataclass(frozen=True, slots=True)
class VisualEncodingSpec:
    shared_force_scale_n_per_m: float
    ztcf_color: str = "blue"
    ztcf_style: str = "solid"
    zvcf_color: str = "vermilion"
    zvcf_style: str = "dashed"
    left_hand_marker: str = "circled_L"
    right_hand_marker: str = "diamond_R"
    anchor: str = "hand_contact_center"


@dataclass(frozen=True, slots=True)
class Preset10Spec:
    panels: tuple[PanelSpec, ...]
    visual: VisualEncodingSpec
    fps: int
    preset_id: str = PRESET_ID
    blender_version: str = BLENDER_VERSION
    width: int = WIDTH_4K
    height: int = HEIGHT_4K
    video_filename: str = VIDEO_FILENAME
    scene: str = "parkland_fairway"
    timeline_position: str = "bottom_shared"


@dataclass(frozen=True, slots=True)
class FrameSelection:
    dataset: str
    keypoint_frames: Frames
    transition_frames: Frames


@dataclass(frozen=True, slots=True)
class RenderArtifactManifest:
    manifest_id: str
    canonical_json: str
    keypoint_stills: tuple[str, ...]
    transition_stills: tuple[str, ...]
    video_path: str = VIDEO_FILENAME


@dataclass(frozen=True, slots=True)
class RegeneratorPlan:
    command: tuple[str, ...]
    manifest: RenderArtifactManifest
    dry_run: bool
    blender_version: str = BLENDER_VERSION
    manifest_path: Path | None = None


@dataclass(frozen=True, slots=True)
class ReportPackageManifest:
    manifest_id: str
    manifest_path: Path
    canonical_json: str


def _numeric(x: Any) -> None:
    _require(not isinstance(x, (bool, np.bool_)), "BOOL_NOT_NUMERIC")


def build_preset10_spec(
    *,
    width: int = WIDTH_4K,
    height: int = HEIGHT_4K,
    fps: int = 60,
    force_scale_n_per_m: float = 250.0,
) -> Preset10Spec:
    """Build and validate the 4K six-panel Preset 10 render specification.

    Args:
        width: Output frame width in pixels; must equal ``WIDTH_4K``.
        height: Output frame height in pixels; must equal ``HEIGHT_4K``.
        fps: Positive integer frame rate in frames per second.
        force_scale_n_per_m: Positive finite shared force-vector scale in N/m.

    Returns:
        Frozen ``Preset10Spec`` with six panels and shared visual encoding.

    Raises:
        Preset10ContractError: If numeric inputs are bools, non-finite, or out of spec.
    """
    s = force_scale_n_per_m
    for x in (width, height, fps, s):
        _numeric(x)
    _require(
        isinstance(width, int)
        and isinstance(height, int)
        and (width, height) == (WIDTH_4K, HEIGHT_4K),
        "INVALID_DIMENSIONS",
    )
    _require(isinstance(fps, int) and fps > 0, "INVALID_FPS")
    _require(
        isinstance(s, (float, int)) and 0 < s <= sys.float_info.max,
        "INVALID_FORCE_SCALE",
    )
    panels = []
    for name, col, left, w in [
        ("combined", "left_half", 0.0, 0.5),
        ("ztcf", "mid_quarter", 0.5, 0.25),
        ("zvcf", "right_quarter", 0.75, 0.25),
    ]:
        channel = name + "_only" if left else name
        panels.append(
            PanelSpec(name + "_fo", col, left, 0.5, w, "FO_full_club", channel)
        )
        suffix, cam = ("_grip", "grip_closeup") if left else ("_dtl", "DTL_full_club")
        panels.append(PanelSpec(name + suffix, col, left, 0.0, w, cam, channel))
    return Preset10Spec(tuple(panels), VisualEncodingSpec(float(s)), fps)


def _validate_spec(spec: Preset10Spec) -> None:
    scale = spec.visual.shared_force_scale_n_per_m
    expected = build_preset10_spec(
        width=spec.width, height=spec.height, fps=spec.fps, force_scale_n_per_m=scale
    )
    _require(spec == expected, "INVALID_PRESET")


def register_preset10(
    registry: dict[str, Preset10Spec], spec: Preset10Spec | None = None
) -> Preset10Spec:
    """Register Preset 10 idempotently into ``registry`` after validation.

    Args:
        registry: Mutable preset registry keyed by preset ID.
        spec: Optional pre-built ``Preset10Spec``; defaults to ``build_preset10_spec()``.

    Returns:
        Registered ``Preset10Spec`` stored under ``PRESET_ID``.

    Raises:
        Preset10ContractError: If ``spec`` is invalid or conflicts with an existing entry.
    """
    value = spec or build_preset10_spec()
    _validate_spec(value)
    _require(registry.get(PRESET_ID, value) == value, "DUPLICATE_PRESET")
    return registry.setdefault(PRESET_ID, value)


def select_render_frames(
    dataset: str,
    keypoint_map: dict[str, int],
    transition_events: Sequence[dict[str, object]],
    *,
    total_frames: int,
) -> FrameSelection:
    """Validate and canonically order keypoint and transition frames for rendering.

    Args:
        dataset: Dataset identifier; must be in ``SUPPORTED_DATASETS``.
        keypoint_map: Non-empty mapping from safe keypoint label to frame index.
        transition_events: Sequence of transition dicts carrying label/kind and frame index.
        total_frames: Total frame count bounding valid indices ``[0, total_frames)``.

    Returns:
        Frozen ``FrameSelection`` with deterministically sorted frame pairs.

    Raises:
        Preset10ContractError: On unsupported dataset, invalid/out-of-range frame index,
            or unsafe label.
    """
    _require(dataset in SUPPORTED_DATASETS, "INVALID_DATASET")
    _numeric(total_frames)
    _require(isinstance(total_frames, int) and bool(keypoint_map), "FRAME_OUT_OF_RANGE")

    def pair(label: Any, i: Any) -> tuple[str, int]:
        _numeric(i)
        _require(isinstance(i, int) and 0 <= i < total_frames, "FRAME_OUT_OF_RANGE")
        _require(
            isinstance(label, str) and bool(re.fullmatch(r"[\w-]+", label)),
            "UNSAFE_OUTPUT_PATH",
        )
        return label, i

    keys = [pair(k, i) for k, i in keypoint_map.items()]
    events = [
        pair(e.get("label", e.get("kind")), e.get("frame_idx", e.get("frame_index")))
        for e in transition_events
    ]

    def ordered(items: list[tuple[str, int]]) -> Frames:
        return tuple(sorted(set(items), key=lambda x: (x[1], x[0])))

    return FrameSelection(dataset, ordered(keys), ordered(events))


def resolve_safe_output_path(output_root: Path, rel_path: str) -> Path:
    """Resolve ``rel_path`` strictly beneath ``output_root``, blocking traversal or symlinks.

    Args:
        output_root: Root directory under which all render outputs must reside.
        rel_path: Relative output path without anchors, drive prefixes, NULs, or ``..``.

    Returns:
        Resolved absolute ``Path`` strictly inside ``output_root.resolve()``.

    Raises:
        Preset10ContractError: If ``rel_path`` is unsafe or resolves outside ``output_root``.
    """
    path = PureWindowsPath(rel_path)
    _require(
        bool(path.parts)
        and not path.anchor
        and ".." not in path.parts
        and ":" not in rel_path
        and "\0" not in rel_path,
        "UNSAFE_OUTPUT_PATH",
    )
    root = output_root.resolve()
    target = root.joinpath(*path.parts).resolve()
    _require(target != root and target.is_relative_to(root), "SYMLINK_ESCAPE")
    return target


def validate_config_payload(data: Any) -> None:
    """Verify ``data`` is acyclic and does not exceed ``MAX_CONFIG_DEPTH``.

    Args:
        data: Arbitrary JSON-like configuration payload to inspect iteratively.

    Raises:
        Preset10ContractError: If a reference cycle or excessive nesting is detected.
    """
    stack: list[tuple[Any, frozenset[int]]] = [(data, frozenset())]
    while stack:
        obj, parents = stack.pop()
        _require(
            len(parents) <= MAX_CONFIG_DEPTH and id(obj) not in parents,
            "CYCLIC_OR_DEEP_CONFIG",
        )
        if isinstance(obj, (dict, tuple, list)):
            values = obj.values() if isinstance(obj, dict) else obj
            stack.extend((v, parents | {id(obj)}) for v in values)


def _validate_selection(selection: FrameSelection) -> None:
    _require(isinstance(selection, FrameSelection), "INVALID_DATASET")
    _require(selection.dataset in SUPPORTED_DATASETS, "INVALID_DATASET")
    _require(bool(selection.keypoint_frames), "FRAME_OUT_OF_RANGE")
    for label, idx in (*selection.keypoint_frames, *selection.transition_frames):
        _numeric(idx)
        _require(isinstance(idx, int) and idx >= 0, "FRAME_OUT_OF_RANGE")
        _require(
            isinstance(label, str) and bool(re.fullmatch(r"[\w-]+", label)),
            "UNSAFE_OUTPUT_PATH",
        )
    _require(
        len(set(selection.keypoint_frames)) == len(selection.keypoint_frames)
        and len(set(selection.transition_frames)) == len(selection.transition_frames),
        "DUPLICATE_STILL_PATH",
    )


def _validate_regenerator_script(script: Path) -> Path:
    _require(isinstance(script, Path), "INVALID_REGENERATOR_SCRIPT")
    _require("\0" not in str(script), "INVALID_REGENERATOR_SCRIPT")
    resolved = script.resolve()
    _require(
        resolved.is_file() and resolved.suffix.lower() == ".py",
        "INVALID_REGENERATOR_SCRIPT",
    )
    return resolved


def _read_png_4k_and_digest(path: Path) -> str:
    _require(path.is_file(), "REGENERATOR_FAILED")
    with path.open("rb") as stream:
        header = stream.read(24)
        _require(
            len(header) >= 24
            and header[:8] == PNG_SIGNATURE
            and header[8:16] == PNG_IHDR_HEADER,
            "INVALID_4K_DIMENSIONS",
        )
        width, height = struct.unpack(">II", header[16:24])
        _require((width, height) == (WIDTH_4K, HEIGHT_4K), "INVALID_4K_DIMENSIONS")
        stream.seek(0)
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_output_manifest(
    spec: Preset10Spec,
    selection: FrameSelection,
    output_root: Path,
    *,
    extra_config: dict[str, Any] | None = None,
) -> RenderArtifactManifest:
    """Build a deterministic SHA-256 artifact manifest and verify all output paths.

    Args:
        spec: Validated ``Preset10Spec`` for the render.
        selection: Validated ``FrameSelection`` for keypoints and transitions.
        output_root: Root directory checked for safe relative artifact resolution.
        extra_config: Optional acyclic configuration metadata included in the hash.

    Returns:
        Frozen ``RenderArtifactManifest`` with SHA-256 digest and canonical JSON.

    Raises:
        Preset10ContractError: If the spec, selection, config payload, or any output path is invalid.
    """
    _validate_spec(spec)
    _validate_selection(selection)
    validate_config_payload(extra_config)

    def stills(kind: str, frames: Frames) -> tuple[str, ...]:
        return tuple(f"stills/{kind}_{i:04d}_{label}.png" for label, i in frames)

    keys = stills("keypoint", selection.keypoint_frames)
    events = stills("transition", selection.transition_frames)
    for rel in (VIDEO_FILENAME, *keys, *events):
        resolve_safe_output_path(output_root, rel)
    payload = dict(
        schema_version=SCHEMA_VERSION,
        **asdict(spec),
        **asdict(selection),
        video_path=VIDEO_FILENAME,
        keypoint_stills=keys,
        transition_stills=events,
        extra_config=extra_config,
    )
    raw = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return RenderArtifactManifest(
        hashlib.sha256(raw.encode()).hexdigest(), raw, keys, events
    )


def build_report_package_manifest(
    spec: Preset10Spec,
    selection: FrameSelection,
    output_root: Path,
    still_metadata: Mapping[str, Mapping[str, Any]],
    *,
    captions: Mapping[str, str] | None = None,
    extra_config: dict[str, Any] | None = None,
) -> ReportPackageManifest:
    """Build and write a schema v1.0 report manifest for rendered 4K Preset 10 stills.

    Args:
        spec: Validated ``Preset10Spec`` for Preset 10.
        selection: Validated ``FrameSelection`` matching the rendered stills.
        output_root: Directory containing the rendered 4K PNG stills.
        still_metadata: Per-relative-path physics metadata mapping for each still.
        captions: Optional per-relative-path captions; defaults to the still label.
        extra_config: Optional acyclic metadata included in the manifest hash.

    Returns:
        Frozen ``ReportPackageManifest`` consumable by ``preset10_report_adapter``.

    Raises:
        Preset10ContractError: On missing/invalid 4K PNG files or missing metadata.
    """
    plan = build_output_manifest(
        spec, selection, output_root, extra_config=extra_config
    )
    caption_map = captions or {}

    def build_entries(
        kind: str, frames: Frames, rels: tuple[str, ...]
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for (label, _idx), rel in zip(frames, rels, strict=True):
            _require(rel in still_metadata, "MISSING_STILL_METADATA")
            meta = dict(still_metadata[rel])
            validate_config_payload(meta)
            target = resolve_safe_output_path(output_root, rel)
            digest = _read_png_4k_and_digest(target)
            still_id = hashlib.sha256(f"{kind}:{rel}:{digest}".encode()).hexdigest()
            caption = str(caption_map.get(rel, f"{label} ({selection.dataset})"))
            rows.append(
                {
                    "still_id": still_id,
                    "kind": kind,
                    "label": label,
                    "caption": caption,
                    "rel_path": rel,
                    "sha256": digest,
                    "width_px": WIDTH_4K,
                    "height_px": HEIGHT_4K,
                    "metadata": meta,
                }
            )
        return rows

    doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "preset_id": spec.preset_id,
        "blender_version": spec.blender_version,
        "dataset": selection.dataset,
        "fps": spec.fps,
        "width": spec.width,
        "height": spec.height,
        "scene": spec.scene,
        "timeline_position": spec.timeline_position,
        "video_filename": spec.video_filename,
        "video_path": plan.video_path,
        "keypoint_frames": [list(pair) for pair in selection.keypoint_frames],
        "transition_frames": [list(pair) for pair in selection.transition_frames],
        "extra_config": extra_config,
        "keypoint_stills": build_entries(
            "keypoint", selection.keypoint_frames, plan.keypoint_stills
        ),
        "transition_stills": build_entries(
            "transition", selection.transition_frames, plan.transition_stills
        ),
    }
    raw_without_id = json.dumps(
        doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    manifest_id = hashlib.sha256(raw_without_id.encode()).hexdigest()
    final_raw = json.dumps(
        {**doc, "manifest_id": manifest_id},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    manifest_path = resolve_safe_output_path(output_root, REPORT_MANIFEST_FILENAME)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(final_raw, encoding="utf-8")
    return ReportPackageManifest(manifest_id, manifest_path, final_raw)


def wire_regenerator(
    spec: Preset10Spec,
    selection: FrameSelection,
    output_root: Path,
    *,
    regenerator_script: Path,
    dry_run: bool = True,
    runner: Callable[[tuple[str, ...]], int] | None = None,
    extra_config: dict[str, Any] | None = None,
) -> RegeneratorPlan:
    """Build a deterministic Blender command plan and optionally execute an injected runner.

    Args:
        spec: Validated ``Preset10Spec`` for Preset 10.
        selection: Validated ``FrameSelection`` for the dataset.
        output_root: Destination directory passed to the regenerator command.
        regenerator_script: Path to the Blender Python entrypoint passed to ``--python``.
        dry_run: When ``True``, return the plan without writing or invoking ``runner``.
        runner: Callable executing the command tuple and returning an integer exit code.
        extra_config: Optional acyclic configuration metadata hashed into the manifest.

    Returns:
        Frozen ``RegeneratorPlan`` containing the command tuple, artifact manifest, and manifest path.

    Raises:
        Preset10ContractError: If ``dry_run`` is not a ``bool``, inputs/script are invalid,
            ``runner`` is missing or returns a non-zero / bool exit code, or any planned
            artifact is missing or empty after execution when ``dry_run=False``.
    """
    _require(isinstance(dry_run, bool), "INVALID_DRY_RUN")
    script_path = _validate_regenerator_script(regenerator_script)
    manifest = build_output_manifest(
        spec, selection, output_root, extra_config=extra_config
    )
    manifest_path = resolve_safe_output_path(output_root, MANIFEST_FILENAME)
    command = (
        "blender",
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(script_path),
        "--",
        "--preset",
        PRESET_ID,
        "--dataset",
        selection.dataset,
        "--manifest-id",
        manifest.manifest_id,
        "--manifest-path",
        str(manifest_path),
        "--output-root",
        str(output_root.resolve()),
    )
    if not dry_run:
        if runner is None:
            raise Preset10ContractError("REGENERATOR_FAILED", code="REGENERATOR_FAILED")
        planned_paths = [
            resolve_safe_output_path(output_root, rel)
            for rel in (
                manifest.video_path,
                *manifest.keypoint_stills,
                *manifest.transition_stills,
            )
        ]
        for artifact in planned_paths:
            if artifact.is_file():
                artifact.unlink()
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(manifest.canonical_json, encoding="utf-8")
        rc = runner(command)
        _require(not isinstance(rc, (bool, np.bool_)) and rc == 0, "REGENERATOR_FAILED")
        for artifact in planned_paths:
            _require(
                artifact.is_file() and artifact.stat().st_size > 0,
                "REGENERATOR_FAILED",
            )
    return RegeneratorPlan(
        command, manifest, dry_run, BLENDER_VERSION, manifest_path=manifest_path
    )
