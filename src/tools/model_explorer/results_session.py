"""Qt-free results playback state for the Model Explorer (#12878, #12915).

Holds one loaded results archive, the scrub position and the single export
path. The widget delegates here, so playback and export can be tested without
a display and the same code serves every engine. Two kinds of run load
through :meth:`ResultsSession.load`:

* joint-space runs (``q`` on the shared full-body specification, see
  :mod:`.pose_results`), played on the shared-appearance golfer, and
* marker archives (one frame source, one writer: ``motion_matching.export``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.motion_matching.export import export_video
from src.shared.python.motion_matching.video_frame_source import (
    MarkerFrameSource,
    load_marker_frame_source,
)
from src.tools.model_explorer.pose_results import (
    PoseFrameSource,
    engine_title,
    is_pose_results,
    load_pose_frame_source,
)
from src.tools.model_explorer.shaft_summary import (
    OpenSwingShaftSummary,
    format_shaft_label,
    summarize_open_swing_shaft,
)

__all__ = ["ResultsSession", "detect_engine_from_archive"]

_VIDEO_SUFFIXES = (".mp4", ".gif")
FrameSource = MarkerFrameSource | PoseFrameSource
_KNOWN_ENGINES = ("mujoco", "drake", "pinocchio", "opensim", "myosuite", "simscape")


_IGNORED_ENGINE_VALUES = frozenset({"unknown", "engine"})


def _normalized_engine(value: object) -> str | None:
    """Lower-case engine name, or ``None`` for empty or placeholder values."""
    if not value:
        return None
    text = str(value).strip().lower()
    if not text or text in _IGNORED_ENGINE_VALUES:
        return None
    return text


def _npz_text(data: Any, key: str) -> str | None:
    """Engine name stored as a scalar (or first element) under ``key``."""
    val = data[key]
    return _normalized_engine(val.item() if getattr(val, "ndim", 0) == 0 else val[0])


def _json_engine(text: str, *keys: str, metadata: bool = False) -> str | None:
    """First engine name under ``keys`` in a JSON object.

    With ``metadata=True`` a nested ``metadata.engine`` is the last resort.
    """
    try:
        document = json.loads(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(document, dict):
        return None
    candidates = [document.get(key) for key in keys]
    nested = document.get("metadata")
    if metadata and isinstance(nested, dict):
        candidates.append(nested.get("engine"))
    for candidate in candidates:
        if isinstance(candidate, str) and (found := _normalized_engine(candidate)):
            return found
    return None


def _engine_from_npz(target: Path) -> str | None:
    """Engine recorded inside an ``.npz`` archive, in order of authority."""
    try:
        with np.load(target, allow_pickle=False) as data:
            files = set(data.files)
            if "engine" in files and (found := _npz_text(data, "engine")):
                return found
            if "manifest_json" in files and (
                found := _json_engine(
                    str(data["manifest_json"]), "engine", metadata=True
                )
            ):
                return found
            if "manifest" in files and (
                found := _json_engine(
                    str(data["manifest"]), "engine", "reference_engine"
                )
            ):
                return found
            if "backend" in files:
                return _npz_text(data, "backend")
    except (OSError, ValueError):
        return None
    return None


def _engine_from_receipt(target: Path) -> str | None:
    """Engine recorded in a sibling receipt JSON next to the archive."""
    for candidate in (target.with_suffix(".json"), target.parent / "receipt.json"):
        if not candidate.is_file():
            continue
        try:
            text = candidate.read_text(encoding="utf-8")
        except OSError:
            continue
        found = _json_engine(text, "engine", "backend")
        if found is not None:
            return found
    return None


def _engine_in_name(name: str) -> str | None:
    """A known engine name appearing as a ``_``/``-`` separated token."""
    for part in name.lower().replace("-", "_").split("_"):
        if part in _KNOWN_ENGINES:
            return part
    return None


def detect_engine_from_archive(path: str | Path) -> str | None:
    """Extract engine name from an archive's contents, receipts, or metadata.

    Sources are consulted in order: ``.npz`` keys (``engine``,
    ``manifest_json``, ``manifest``, ``backend``), a sibling receipt JSON, then
    a known engine token in the file stem or parent folder name. Placeholder
    values (``unknown``/``engine``) never count.
    """
    target = Path(path)
    if not target.is_file():
        return None
    if target.suffix.lower() == ".npz" and (found := _engine_from_npz(target)):
        return found
    found = _engine_from_receipt(target)
    if found is not None:
        return found
    parent = target.parent
    return _engine_in_name(target.stem) or _engine_in_name(parent.name)


class ResultsSession:
    """A loaded results archive plus its playback cursor.

    Invariant: ``0 <= current_frame < frame_count`` and ``frame_count >= 2``.
    """

    def __init__(self, path: Path, source: FrameSource, engine: str = "engine") -> None:
        if not engine.strip():
            raise ValueError("engine must be a non-empty name")
        self.path = path
        self.engine = engine
        self._source = source
        self._current_frame = 0
        self._playback: Any | None = None
        self._scene_xml: str | None = None
        #: behind-view anchor from :meth:`prepare_scene` (``None``: preset view)
        self._behind_anchor: tuple[float, float, float] | None = None
        #: Shot card summary from :meth:`prepare_scene` (``None``: not built)
        self._shot_summary: Any | None = None
        #: Cached open-swing shaft summary for a joint-space run
        self._shaft_summary: OpenSwingShaftSummary | None = None

    @classmethod
    def load(cls, path: str | Path, engine: str | None = None) -> ResultsSession:
        """Load ``path``; raise ``FileNotFoundError`` or ``VideoSourceError``.

        Joint-space runs take their engine from the run itself; marker
        archives read engine metadata if present or fall back to ``engine``.
        """
        resolved = Path(path)
        if is_pose_results(resolved):
            pose = load_pose_frame_source(resolved)
            return cls(resolved, pose, pose.engine)
        detected = detect_engine_from_archive(resolved)
        chosen_engine = (
            engine
            if (engine is not None and engine != "engine")
            else (detected or "engine")
        )
        return cls(resolved, load_marker_frame_source(resolved), chosen_engine)

    @property
    def markers(self) -> NDArray[np.float64] | None:
        """Current marker trajectories across all frames, shape (n, k, 3), or None."""
        if hasattr(self._source, "markers"):
            return self._source.markers
        return None

    @property
    def pose_source(self) -> PoseFrameSource | None:
        """The joint-space run, or ``None`` for a marker archive."""
        return self._source if isinstance(self._source, PoseFrameSource) else None

    @property
    def title(self) -> str:
        """What is being shown, e.g. ``Swing: matched motion replay (...)``."""
        pose = self.pose_source
        if pose is not None:
            return pose.playback_label
        return f"{engine_title(self.engine)} marker overlay"

    @property
    def frame_count(self) -> int:
        """Total number of frames in the loaded results source."""
        return self._source.frame_count

    @property
    def current_frame(self) -> int:
        """Index of the active playback frame."""
        return self._current_frame

    @property
    def default_video_name(self) -> str:
        """Suggested export file name: the archive stem with ``.mp4``."""
        return f"{self.path.stem}.mp4"

    @property
    def current_time_s(self) -> float:
        """Timestamp in seconds for the active playback frame."""
        return float(self._source.time_s[self._current_frame])

    def scrub(self, index: int) -> None:
        """Move the playback cursor to ``index``.

        Raises:
            ValueError: ``index`` is outside ``[0, frame_count)``.
        """
        if not 0 <= index < self.frame_count:
            raise ValueError(
                f"frame {index} is outside the results (0..{self.frame_count - 1})"
            )
        self._current_frame = index

    def prepare_scene(self) -> None:
        """Build (or read cached) golfer scene, behind anchor and shot (GL-free).

        :meth:`playback` then only creates the renderer. ``ValueError`` for a
        marker archive.
        """
        pose = self.pose_source
        if pose is None:
            raise ValueError("marker archives have no model pose to play back")
        if self._scene_xml is None:
            from src.tools.model_explorer import golfer_playback as golfer
            from src.tools.model_explorer.playback_view import behind_anchor_for
            from src.tools.model_explorer.scene_cache import default_scene_cache

            self._scene_xml, _ = default_scene_cache().get_or_build(
                golfer.golfer_scene_inputs(pose),
                lambda: golfer.build_golfer_scene_xml(pose),
            )
            self._behind_anchor = behind_anchor_for(pose)
        if self._shot_summary is None:
            from src.tools.model_explorer import shot_card_rows

            self._shot_summary = shot_card_rows.summary_for_path(self.path)

    @property
    def shot_summary(self) -> Any | None:
        """The Shot card summary :meth:`prepare_scene` evaluated, or ``None``."""
        return self._shot_summary

    @property
    def shaft_summary(self) -> OpenSwingShaftSummary | None:
        """Open swing's shaft summary (model, flex, stiffness scale), or ``None``.

        Returns ``None`` for a marker archive, which has no model
        specification. For a joint-space run, delegates once to
        :func:`summarize_open_swing_shaft` and caches the immutable result;
        malformed ``stiffness_scale`` values fail closed with
        :class:`PreconditionError`.
        """
        pose = self.pose_source
        if pose is None:
            return None
        if self._shaft_summary is None:
            self._shaft_summary = summarize_open_swing_shaft(pose.spec)
        return self._shaft_summary

    @property
    def shaft_label(self) -> str | None:
        """Formatted open-swing shaft summary for Model Explorer display, or ``None``.

        Delegates to :func:`format_shaft_label` using the shipped settings when
        :attr:`shaft_summary` is available; returns ``None`` for marker archives.
        """
        summary = self.shaft_summary
        if summary is None:
            return None
        return format_shaft_label(summary)

    def scene_is_cached(self) -> bool:
        """True when :meth:`prepare_scene` will read the scene cache, not build.

        ``ValueError`` for a marker archive.
        """
        pose = self.pose_source
        if pose is None:
            raise ValueError("marker archives have no model pose to play back")
        from src.tools.model_explorer.golfer_playback import golfer_scene_inputs
        from src.tools.model_explorer.scene_cache import default_scene_cache

        return default_scene_cache().is_cached(golfer_scene_inputs(pose))

    @property
    def scene_xml(self) -> str | None:
        """The prepared golfer scene MJCF, or ``None`` before :meth:`prepare_scene`."""
        return self._scene_xml

    @property
    def behind_anchor(self) -> tuple[float, float, float] | None:
        """The behind-view anchor from :meth:`prepare_scene` (``None``: preset)."""
        return self._behind_anchor

    def playback(self) -> Any:
        """The shared :class:`GolferPlayback` of a joint-space run (lazy).

        Raises ``ValueError`` for a marker archive (nothing to pose).
        """
        pose = self.pose_source
        if pose is None:
            raise ValueError("marker archives have no model pose to play back")
        if self._playback is None:
            from src.tools.model_explorer.golfer_playback import GolferPlayback

            self._playback = GolferPlayback(pose, scene_xml=self._scene_xml)
            self._playback.behind_anchor_m = self._behind_anchor
        return self._playback

    def export_video(self, out_path: str | Path, *, stride: int = 5) -> Path:
        """Write the whole playback to ``out_path`` (``.mp4`` or ``.gif``).

        Joint-space runs are filmed on the golfer in real time; marker
        archives go through the marker-overlay exporter.

        Raises:
            ValueError: the suffix is neither ``.mp4`` nor ``.gif``.
        """
        target = Path(out_path)
        if target.suffix.lower() not in _VIDEO_SUFFIXES:
            raise ValueError(
                f"Unsupported video format '{target.suffix}'; use .mp4 or .gif"
            )
        if isinstance(self._source, PoseFrameSource):
            return Path(self.playback().export_video(target))
        return export_video(self._source, self.engine, target, stride=stride)

    def close(self) -> None:
        """Release the renderer, if one was created; idempotent."""
        playback, self._playback = self._playback, None
        if playback is not None:
            playback.close()
