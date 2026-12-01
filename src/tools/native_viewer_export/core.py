"""Pure core of the native viewer video export tool (NV-5, #11678).

Everything here is engine-SDK-free: settings, swing inputs, the backend
contract, overlay feeds and the clip-writing loop. Engine backends live in
:mod:`.backends`; each reports ``unavailable_reason()`` so a missing optional
dependency skips cleanly instead of failing.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
import functools
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable
import warnings

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

from src.shared.python.body_part_viz.force_colors import ForceColorScale
from src.shared.python.force_overlay.conversions import restrict_frame
from src.shared.python.force_overlay.glyphs import ForceGlyphStyle, GlyphSet
from src.shared.python.force_overlay.palette import require_ellipsoid_color_mode
from src.shared.python.force_overlay.renderers.meshcat_glyphs import legend_text
from src.shared.python.grip_contact.palm_thumb import PALM_THUMB_LABEL
from src.shared.python.golf_view_presets import (
    VIEW_ORDER,
    get_view_preset,
    tracked_lookats,
)
from src.shared.python.motion_matching.same_input import InputBundle
from src.shared.python.video_timing.frame_schedule import (
    DEFAULT_FPS,
    MAX_SPEED,
    SPEED_VARIANTS,
    FrameSchedule,
    speed_suffix,
)
from src.shared.python.impact_parameters.panel_model import ImpactCard
from src.tools.native_viewer_export.compositor import (
    HudInfo,
    compose_grid,
    draw_colour_key,
    draw_hud,
    draw_view_label,
    event_caption_for_time,
)
from src.tools.native_viewer_export import contact_frame, flight_tracer, replay_mode
from src.tools.native_viewer_export import club_history as club_history_mod
from src.tools.native_viewer_export import model_card, model_card_panel, shot_setup
from src.tools.native_viewer_export import shaft_loads as shaft_load_look
from src.tools.native_viewer_export import ellipsoid_panel as ellipsoid_hud
from src.tools.native_viewer_export import dispersion_traces, flight_inset, hole_view
from src.tools.native_viewer_export.frame_times import write_frame_times
from src.tools.native_viewer_export.behind_camera import look_map, view_lookat
from src.tools.native_viewer_export import impact_factors as factors_panel
from src.tools.native_viewer_export.impact_card import impact_card_for
from src.tools.native_viewer_export.overlay_feed import (  # noqa: F401 - re-export
    BODY_WEIGHT_ARROW_M,
    STANDARD_GRAVITY_M_S2,
    OverlayFeed,
    default_glyph_style,
)
from src.tools.native_viewer_export.shading import shading_colour_key, shading_legend
from src.tools.native_viewer_export.inset_strip import (
    StripRenderer,
    StripSeries,
    grf_series,
    grip_series,
)

if TYPE_CHECKING:
    from src.tools.native_viewer_export.ball import BallPlacement

Image8 = NDArray[np.uint8]
ENGINES = ("drake", "pinocchio", "opensim", "myosuite", "mujoco")
VIEWER_NAMES = {
    "drake": "Drake MeshCat",
    "pinocchio": "Pinocchio MeshcatVisualizer",
    "opensim": "OpenSim simbody-visualizer",
    "myosuite": "MyoSuite MJRenderer arena",
    "mujoco": "MuJoCo Renderer",
}
GRID_VIEW = "2x2"
DEFAULT_SPEEDS = SPEED_VARIANTS
IMPACT_CLIP_SPEED = 0.1
IMPACT_SUFFIX = "_impact"
HQ_SIZE = (1280, 720)
PREVIEW_SIZE = (640, 544)
HQ_CRF = 18
PREVIEW_CRF = 23
MAX_CRF = 51
#: Smooth-playback budget (#16082 D1): one video frame may advance the swing
#: by at most this many seconds, so playback never reads as a jumpy slideshow.
SMOOTH_PLAYBACK_MAX_DT_S = 1.0 / 60.0

ELLIPSOID_KINDS: tuple[str, ...] = (
    "mobility",
    "effective-mass",
    "acceleration-capacity",
    "force-capacity",
)
DEFAULT_ELLIPSOID_SCALE: str = "auto"


def parse_ellipsoid_scale(text: str) -> str:
    """Parse --ellipsoid-scale {auto,fixed:<m>} (raises ValueError)."""
    cleaned = str(text).strip()
    if cleaned == "auto":
        return "auto"
    if cleaned.startswith("fixed:"):
        raw = cleaned[len("fixed:") :].strip()
        bad = f"--ellipsoid-scale fixed:<m> requires a positive finite number of metres, got {text!r}"
        try:
            val = float(raw)
        except ValueError:
            raise ValueError(bad) from None
        if not (math.isfinite(val) and val > 0.0):
            raise ValueError(bad)
        return f"fixed:{val:g}"
    raise ValueError(f"--ellipsoid-scale must be 'auto' or 'fixed:<m>', got {text!r}")


class BackendUnavailable(RuntimeError):
    """A backend's optional dependency or runtime is missing."""


@dataclass(frozen=True)
class ExportSettings:
    """Rendering options shared by every backend.

    Playback is time-based: video frame ``j`` shows the swing at
    ``t0 + j * speed / fps`` for each of ``speeds`` (one clip set per speed,
    suffixed ``_1x``, ``_0p5x``). The default is the 1280x720 high-quality
    preset (libx264, yuv420p, CRF 18); :meth:`preview` keeps 640x544.
    ``impact_window_s`` adds a clip of that many seconds centred on impact at
    ``impact_speed``. ``stride`` is a deprecated alias for one fixed index step.

    Preconditions are validated on construction (``ValueError``).
    """

    views: tuple[str, ...] = VIEW_ORDER
    width: int = HQ_SIZE[0]
    height: int = HQ_SIZE[1]
    fps: int = int(DEFAULT_FPS)
    speeds: tuple[float, ...] = DEFAULT_SPEEDS
    stride: int | None = None
    crf: int = HQ_CRF
    impact_time_s: float | None = None
    impact_window_s: float | None = None
    impact_speed: float = IMPACT_CLIP_SPEED
    overlays: bool = True
    multiview: bool = True
    hud: bool = True  # False: clean frames, no view label or HUD text
    impact_card: bool = True  # GCV-17 card from the impact frame on (needs hud)
    #: GCV-19 inset plot strip with a time cursor (GRF in BW and CoP; with ``grip``
    #: the net grip force and couple instead); needs the overlay feed
    inset_strip: bool = False
    #: fixed-size impact factors panel on every frame, frozen from impact on
    #: (an ``impact_factors.FactorSettings``; ``None`` = off; replaces the card)
    impact_factors: Any = None
    ball: bool = True  # decorative golf ball until impact (GCV-13, #11719)
    #: ball flight with a shot tracer from impact on, the clip held until the
    #: ball lands (a ``flight_tracer.TracerSettings``; ``None`` = off)
    ball_flight: Any = None
    speed_unit: str | None = None  # card/panel speed unit (None: units settings)
    grip: bool = False  # hands/grip overlay (GCV-10); hands_closeup tracks it
    lookat_m: tuple[float, float, float] = (1.0, 0.0, 0.9)
    distance_m: float | None = None
    lookat_explicit: bool = False  # lookat_m beats the automatic look-at
    lookat_height_m: float | None = None  # replaces only the automatic height
    behind_anchor_m: tuple[float, float, float] | None = None  # behind views
    #: resolved appearance-v1 document (``resolve_appearance``: CLI override, then
    #: document / sidecar, then contract defaults); ``None`` = contract defaults
    appearance: dict[str, Any] | None = None
    #: tension/compression segment shading (MuJoCo viewer); ``None`` or a disabled
    #: scale leaves the segments unshaded. Needs ``overlays`` (the axial loads
    #: ride on the overlay frames).
    shading: ForceColorScale | None = None
    force_vectors: bool = True  # straight joint/contact force arrows
    torque_vectors: bool = True  # curling joint torque arcs
    #: allocated trail-palm-on-lead-thumb normal force arrow (HRG-H1, #13189);
    #: independent of the force and torque vectors, needs ``overlays``
    palm_thumb_force: bool = False
    #: whole-system interface capability and mobility ellipsoids (CAP-6, #14038, #14046)
    interface_ellipsoids: tuple[str, ...] = ()
    ellipsoid_scale: str = DEFAULT_ELLIPSOID_SCALE
    drift_arrow: bool = False
    #: optional HUD swing event caption line (HRG-E4, #13175); off by default
    event_captions: bool = False
    #: kinematic closure mode for hand mobility ellipsoids (HCM-3, #14004)
    hand_mobility_mode: str = "constrained"
    #: segment intersection points for whole-body mobility (HCM-5, #14006)
    mobility_points: str = "hands"
    max_mobility_points: int = 8
    mobility_condition_cutoff: float | None = None
    #: ellipsoid colour encodes the point (default) or the kind (#15150)
    ellipsoid_color_by: str = "point"
    ellipsoid_panel: Any = None  # ``PanelSettings``; ``None``: packaged file
    lighting: Any = None  # MuJoCo scene ``LightingSettings``; ``None``: studio
    #: a vector flag was passed: a kinematic replay still draws vectors
    vectors_requested: bool = False
    #: video frames the frame on the contact instant is repeated (#15150);
    #: ``None``: the ``contact_frame_settings.json`` default of the clip kind
    contact_hold_frames: int | None = None
    #: opt-in shot setup, see ``shot_setup`` (club roll in the hands, ball shift)
    club_roll_in_hands_deg: float = 0.0
    ball_position_shift_m: float = 0.0
    shot_shape: str | None = None  # straight | draw | fade: solves the roll
    #: model card panel in the clip (#15150 E2); default from its settings file
    model_card_panel: bool = field(default_factory=model_card_panel.default_enabled)
    #: shaft loads (``bending``, ``shear``, ``None``: off) and part (#15150 Z9c)
    shaft_loads: str | None = None
    shaft_loads_part: str = shaft_load_look.PARTS[0]
    #: zero-gap clubhead trace ribbon and stroboscopic frozen-shaft history
    #: (a ``club_history.ClubHistorySettings``; ``None`` = off; #16082 PR-D1)
    club_history: Any = None
    #: distinct FSP / ISP plane discs (a ``swing_planes.PlaneOverlaySettings``;
    #: ``None`` = off; #16082 PR-D1)
    swing_planes: Any = None
    #: synced mocap reference overlay ``.npz`` path (``None`` = off; #16082 PR-D1)
    mocap_overlay: str | None = None
    closed_loop_grip: bool = False
    #: sidecar path for the per-frame QC telemetry of a strict export (#16109);
    #: the runner sets it only for the MuJoCo engine, and only the first (base
    #: speed) clip plan renders with it, so one export run records one sidecar
    telemetry_path: str | Path | None = None
    #: observed strict-wiring flags (``StrictWiringReport.to_flags()``) stamped
    #: into every telemetry frame (#16109); ``None`` = no strict gate ran
    strict_wiring_flags: Mapping[str, bool | str] | None = None

    @property
    def shading_enabled(self) -> bool:
        """True when segments are shaded in this export."""
        return self.overlays and self.shading is not None and self.shading.enabled

    @classmethod
    def preview(cls, **overrides: Any) -> ExportSettings:
        """The small 640x544 preview preset (CRF 23)."""
        base: dict[str, Any] = {
            "width": PREVIEW_SIZE[0],
            "height": PREVIEW_SIZE[1],
            "crf": PREVIEW_CRF,
        }
        return cls(**{**base, **overrides})

    def _validate_clips(self) -> None:
        if not self.speeds and self.impact_window_s is None:
            raise ValueError("speeds must not be empty (or set impact_window_s)")
        for speed in (*self.speeds, self.impact_speed):
            if not (math.isfinite(speed) and 0.0 < speed <= MAX_SPEED):
                raise ValueError(f"speeds must lie in (0, {MAX_SPEED:g}], got {speed}")
        if len({speed_suffix(v) for v in self.speeds}) != len(self.speeds):
            raise ValueError("speeds must be unique")
        if not 0 <= self.crf <= MAX_CRF:
            raise ValueError(f"crf must lie in [0, {MAX_CRF}]")
        for name in ("impact_time_s", "impact_window_s"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.impact_window_s is not None and self.impact_window_s <= 0.0:
            raise ValueError("impact_window_s must be positive")
        if self.contact_hold_frames is not None:
            contact_frame.hold_count(self.contact_hold_frames, windowed=False)

    def __post_init__(self) -> None:
        if not self.views:
            raise ValueError("views must not be empty")
        for name in self.views:
            get_view_preset(name)
        if len(set(self.views)) != len(self.views):
            raise ValueError("views must be unique")
        for field_name in ("width", "height", "fps"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{field_name} must be a positive integer")
        if self.stride is not None:
            if not isinstance(self.stride, int) or self.stride < 1:
                raise ValueError("stride must be a positive integer")
            warnings.warn(
                "ExportSettings.stride is deprecated: playback is time-based now; "
                "use speeds and fps",
                DeprecationWarning,
                stacklevel=3,
            )
        self._validate_clips()
        shot_setup.validate_shot_setup(
            self.club_roll_in_hands_deg, self.ball_position_shift_m, self.shot_shape
        )
        shaft_load_look.validate(self.shaft_loads, self.shaft_loads_part, self.overlays)
        if len(self.lookat_m) != 3 or not all(math.isfinite(v) for v in self.lookat_m):
            raise ValueError("lookat_m must be three finite numbers")
        if self.distance_m is not None and not (
            math.isfinite(self.distance_m) and self.distance_m > 0.0
        ):
            raise ValueError("distance_m must be positive and finite")
        if self.multiview and len(self.views) != 4:
            raise ValueError("the 2x2 grid needs exactly four views")
        if self.shading is not None and not isinstance(self.shading, ForceColorScale):
            raise TypeError("shading must be a ForceColorScale or None")
        for flag in (
            "force_vectors",
            "torque_vectors",
            "palm_thumb_force",
            "drift_arrow",
            "event_captions",
            "model_card_panel",
        ):
            if not isinstance(getattr(self, flag), bool):
                raise TypeError(f"{flag} must be bool")
        if self.palm_thumb_force and not self.overlays:
            raise ValueError("palm_thumb_force needs overlays (omit --no-overlay)")
        if not isinstance(self.interface_ellipsoids, (tuple, list)):
            raise TypeError("interface_ellipsoids must be a sequence of strings")
        for kind in self.interface_ellipsoids:
            if not isinstance(kind, str) or kind not in ELLIPSOID_KINDS:
                raise ValueError(
                    f"interface_ellipsoids items must be in {ELLIPSOID_KINDS}, got {kind!r}"
                )
        parse_ellipsoid_scale(self.ellipsoid_scale)
        if self.interface_ellipsoids and not self.overlays:
            raise ValueError(
                "interface_ellipsoids requires overlays=True (omit --no-overlay)"
            )
        if self.drift_arrow and not self.overlays:
            raise ValueError("drift_arrow requires overlays=True (omit --no-overlay)")
        if self.hand_mobility_mode not in ("constrained", "unconstrained"):
            raise ValueError(
                f"hand_mobility_mode must be 'constrained' or 'unconstrained', got {self.hand_mobility_mode!r}"
            )
        if not isinstance(self.mobility_points, str):
            raise TypeError("mobility_points must be a str")
        if self.max_mobility_points < 1:
            raise ValueError("max_mobility_points must be a positive integer")
        if (
            self.mobility_condition_cutoff is not None
            and self.mobility_condition_cutoff <= 0.0
        ):
            raise ValueError("mobility_condition_cutoff must be positive")
        require_ellipsoid_color_mode(self.ellipsoid_color_by)
        if self.telemetry_path is not None and not isinstance(
            self.telemetry_path, (str, Path)
        ):
            raise TypeError("telemetry_path must be a path or None")
        if self.strict_wiring_flags is not None and not isinstance(
            self.strict_wiring_flags, Mapping
        ):
            raise TypeError("strict_wiring_flags must be a mapping or None")
        self._validate_club_history()

    def _validate_club_history(self) -> None:
        """Types and couplings of the #16082 PR-D1 displays (``ValueError``)."""
        if self.club_history is not None and not hasattr(self.club_history, "to_dict"):
            raise TypeError("club_history must be a ClubHistorySettings or None")
        if self.swing_planes is not None and not hasattr(self.swing_planes, "to_dict"):
            raise TypeError("swing_planes must be a PlaneOverlaySettings or None")
        if self.mocap_overlay is not None:
            if not isinstance(self.mocap_overlay, str) or not self.mocap_overlay:
                raise ValueError(
                    "mocap_overlay must be a non-empty path string or None"
                )

    def playback_dt_s(self, speed: float) -> float:
        """Seconds of swing shown by one video frame at ``speed``."""
        return float(speed) / float(self.fps)

    def effective_speeds(self, dt_s: float) -> tuple[float, ...]:
        """Speeds to export; a deprecated ``stride`` maps to its equivalent speed."""
        if self.stride is None:
            return self.speeds
        speed = self.stride * dt_s * self.fps
        if not 0.0 < speed <= MAX_SPEED:
            raise ValueError(
                f"stride {self.stride} at {self.fps} fps is {speed:.2f}x playback; "
                f"speeds must lie in (0, {MAX_SPEED:g}]"
            )
        return (speed,)


@functools.lru_cache(maxsize=8)
def _hand_source(
    spec_bytes: bytes,
    torque_limit_source: str | None = None,
    engine: str = "mujoco",
) -> Any:
    """Cached capability/mobility source of a specification (compiled once per export).

    Dispatches to the requested engine's capability source when available (#14005, #14049),
    falling back to MuJoCo. The cache key includes ``torque_limit_source`` and ``engine``
    so alternate engines and limits compile distinct instances.
    """
    if engine == "pinocchio":
        try:
            from src.engines.physics_engines.pinocchio.python.force_adapter import (
                PinocchioCapabilitySource,
            )

            limits = (
                torque_limit_source
                if isinstance(torque_limit_source, Mapping)
                else None
            )
            return PinocchioCapabilitySource(spec_bytes, torque_limits=limits)
        except (ImportError, AttributeError, ValueError, RuntimeError) as exc:
            logger.warning(
                "PinocchioCapabilitySource unavailable for hand mobility; falling back to MuJoCo: %s",
                exc,
            )
    elif engine == "drake":
        try:
            from src.engines.physics_engines.drake.python.force_adapter import (
                DrakeCapabilitySource,
            )

            limits = (
                torque_limit_source
                if isinstance(torque_limit_source, Mapping)
                else None
            )
            return DrakeCapabilitySource(spec_bytes, torque_limits=limits)
        except (ImportError, AttributeError, ValueError, RuntimeError) as exc:
            logger.warning(
                "DrakeCapabilitySource unavailable for hand mobility; falling back to MuJoCo: %s",
                exc,
            )

    try:
        from src.engines.physics_engines.mujoco.python.hand_mobility import (
            HandMobilitySource,
        )
    except ImportError as exc:
        raise BackendUnavailable(f"mujoco is not available: {exc}") from exc
    return HandMobilitySource(spec_bytes)


@dataclass(frozen=True)
class SwingInput:
    """A same-input bundle plus the engine rollout states to display."""

    bundle: InputBundle
    q: NDArray[np.float64]
    swing: str
    club: str
    rollout_engine: str
    sample_times_s: tuple[float, ...] | None = None  # set on resampled swings
    ball: BallPlacement | None = None  # decorative ball, set once per export
    v: NDArray[np.float64] | None = None
    #: world ball centre per clip position once the modelled flight is on,
    #: ``None`` where the ball is not flying (visible launch, #16082 PR-D1)
    flight_ball_m: list[list[float] | None] | None = None

    @property
    def reference_shape(self) -> tuple[int, ...]:
        """Shape the rollout ``q`` must match (the bundle reference)."""
        reference = self.bundle.reference_q
        if self.sample_times_s is not None:
            return (len(self.sample_times_s), int(reference.shape[1]))
        return tuple(reference.shape)

    def __post_init__(self) -> None:
        expected = self.reference_shape
        if self.q.shape != expected:
            raise ValueError(f"rollout q has shape {self.q.shape}, expected {expected}")
        if not np.isfinite(self.q).all():
            raise ValueError("rollout q must be finite")
        if self.v is not None:
            if self.v.shape != expected:
                raise ValueError(
                    f"rollout v has shape {self.v.shape}, expected {expected}"
                )
            if not np.isfinite(self.v).all():
                raise ValueError("rollout v must be finite")

    def hand_mobility_at(
        self,
        index: int,
        mode: str = "constrained",
        torque_limit_source: str | None = None,
        engine: str | None = None,
    ) -> dict[str, Any]:
        """Lead/trail ``HandMobility`` at state ``index`` (#14004, #14005, #14043).

        Uses ``engine``'s native capability source if provided (defaulting to the
        swing's ``rollout_engine`` or MuJoCo).

        Raises ``BackendUnavailable`` if no engine is available, ``ValueError`` on a bad
        ``index`` or ``mode``.
        """
        if not 0 <= index < self.n_states:
            raise ValueError(f"index {index} outside 0..{self.n_states - 1}")
        v_idx = self.v[index] if self.v is not None else None
        target_engine = engine or self.rollout_engine or "mujoco"
        source = _hand_source(
            self.bundle.spec_bytes,
            torque_limit_source=torque_limit_source,
            engine=target_engine,
        )
        try:
            return source.hand_mobility(self.q[index], v=v_idx, mode=mode)
        except TypeError:
            return source.hand_mobility(self.q[index], mode=mode)

    def segment_mobility_at(
        self,
        index: int,
        points: Sequence[Any] | None = None,
        mode: str = "constrained",
        torque_limit_source: str | None = None,
        engine: str | None = None,
    ) -> dict[str, Any]:
        """Mobility at state ``index`` for declarative ``points`` (HCM-5, #14006)."""
        if not 0 <= index < self.n_states:
            raise ValueError(f"index {index} outside 0..{self.n_states - 1}")
        if points is None:
            return self.hand_mobility_at(
                index, mode=mode, torque_limit_source=torque_limit_source, engine=engine
            )
        v_idx = self.v[index] if self.v is not None else None
        src = _hand_source(
            self.bundle.spec_bytes,
            torque_limit_source=torque_limit_source,
            engine=engine or self.rollout_engine or "mujoco",
        )
        if not hasattr(src, "segment_mobility"):
            from src.engines.physics_engines.mujoco.python.hand_mobility import (
                HandMobilitySource,
            )

            src = HandMobilitySource(self.bundle.spec_bytes)
        return src.segment_mobility(points, self.q[index], v=v_idx, mode=mode)

    @property
    def n_states(self) -> int:
        """Number of rollout states this swing carries."""
        return int(self.q.shape[0])

    def time_s(self, index: int) -> float:
        """Swing time of state ``index`` (resampled clip time when set)."""
        if self.sample_times_s is not None:
            return float(self.sample_times_s[index])
        return float(index * self.bundle.dt_s)

    @property
    def source_times_s(self) -> NDArray[np.float64]:
        """Swing time of every state of the original (unresampled) rollout."""
        return np.arange(self._source_steps(), dtype=float) * self.bundle.dt_s

    def grip_midpoint_at(self, index: int) -> tuple[float, float, float]:
        """World grip midpoint at state ``index`` from the club pose (kinematic).

        Raises ``ValueError`` when the specification has no club and
        ``BackendUnavailable`` when MuJoCo is missing.
        """
        try:
            model = _club_pose_model(self.bundle.spec_bytes)
        except ImportError as exc:
            raise BackendUnavailable(
                f"mujoco is not available for the hands close-up: {exc}"
            ) from exc
        coords = dict(
            zip(self.bundle.coordinate_order, map(float, self.q[index]), strict=True)
        )
        point = model.grip_midpoint_world(coords)
        return (float(point[0]), float(point[1]), float(point[2]))

    def _source_steps(self) -> int:
        reference = self.bundle.reference_q
        return int(reference.shape[0])

    def _provenance_value(self, key: str) -> Any:
        provenance = self.bundle.provenance
        return provenance.get(key)

    @property
    def has_impact_provenance(self) -> bool:
        """Whether the bundle records an impact time."""
        return self._provenance_value("impact_time_s") is not None

    @property
    def impact_time_s(self) -> float:
        """Bundle ``provenance['impact_time_s']`` when present, else the last sample."""
        value = self._provenance_value("impact_time_s")
        return float(value) if value is not None else float(self.source_times_s[-1])


def load_swing_input(
    bundle_path: Path,
    rollout_path: Path | None = None,
    *,
    swing: str,
    club: str,
    rollout_engine: str = "reference",
) -> SwingInput:
    """Load a bundle and optionally an engine rollout ``.npz`` holding ``q``."""
    bundle = InputBundle.load(Path(bundle_path))
    v: NDArray[np.float64] | None = None
    if rollout_path is None:
        q = bundle.reference_q
        v = bundle.reference_v
        rollout_engine = bundle.reference_engine
    else:
        with np.load(Path(rollout_path)) as data:
            if "q" not in data.files:
                raise ValueError(f"{rollout_path} has no 'q' array")
            q = np.asarray(data["q"], dtype=float)
            if "v" in data.files:
                v = np.asarray(data["v"], dtype=float)
    return SwingInput(bundle, q, swing, club, rollout_engine, v=v)


def load_receipt_rollout(
    receipt_path: Path, bundle: InputBundle
) -> tuple[NDArray[np.float64], str]:
    """Rollout states and engine of a same-input receipt (``.json`` + ``.npz``).

    The receipt must describe ``bundle`` (matching spec hash) and a sibling
    ``.npz`` with the same stem must hold ``q``. Raises ``ValueError`` /
    ``FileNotFoundError`` otherwise.
    """
    import json

    receipt_path = Path(receipt_path)
    doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not str(doc.get("schema", "")).startswith("same-input-"):
        raise ValueError(f"{receipt_path} is not a same-input receipt")
    if doc.get("bundle", {}).get("spec_sha256") != bundle.spec_sha256:
        raise ValueError(f"{receipt_path} was produced from a different specification")
    npz = receipt_path.with_suffix(".npz")
    with np.load(npz) as data:
        if "q" not in data.files:
            raise ValueError(f"{npz} has no 'q' array")
        q = np.asarray(data["q"], dtype=float)
    return q, str(doc.get("engine", "unknown"))


def frame_indices(n_states: int, stride: int) -> list[int]:
    """State indices to render: every ``stride``-th state, always ending on the last."""
    if n_states < 1 or stride < 1:
        raise ValueError("n_states and stride must be positive")
    idx = list(range(0, n_states, stride))
    if idx[-1] != n_states - 1 and n_states - 1 - idx[-1] >= stride // 2:
        idx.append(n_states - 1)
    return idx


@functools.lru_cache(maxsize=4)
def _club_pose_model(spec_bytes: bytes) -> Any:
    from src.tools.native_viewer_export.club_pose import ClubPoseModel

    return ClubPoseModel(spec_bytes)


def view_lookats(
    settings: ExportSettings, indices: Sequence[int], swing: Any
) -> dict[str, list[tuple[float, float, float]]]:
    """Look-at per view and frame (``indices`` order): ``hands_closeup`` follows the
    kinematic grip midpoint, a fixed view is ``view_lookat`` (sideways if behind).

    Raises ``ValueError`` if a tracking view is requested for a specification
    without a club.
    """
    focus: list[tuple[float, float, float] | None] | None = None
    out: dict[str, list[tuple[float, float, float]]] = {}
    for name in settings.views:
        preset = get_view_preset(name)
        if preset.tracks is not None and focus is None:
            try:
                focus = [swing.grip_midpoint_at(k) for k in indices]
            except ValueError as exc:
                raise ValueError(
                    f"the {name} view tracks the grip and needs a club pose: {exc}"
                ) from exc
        out[name] = tracked_lookats(
            preset,
            view_lookat(name, settings),
            focus if focus is not None else [None] * len(indices),
        )
    return out


@runtime_checkable
class NativeBackend(Protocol):
    """One engine's native viewer."""

    engine: str

    def unavailable_reason(self) -> str | None:
        """``None`` when ready, else why this backend cannot run here."""

    def render(
        self,
        swing: SwingInput,
        settings: ExportSettings,
        indices: Sequence[int],
        overlay: OverlayFeed | None,
    ) -> Iterator[dict[str, Image8]]:
        """Yield ``{view name: RGB frame}`` for every state index in order."""


class ClipWriter(Protocol):
    """Minimal video-writer surface the exporter drives."""

    def append_data(self, frame: Image8) -> None:
        """Queue one RGB frame."""

    def close(self) -> None:
        """Flush and close the clip."""


WriterFactory = Callable[[Path, int], ClipWriter]


def imageio_writer(path: Path, fps: float, crf: int = HQ_CRF) -> ClipWriter:
    """Default clip writer: libx264, ``yuv420p``, constant rate factor ``crf``."""
    import imageio.v2 as imageio

    return imageio.get_writer(  # type: ignore[no-any-return]
        str(path),
        fps=fps,
        codec="libx264",
        quality=None,
        pixelformat="yuv420p",
        macro_block_size=8,
        output_params=["-crf", str(crf), "-preset", "medium"],
    )


@dataclass(frozen=True)
class ExportResult:
    """Outcome of one engine export.

    ``paths`` is keyed ``<view><suffix>`` (``face_on_1x``, ``2x2_0p5x``);
    ``frames`` counts the first clip set and ``frames_by_suffix`` every set.
    """

    engine: str
    paths: dict[str, Path]
    frames: int
    skipped_reason: str | None = None
    glyph_counts: tuple[int, ...] = ()
    frames_by_suffix: dict[str, int] = field(default_factory=dict)
    grip_json: Path | None = None  # grip plot payload (GCV-10), when enabled
    #: impact card record (``ImpactCard.to_dict()``) or the reason it is unavailable
    impact_card: dict[str, Any] | str | None = None
    #: ball provenance: placement dict, or {'unavailable': reason}; None if disabled
    ball: dict[str, Any] | None = None
    flight: dict[str, Any] | None = None  # SI flight values + display unit names
    #: inset strip record (``StripSeries.record()``) or the reason it is
    #: unavailable; None when the strip is off
    inset_strip: dict[str, Any] | str | None = None
    #: how the motion was produced (``ReplayMode`` value), written to the manifest
    replay_mode: str = "unknown_replay_mode"
    #: ``ModelCard.to_dict()`` of the clip (#15150 E2), written to the manifest
    model_card: dict[str, Any] | None = None

    @property
    def skipped(self) -> bool:
        """True when nothing rendered because the backend reported a reason."""
        return self.skipped_reason is not None


def clip_name(swing: SwingInput, engine: str, view: str, suffix: str = "") -> str:
    """File name of one clip: ``<swing>_<engine>_<view><suffix>.mp4``."""
    return f"{swing.swing}_{engine}_{view}{suffix}.mp4"


@dataclass(frozen=True)
class ClipPlan:
    """One clip set: playback ``speed`` over an optional swing ``window``."""

    suffix: str
    speed: float
    window: tuple[float, float] | None = None


def impact_time_s(swing: SwingInput, settings: ExportSettings) -> float:
    """Impact time: the explicit setting, else the bundle provenance, else the end."""
    if settings.impact_time_s is not None:
        return settings.impact_time_s
    return swing.impact_time_s


def clip_plans(swing: SwingInput, settings: ExportSettings) -> list[ClipPlan]:
    """Clip sets to render: one per speed, plus the optional impact-window clip."""
    plans = [
        ClipPlan(speed_suffix(v), v)
        for v in settings.effective_speeds(swing.bundle.dt_s)
    ]
    if settings.impact_window_s is not None:
        centre, half = impact_time_s(swing, settings), settings.impact_window_s / 2.0
        plans.append(
            ClipPlan(
                IMPACT_SUFFIX + speed_suffix(settings.impact_speed),
                settings.impact_speed,
                (centre - half, centre + half),
            )
        )
    return plans


def playback_warnings(
    settings: ExportSettings, plans: Sequence[ClipPlan]
) -> tuple[str, ...]:
    """One line per clip whose swing-time frame step exceeds 1/60 s (#16082 D1).

    The default export is smooth (60 fps at every default speed); a coarse
    ``--fps`` with a fast playback can still advance the swing faster than
    the smooth-playback budget, and the run then says so instead of quietly
    shipping a jumpy clip.
    """
    slow = [
        plan
        for plan in plans
        if settings.playback_dt_s(plan.speed) > SMOOTH_PLAYBACK_MAX_DT_S + 1e-12
    ]
    return tuple(
        f"clip {plan.suffix} shows {settings.playback_dt_s(plan.speed):.4f} s of "
        f"swing per frame, over the smooth-playback budget 1/60 s "
        f"(raise --fps or lower the speed)"
        for plan in slow
    )


def _resampled(
    swing: SwingInput,
    feed: OverlayFeed | None,
    settings: ExportSettings,
    plan: ClipPlan,
) -> tuple[SwingInput, OverlayFeed | None]:
    """Swing re-sampled at the plan's frame times, with a matching overlay feed.

    Poses are interpolated; force glyphs come from the nearest source sample
    (forces are not interpolated) and ellipsoids from the frame's own pose.
    """
    known = settings.impact_time_s is not None or swing.has_impact_provenance
    contact = impact_time_s(swing, settings) if known else None
    schedule = FrameSchedule(
        swing.source_times_s,
        settings.fps,
        plan.speed,
        plan.window,
        extra_times_s=() if contact is None else (contact,),
    )
    times = schedule.sample_times_s
    hold = contact_frame.hold_count(
        settings.contact_hold_frames, windowed=plan.window is not None
    )
    rows = contact_frame.hold_order(times, contact, hold)  # contact frame held
    nearest = schedule.nearest_indices()[rows]
    resampled = replace(
        swing,
        q=schedule.interpolate(swing.q)[rows],
        v=schedule.interpolate(swing.v)[rows] if swing.v is not None else None,
        sample_times_s=tuple(float(t) for t in times[rows]),
    )
    if feed is None:
        return resampled, None
    return resampled, feed.following(resampled, lambda i: int(nearest[i]))


def _strip_outcome(
    swing: SwingInput, settings: ExportSettings, feed: OverlayFeed | None
) -> StripSeries | str | None:
    """The swing's inset strip series (computed once), a reason, or None if off.

    The curves come from the SOURCE samples of ``feed`` (not the resampled clip
    frames). ``settings.grip`` selects the grip strip, else the GRF strip.
    """
    if not settings.inset_strip:
        return None
    times = swing.source_times_s
    impact = impact_time_s(swing, settings)
    build = grip_series if settings.grip else grf_series
    if feed is None:
        return "inset strip unavailable: overlays are disabled"
    return build(feed, int(times.size), times, impact)


@dataclass(frozen=True)
class ClipOverlays:
    """Optional per-frame HUD overlays (impact card, synchronised strip)."""

    flight: flight_tracer.FlightPlayback | None = None
    card: ImpactCard | None = None
    strip: StripRenderer | None = None
    factors: factors_panel.FactorsPanel | None = None
    ellipsoids: ellipsoid_hud.EllipsoidPanel | None = None
    card_panel: model_card_panel.ModelCardPanel | None = None


def _swing_event_caption(swing: SwingInput, time_s: float, impact_s: float) -> str:
    """Resolve the HUD event caption at ``time_s`` from provenance or swing timing."""
    provenance = swing.bundle.provenance
    for key in ("event_table", "anatomical_event_table", "events"):
        candidate = provenance.get(key)
        if isinstance(candidate, Mapping):
            return event_caption_for_time(time_s, candidate)
    end_s = (
        float(swing.source_times_s[-1])
        if swing.source_times_s.size
        else max(time_s, impact_s)
    )
    fallback: dict[str, float] = {"address": 0.0}
    if impact_s > 0.0:
        fallback["top"] = 0.5 * impact_s
        fallback["pelvis_reversal"] = 0.55 * impact_s
    fallback["impact"] = impact_s
    fallback["finish"] = max(end_s, impact_s)
    return event_caption_for_time(time_s, fallback)


def _hud_info(
    shown: SwingInput,
    settings: ExportSettings,
    plan: ClipPlan,
    feed: OverlayFeed | None,
    glyphs: Any,
    at: tuple[float, float],
    viewer: str,
    extra_lines: tuple[str, ...],
) -> HudInfo:
    """The HUD at clip time ``at = (t, impact time)`` for ``viewer``."""
    t, impact = at
    scale = settings.shading if settings.shading_enabled else None
    return HudInfo(
        t,
        viewer,
        shown.club,
        feed.legend_for(glyphs) if feed is not None else OverlayFeed.legend(glyphs),
        speed=plan.speed,
        ms_from_impact=(t - impact) * 1000.0,
        shading_legend=shading_legend(scale) if scale is not None else "",
        event_caption=_swing_event_caption(shown, t, impact)
        if settings.event_captions
        else "",
        extra_lines=extra_lines,
    )


def _key_entries(
    feed: OverlayFeed | None, settings: ExportSettings, flight: Any = None
) -> tuple:
    """Colour key rows of the clip: the feed's, the shading's, then the
    dispersion samples and nominal shot of ``flight`` (when it has samples)."""
    scale = settings.shading
    spread = None if flight is None else flight.dispersion
    return (
        *(feed.colour_key if feed is not None else ()),
        *(
            shading_colour_key(scale)
            if scale is not None and settings.shading_enabled
            else ()
        ),
        *(
            ()
            if spread is None
            else spread.key_entries(flight.settings.tracer_color_rgba)
        ),
    )


def _draw_keys(
    outputs: dict[str, Image8],
    key_entries: tuple,
    overlays: ClipOverlays | None,
    hud: HudInfo,
) -> dict[str, Image8]:
    """``outputs`` with the colour key (when it has rows), then the model card
    panel (when the export asks for it)."""
    if key_entries:
        outputs = {n: draw_colour_key(f, key_entries) for n, f in outputs.items()}
    return model_card_panel.draw_all(overlays, hud, outputs)


def _staged_flight(
    overlays: ClipOverlays | None,
    shown: SwingInput,
    shown_feed: OverlayFeed | None,
    settings: ExportSettings,
    plan: ClipPlan,
) -> tuple[flight_tracer.FlightPlayback | None, SwingInput, OverlayFeed | None]:
    """Clip frames held until the modelled flight lands; also stages the 3D ball."""
    flight = overlays.flight if overlays is not None else None
    if flight is not None and plan.window is None:  # hold until the ball lands
        step_s = plan.speed / settings.fps
        shown, shown_feed = flight.held(shown, shown_feed, step_s)
    if flight is not None and settings.ball_flight is not None:
        # the 3D ball follows the same modelled flight as the 2D tracer
        times = [shown.time_s(k) for k in range(shown.n_states)]
        ball = club_history_mod.flight_ball_positions(flight.flown, times)
        shown = replace(shown, flight_ball_m=ball)
    return flight, shown, shown_feed


def _export_clip(
    backend: NativeBackend,
    swing: SwingInput,
    settings: ExportSettings,
    plan: ClipPlan,
    out_dir: Path,
    feed: OverlayFeed | None,
    writer_factory: WriterFactory,
    overlays: ClipOverlays | None = None,
) -> tuple[dict[str, Path], int, list[int]]:
    card = overlays.card if overlays is not None else None
    strip = overlays.strip if overlays is not None else None
    factors = overlays.factors if overlays is not None else None
    engine = backend.engine
    shown, shown_feed = _resampled(swing, feed, settings, plan)
    flight, shown, shown_feed = _staged_flight(
        overlays, shown, shown_feed, settings, plan
    )
    indices = list(range(shown.n_states))
    names = [*settings.views, *([GRID_VIEW] if settings.multiview else [])]
    paths = {
        f"{n}{plan.suffix}": out_dir / clip_name(swing, engine, n, plan.suffix)
        for n in names
    }
    impact = impact_time_s(swing, settings)
    writers: dict[str, ClipWriter] = {}
    glyph_counts: list[int] = []
    viewer = VIEWER_NAMES.get(engine, engine)
    fixed = (*shot_setup.hud_lines(settings), replay_mode.hud_line_of(swing.bundle))
    key_entries = _key_entries(shown_feed, settings, flight)
    frames = 0
    try:
        for k, tiles in zip(
            indices,
            backend.render(shown, settings, indices, shown_feed),
            strict=False,
        ):
            glyphs = shown_feed.glyphs_at(k) if shown_feed is not None else None
            if glyphs is not None:
                glyph_counts.append(len(glyphs.arrows) + len(glyphs.torque_arcs))
            t = shown.time_s(k)
            extra_lines = (*ellipsoid_hud.hud_lines(overlays, shown_feed, k), *fixed)
            if flight is not None:
                depth = getattr(tiles, "depth_m", None)
                args = (t, look_map(settings), settings.distance_m, depth)
                tiles = flight.draw(tiles, *args)
                extra_lines = (*extra_lines, *flight.hud_lines(t))
            hud = _hud_info(
                shown,
                settings,
                plan,
                shown_feed,
                glyphs,
                (t, impact),
                viewer,
                extra_lines,
            )
            labelled = {
                v: draw_view_label(tiles[v], get_view_preset(v).label)
                if settings.hud
                else tiles[v]
                for v in settings.views
            }
            show_card = card is not None and settings.hud and t >= impact
            show_card = show_card and factors is None  # the panel replaces it
            outputs = {
                v: draw_hud(labelled[v], hud) if settings.hud else labelled[v]
                for v in settings.views
            }
            if settings.multiview:
                cells = flight_tracer.grid_cells(flight, labelled, t, settings)
                grid = compose_grid([cells[v] for v in settings.views])
                outputs[GRID_VIEW] = draw_hud(grid, hud) if settings.hud else grid
            if show_card:
                outputs = factors_panel.draw_card_all(outputs, card, GRID_VIEW)
            if factors is not None:
                outputs = factors.draw_all(outputs, t, GRID_VIEW)
            keys = key_entries if settings.hud else ()
            outputs = _draw_keys(outputs, keys, overlays, hud)
            outputs = ellipsoid_hud.draw_all(overlays, shown_feed, k, hud, outputs)
            outputs = flight_inset.draw_all(overlays, shown_feed, k, hud, outputs)
            if strip is not None:  # cursor at this frame's swing time
                outputs = {n: strip.draw(f, t) for n, f in outputs.items()}
            for name, frame in outputs.items():
                key = f"{name}{plan.suffix}"
                if key not in writers:
                    writers[key] = writer_factory(paths[key], settings.fps)
                writers[key].append_data(frame)
            frames += 1
    finally:
        for writer in writers.values():
            writer.close()
    if frames != len(indices):
        raise RuntimeError(f"backend yielded {frames} frames, expected {len(indices)}")
    write_frame_times(paths, [shown.time_s(k) for k in indices])
    return paths, frames, glyph_counts


def prepare_shot(
    swing: SwingInput, settings: ExportSettings, limitation: str | None = None
) -> tuple[SwingInput, ExportSettings, dict[str, Any] | None]:
    """``swing`` set up for its shot: shape solved, club rolled, ball placed.

    Returns the swing (club roll applied, ball attached and hidden from the
    contact instant), the settings (solved roll, contact ``impact_time_s``)
    and the ball manifest record. Shared by the export and the live playback
    overlay (#15150), so both show the same ball and shot.
    """
    from src.tools.native_viewer_export.ball import attach_ball, with_strike_contact

    settings, setup_record = shot_setup.solve_shot_shape(swing, settings)
    swing = shot_setup.apply_club_roll(swing, settings.club_roll_in_hands_deg)
    swing, ball_record = attach_ball(swing, settings, limitation)
    ball_record = shot_setup.with_setup_record(ball_record, setup_record)
    settings = with_strike_contact(settings, swing, ball_record)
    if settings.impact_time_s is not None or swing.has_impact_provenance:
        swing, contact = contact_frame.refine(swing, impact_time_s(swing, settings))
        if contact is not None:  # frames, HUD and panels count from contact
            settings = replace(settings, impact_time_s=contact)
            if ball_record is not None and "hide_after_s" in ball_record:
                ball_record = {**ball_record, "hide_after_s": contact}
    return swing, settings, ball_record


def export_swing(
    backend: NativeBackend,
    swing: SwingInput,
    settings: ExportSettings,
    out_dir: Path,
    overlay: OverlayFeed | None = None,
    writer_factory: WriterFactory | None = None,
) -> ExportResult:
    """Render ``swing`` in ``backend`` and write one clip per view (and the 2x2).

    One clip set is written per playback speed (and one for the optional
    impact window), each sampled by a time-based :class:`FrameSchedule`.
    Returns a skipped result (nothing written) when the backend reports a
    reason it cannot run. Postconditions: within a clip set every clip has the
    same number of frames, shown at ``settings.fps``.
    """
    engine = backend.engine
    reason = backend.unavailable_reason()
    if reason is not None:
        return ExportResult(engine, {}, 0, skipped_reason=reason)
    out_dir = Path(out_dir)
    raw_swing, raw_settings = swing, settings  # the dispersion samples' input
    swing, settings, ball_record = prepare_shot(
        swing, settings, getattr(backend, "ball_limitation", None)
    )
    factors = None
    if settings.impact_factors is not None:
        factors, settings = factors_panel.factors_for_export(swing, settings)
    plans = clip_plans(swing, settings)
    for line in playback_warnings(settings, plans):
        logger.warning(line)
    out_dir.mkdir(parents=True, exist_ok=True)
    factory = writer_factory or functools.partial(imageio_writer, crf=settings.crf)
    feed = overlay if settings.overlays else None
    paths: dict[str, Path] = {}
    counts: dict[str, int] = {}
    glyph_counts: list[int] = []
    outcome = (
        impact_card_for(
            swing, impact_time_s(swing, settings), swing.ball, settings.speed_unit
        )
        if settings.impact_card and settings.hud
        else None
    )
    card = outcome if isinstance(outcome, ImpactCard) else None
    strip_outcome = _strip_outcome(swing, settings, feed)
    strip = (
        StripRenderer(strip_outcome) if isinstance(strip_outcome, StripSeries) else None
    )
    overlays = (
        ClipOverlays(card=card, strip=strip, factors=factors)
        if card is not None or strip is not None or factors is not None
        else None
    )
    overlays = flight_tracer.attach_flight(overlays, swing, settings)
    overlays = dispersion_traces.with_dispersion(
        overlays, raw_swing, raw_settings, settings
    )
    factors = overlays.factors if overlays is not None else factors
    overlays = ellipsoid_hud.with_panel(overlays, settings, feed, factors)
    card_record = model_card.model_card_of(swing, settings, ball_record)
    overlays = model_card_panel.with_panel(overlays, settings, card_record)
    for plan in plans:
        clip = flight_inset.for_clip(overlays, plan.window)
        clip_paths, frames, glyphs = _export_clip(
            backend, swing, settings, plan, out_dir, feed, factory, clip
        )
        if settings.telemetry_path is not None:
            # one sidecar per export run: only the base clip plan records it
            settings = replace(settings, telemetry_path=None, strict_wiring_flags=None)
        paths.update(clip_paths)
        counts[plan.suffix] = frames
        glyph_counts.extend(glyphs)
    paths.update(hole_view.write_still(overlays, out_dir, swing.swing, engine))
    return ExportResult(
        engine,
        paths,
        counts[plans[0].suffix],
        glyph_counts=tuple(glyph_counts),
        frames_by_suffix=counts,
        impact_card=(
            card.to_dict()
            if card is not None
            else (outcome if isinstance(outcome, str) else None)
        ),
        ball=ball_record,
        replay_mode=replay_mode.replay_mode_of(swing.bundle).value,
        model_card=card_record.to_dict(),
        flight=flight_tracer.manifest_record(overlays),
        inset_strip=(
            strip_outcome.record()
            if isinstance(strip_outcome, StripSeries)
            else strip_outcome
        ),
    )
