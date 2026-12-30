"""Unified C3D and motion-capture coordinate-frame resolver (#17949).

Provides a right-handed SO(3) ``CoordinateFrameSpec`` contract shared across
C3D ingestion, C3D export, and SwingLab viewer integration, with anatomical
up/target inference overriding missing or contradictory ``POINT:Y_SCREEN``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, cast

import numpy as np

SignedAxis = Literal["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
Handedness = Literal["right"]
GolferHandedness = Literal["right", "left"]
FrameSource = Literal["user_confirmed", "anatomy_inferred", "screen_param", "default"]

SIGNED_AXES: Final[tuple[SignedAxis, ...]] = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
_VALID_SOURCES: Final[frozenset[str]] = frozenset(
    {"user_confirmed", "anatomy_inferred", "screen_param", "default"}
)
_AXIS_VECTORS: Final[dict[SignedAxis, tuple[float, float, float]]] = {
    "+X": (1.0, 0.0, 0.0),
    "-X": (-1.0, 0.0, 0.0),
    "+Y": (0.0, 1.0, 0.0),
    "-Y": (0.0, -1.0, 0.0),
    "+Z": (0.0, 0.0, 1.0),
    "-Z": (0.0, 0.0, -1.0),
}
_AXIS_LETTERS: Final[tuple[str, str, str]] = ("X", "Y", "Z")
_NON_ALNUM_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")
_HEAD_EXACT: Final[frozenset[str]] = frozenset(
    [
        "head",
        "headtop",
        "headfront",
        "headside",
        "headl",
        "headr",
        "lfhd",
        "rfhd",
        "lbhd",
        "rbhd",
        "skull",
        "vertex",
    ]
)
_ANKLE_WORDS: Final[tuple[str, ...]] = ("ankle", "heel", "foot", "toe")
_L_ANKLE: Final[tuple[str, ...]] = ("lank", "lhee", "ltoe", "lfoot", "lmt1", "lmt5")
_R_ANKLE: Final[tuple[str, ...]] = ("rank", "rhee", "rtoe", "rfoot", "rmt1", "rmt5")
_L_SHOULDER: Final[tuple[str, ...]] = ("lsho", "leftsho", "lacr", "luprarm")
_R_SHOULDER: Final[tuple[str, ...]] = ("rsho", "rightsho", "racr", "ruprarm")

__all__ = [
    "CANONICAL_ZUP_FRAME",
    "SIGNED_AXES",
    "THREEJS_YUP_FRAME",
    "CoordinateFrameSpec",
    "FrameSource",
    "GolferHandedness",
    "Handedness",
    "SignedAxis",
    "ViewerFrameState",
    "axis_to_vector",
    "default_target_axis_for_up",
    "infer_anatomical_axes",
    "init_viewer_frame_state",
    "normalize_signed_axis",
    "resolve_coordinate_frame",
    "verify_proper_rotation",
]


MAX_ADDRESS_FRAMES = 1_000_000
MAX_DEPTH = 16
_NON_CRANIAL = [
    "driver",
    "iron",
    "wood",
    "wedge",
    "putter",
    "club",
    "shaft",
    "hosel",
    "grip",
    "ball",
    "femoral",
    "humeral",
    "humerus",
    "metatarsal",
    "radial",
    "fibula",
]


class CoordinateFrameError(ValueError):
    """Invalid coordinate frame contract."""


class CoordinateFrameValidationError(CoordinateFrameError):
    """Invalid frame input."""


class CoordinateFrameConflictError(CoordinateFrameError):
    """Two explicit frame declarations conflict."""


class CoordinateFrameDepthError(CoordinateFrameError):
    """Cyclic or excessively deep metadata."""


def validate_frame_metadata(metadata: object) -> None:
    """Bound container depth while allowing shared sibling values."""
    stack: list[tuple[object, frozenset[int]]] = [(metadata, frozenset())]
    while stack:
        node, ancestors = stack.pop()
        if isinstance(node, (dict, list, tuple)):
            if id(node) in ancestors or len(ancestors) >= MAX_DEPTH:
                raise CoordinateFrameDepthError("Cyclic or deep frame metadata")
            children = node.values() if isinstance(node, dict) else node
            stack.extend((child, ancestors | {id(node)}) for child in children)


def normalize_signed_axis(axis: str) -> SignedAxis:
    """Normalize an axis label such as ``'Y'``, ``'+y'``, or ``'-Z'``."""
    if not isinstance(axis, str):
        raise CoordinateFrameValidationError(
            f"axis must be a str, got {type(axis).__name__!r}"
        )
    token = axis.strip().upper()
    if token in ("X", "Y", "Z"):
        token = f"+{token}"
    if token not in _AXIS_VECTORS:
        raise CoordinateFrameValidationError(
            f"Invalid signed axis {axis!r}; expected one of {SIGNED_AXES}"
        )
    return cast(SignedAxis, token)


def _parse_optional_axis(axis: str | None) -> SignedAxis | None:
    if axis is None or not isinstance(axis, str) or not axis.strip():
        return None
    try:
        return normalize_signed_axis(axis)
    except ValueError:
        return None


def axis_to_vector(axis: SignedAxis | str) -> np.ndarray:
    """Return the unit float64 3-vector corresponding to *axis*."""
    return np.array(_AXIS_VECTORS[normalize_signed_axis(axis)], dtype=np.float64)


def default_target_axis_for_up(up_axis: SignedAxis | str) -> SignedAxis:
    """Return a deterministic orthogonal target axis for *up_axis*."""
    return "+Z" if normalize_signed_axis(up_axis)[1] == "X" else "+X"


def verify_proper_rotation(matrix: np.ndarray, *, atol: float = 1e-9) -> np.ndarray:
    """Assert *matrix* is a proper right-handed 3x3 rotation (``R^T R = I``, ``det = +1``)."""
    rot = np.asarray(matrix, dtype=np.float64)
    if rot.shape != (3, 3) or not np.all(np.isfinite(rot)):
        raise CoordinateFrameValidationError(
            f"Expected finite 3x3 rotation matrix, got {rot.shape!r}"
        )
    if not np.allclose(rot.T @ rot, np.eye(3), rtol=0, atol=atol):
        raise CoordinateFrameValidationError(
            "Rotation matrix is not orthonormal (R^T R != I)"
        )
    det = float(np.linalg.det(rot))
    if det < 0.0:
        raise CoordinateFrameValidationError(
            f"Left-handed reflection rejected (det(R) = {det:.6f} < 0)"
        )
    if abs(det - 1.0) > atol:
        raise CoordinateFrameValidationError(
            f"Rotation matrix determinant must be +1, got {det:.6f}"
        )
    return rot


def _dominant_axis(
    vec: np.ndarray, *, exclude_letter: str | None = None
) -> SignedAxis | None:
    if not np.all(np.isfinite(vec)):
        return None
    best_idx, best_mag = -1, 0.0
    for idx, letter in enumerate(_AXIS_LETTERS):
        if letter == exclude_letter:
            continue
        mag = abs(float(vec[idx]))
        if mag > best_mag:
            best_idx, best_mag = idx, mag
    if best_idx < 0 or best_mag <= 1e-6:
        return None
    sign = "+" if float(vec[best_idx]) >= 0.0 else "-"
    return cast(SignedAxis, f"{sign}{_AXIS_LETTERS[best_idx]}")


@dataclass(frozen=True, slots=True)
class CoordinateFrameSpec:
    """Immutable right-handed coordinate-frame specification with provenance."""

    up_axis: SignedAxis
    target_axis: SignedAxis
    handedness: Handedness = "right"
    source: FrameSource = "default"
    screen_mismatch: bool = False
    declared_x_screen: SignedAxis | None = None
    declared_y_screen: SignedAxis | None = None

    def __post_init__(self) -> None:
        up = normalize_signed_axis(self.up_axis)
        tgt = normalize_signed_axis(self.target_axis)
        object.__setattr__(self, "up_axis", up)
        object.__setattr__(self, "target_axis", tgt)
        if up[1] == tgt[1]:
            raise CoordinateFrameValidationError(
                f"up_axis ({up!r}) and target_axis ({tgt!r}) must be orthogonal"
            )
        if self.handedness != "right":
            raise CoordinateFrameValidationError(
                f"Only right-handed frames supported, got {self.handedness!r}"
            )
        if self.source not in _VALID_SOURCES:
            raise CoordinateFrameValidationError(
                f"Invalid frame source {self.source!r}"
            )
        if not isinstance(self.screen_mismatch, bool):
            raise TypeError(
                f"screen_mismatch must be bool, got {type(self.screen_mismatch).__name__!r}"
            )
        if self.declared_x_screen is not None:
            object.__setattr__(
                self, "declared_x_screen", normalize_signed_axis(self.declared_x_screen)
            )
        if self.declared_y_screen is not None:
            object.__setattr__(
                self, "declared_y_screen", normalize_signed_axis(self.declared_y_screen)
            )

    def to_canonical_zup_matrix(self) -> np.ndarray:
        """Return SO(3) matrix mapping this frame to UpstreamDrift (+Z up, +X target)."""
        u, t = axis_to_vector(self.up_axis), axis_to_vector(self.target_axis)
        return verify_proper_rotation(np.vstack((t, np.cross(u, t), u)))

    def to_threejs_yup_matrix(self) -> np.ndarray:
        """Return SO(3) matrix mapping this frame to Three.js (+Y up, +X target)."""
        u, t = axis_to_vector(self.up_axis), axis_to_vector(self.target_axis)
        return verify_proper_rotation(np.vstack((t, u, np.cross(t, u))))

    def rotation_to(self, target: CoordinateFrameSpec) -> np.ndarray:
        """Return SO(3) matrix mapping coordinates from ``self`` into ``target``."""
        if not isinstance(target, CoordinateFrameSpec):
            raise TypeError(
                f"target must be CoordinateFrameSpec, got {type(target).__name__!r}"
            )
        return verify_proper_rotation(
            target.to_canonical_zup_matrix().T @ self.to_canonical_zup_matrix()
        )

    def transform_points(
        self, points: np.ndarray, *, target: CoordinateFrameSpec | None = None
    ) -> np.ndarray:
        """Transform ``(..., 3)`` coordinates into *target* (default: canonical ``+Z`` up)."""
        arr = np.asarray(points, dtype=np.float64)
        if arr.ndim < 1 or arr.shape[-1] != 3:
            raise CoordinateFrameValidationError(
                f"points must have trailing dim 3, got shape {arr.shape!r}"
            )
        rot = (
            self.to_canonical_zup_matrix()
            if target is None
            else self.rotation_to(target)
        )
        return np.asarray(arr @ rot.T, dtype=np.float64)

    def c3d_screen_parameters(self, units: str = "m") -> dict[str, list[str]]:
        """Return truthful C3D ``POINT`` screen/unit parameters for this frame."""
        if not isinstance(units, str) or not units.strip():
            raise CoordinateFrameValidationError(
                f"units must be a non-empty string, got {units!r}"
            )
        return {
            "X_SCREEN": [self.target_axis],
            "Y_SCREEN": [self.up_axis],
            "UNITS": [units.strip()],
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain JSON-friendly dictionary."""
        return {
            "up_axis": self.up_axis,
            "target_axis": self.target_axis,
            "handedness": self.handedness,
            "source": self.source,
            "screen_mismatch": self.screen_mismatch,
            "declared_x_screen": self.declared_x_screen,
            "declared_y_screen": self.declared_y_screen,
        }


CANONICAL_ZUP_FRAME: Final[CoordinateFrameSpec] = CoordinateFrameSpec("+Z", "+X")
THREEJS_YUP_FRAME: Final[CoordinateFrameSpec] = CoordinateFrameSpec("+Y", "+X")


def _group_centroid(
    window: np.ndarray, full: np.ndarray, indices: list[int]
) -> np.ndarray | None:
    pts: list[np.ndarray] = []
    for idx in indices:
        for src in (window[:, idx, :], full[:, idx, :]):
            valid = np.all(np.isfinite(src), axis=1)
            if np.any(valid):
                pts.append(np.median(src[valid], axis=0))
                break
    return np.asarray(np.mean(pts, axis=0), dtype=np.float64) if pts else None


def infer_anatomical_axes(
    markers: np.ndarray,
    marker_names: Sequence[str],
    *,
    golfer_handedness: GolferHandedness = "right",
    address_frames: int | None = None,
) -> tuple[SignedAxis | None, SignedAxis | None]:
    """Infer ``(up_axis, target_axis)`` from Head/Ankle and Lead/Trail anatomy."""
    if golfer_handedness not in ("right", "left"):
        raise CoordinateFrameValidationError(
            f"golfer_handedness must be 'right' or 'left', got {golfer_handedness!r}"
        )
    if address_frames is not None and (
        type(address_frames) is not int or not 1 <= address_frames <= MAX_ADDRESS_FRAMES
    ):
        raise CoordinateFrameValidationError(
            "address_frames must be an integer in [1, 1000000]"
        )
    try:
        raw_array = np.asarray(markers)
        arr = np.asarray(raw_array, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CoordinateFrameValidationError("Invalid marker coordinates") from exc
    if raw_array.dtype == np.bool_ or np.isinf(arr).any():
        raise CoordinateFrameValidationError("Boolean or infinite marker coordinates")
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise CoordinateFrameValidationError(
            f"markers must have shape (T, N, 3) or (N, 3), got {arr.shape!r}"
        )
    if len(marker_names) != arr.shape[1]:
        raise CoordinateFrameValidationError(
            f"len(marker_names)={len(marker_names)} != markers.shape[1]={arr.shape[1]}"
        )
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        return None, None

    n_frames = arr.shape[0]
    win_len = (
        min(n_frames, address_frames)
        if address_frames is not None
        else min(n_frames, max(1, min(30, n_frames // 10 or 1)))
    )
    window = arr[:win_len]
    head_i: list[int] = []
    l_ank_i: list[int] = []
    r_ank_i: list[int] = []
    l_sho_i: list[int] = []
    r_sho_i: list[int] = []
    for i, raw in enumerate(marker_names):
        tok = _NON_ALNUM_RE.sub("", str(raw).rsplit(":", 1)[-1].strip().lower())
        if not tok:
            continue
        if (tok in _HEAD_EXACT or "head" in tok) and not any(
            word in tok for word in _NON_CRANIAL
        ):
            head_i.append(i)
        if tok.startswith(_L_ANKLE) or (
            "left" in tok and any(k in tok for k in _ANKLE_WORDS)
        ):
            l_ank_i.append(i)
        elif tok.startswith(_R_ANKLE) or (
            "right" in tok and any(k in tok for k in _ANKLE_WORDS)
        ):
            r_ank_i.append(i)
        if tok.startswith(_L_SHOULDER):
            l_sho_i.append(i)
        elif tok.startswith(_R_SHOULDER):
            r_sho_i.append(i)

    head_c = _group_centroid(window, arr, head_i)
    ankle_c = _group_centroid(window, arr, l_ank_i + r_ank_i)
    up_axis = (
        _dominant_axis(head_c - ankle_c)
        if head_c is not None and ankle_c is not None
        else None
    )

    lead_sign = 1.0 if golfer_handedness == "right" else -1.0
    deltas: list[np.ndarray] = []
    for l_idx, r_idx in ((l_sho_i, r_sho_i), (l_ank_i, r_ank_i)):
        lc, rc = (
            _group_centroid(window, arr, l_idx),
            _group_centroid(window, arr, r_idx),
        )
        if lc is not None and rc is not None:
            deltas.append(lead_sign * (lc - rc))
    tgt_axis = (
        _dominant_axis(
            np.asarray(np.mean(deltas, axis=0), dtype=np.float64),
            exclude_letter=up_axis[1] if up_axis else None,
        )
        if deltas
        else None
    )
    return up_axis, tgt_axis


def _pick_orthogonal_target(
    up: SignedAxis, *candidates: SignedAxis | None
) -> SignedAxis:
    for cand in candidates:
        if cand is not None and cand[1] != up[1]:
            return cand
    return default_target_axis_for_up(up)


def _optional_anatomical_axes(
    markers: np.ndarray | None,
    marker_names: Sequence[str] | None,
    *,
    golfer_handedness: GolferHandedness = "right",
) -> tuple[SignedAxis | None, SignedAxis | None]:
    if markers is None or marker_names is None:
        return None, None
    return infer_anatomical_axes(
        markers, marker_names, golfer_handedness=golfer_handedness
    )


def resolve_coordinate_frame(
    markers: np.ndarray | None = None,
    marker_names: Sequence[str] | None = None,
    *,
    x_screen: str | None = None,
    y_screen: str | None = None,
    user_up_axis: str | None = None,
    user_target_axis: str | None = None,
    user_confirmed: bool = False,
    golfer_handedness: GolferHandedness = "right",
) -> CoordinateFrameSpec:
    """Resolve right-handed ``CoordinateFrameSpec`` (user > anatomy > screen > default)."""
    if not isinstance(user_confirmed, bool):
        raise TypeError(
            f"user_confirmed must be bool, got {type(user_confirmed).__name__!r}"
        )
    decl_x, decl_y = _parse_optional_axis(x_screen), _parse_optional_axis(y_screen)
    anat_up, anat_tgt = _optional_anatomical_axes(
        markers, marker_names, golfer_handedness=golfer_handedness
    )
    mismatch = bool(decl_y is not None and anat_up is not None and decl_y != anat_up)

    if user_confirmed:
        if user_up_axis is None:
            raise CoordinateFrameValidationError(
                "user_up_axis is required when user_confirmed=True"
            )
        up = normalize_signed_axis(user_up_axis)
        tgt = (
            normalize_signed_axis(user_target_axis)
            if user_target_axis is not None
            else default_target_axis_for_up(up)
        )
        user_mismatch = bool(decl_y is not None and decl_y != up)
        return CoordinateFrameSpec(
            up, tgt, "right", "user_confirmed", user_mismatch, decl_x, decl_y
        )
    if anat_up is not None:
        return CoordinateFrameSpec(
            anat_up,
            _pick_orthogonal_target(anat_up, anat_tgt, decl_x),
            "right",
            "anatomy_inferred",
            mismatch,
            decl_x,
            decl_y,
        )
    if decl_y is not None:
        return CoordinateFrameSpec(
            decl_y,
            _pick_orthogonal_target(decl_y, decl_x),
            "right",
            "screen_param",
            False,
            decl_x,
            decl_y,
        )
    return CoordinateFrameSpec("+Z", "+X", "right", "default", False, decl_x, decl_y)


@dataclass(frozen=True, slots=True)
class ViewerFrameState:
    """SwingLab Viewer orientation, confirmation-gating, and inspector state."""

    spec: CoordinateFrameSpec
    confirmed: bool = False
    user_touched: bool = False
    anatomical_up_hint: SignedAxis | None = None
    anatomical_target_hint: SignedAxis | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.spec, CoordinateFrameSpec):
            raise TypeError(
                f"spec must be CoordinateFrameSpec, got {type(self.spec).__name__!r}"
            )
        if not isinstance(self.confirmed, bool) or not isinstance(
            self.user_touched, bool
        ):
            raise TypeError("confirmed and user_touched must be bool")

    @property
    def signed_metrics_unlocked(self) -> bool:
        """Signed path/sway/target overlays remain gated until confirmation."""
        return self.confirmed

    @property
    def confirmation_badge(self) -> str:
        """Confirmation badge label for the viewer HUD."""
        return "Frame Confirmed" if self.confirmed else "Frame Unconfirmed"

    def world_to_threejs_matrix(self) -> np.ndarray:
        """Return right-handed capture-to-Three.js (+Y up) rotation matrix."""
        return self.spec.to_threejs_yup_matrix()

    def validation_warnings(self) -> tuple[str, ...]:
        """Return Validation Inspector warnings for contradictory or missing Y_SCREEN."""
        if self.spec.screen_mismatch and self.spec.declared_y_screen is not None:
            hint = self.spec.up_axis
            return (
                f"Y_SCREEN mismatch: C3D declares Y_SCREEN={self.spec.declared_y_screen}, "
                f"but the viewer uses {hint}.",
            )
        if (
            self.spec.declared_y_screen is None
            and self.spec.source == "anatomy_inferred"
        ):
            return (
                f"POINT:Y_SCREEN missing; auto-oriented to {self.spec.up_axis} from anatomy.",
            )
        return ()

    def apply_user_override(
        self, up_axis: str, target_axis: str, *, confirmed: bool = False
    ) -> ViewerFrameState:
        """Apply explicit Up/Target dropdown selection and optional confirmation."""
        if not isinstance(confirmed, bool):
            raise TypeError(f"confirmed must be bool, got {type(confirmed).__name__!r}")
        spec = CoordinateFrameSpec(
            normalize_signed_axis(up_axis),
            normalize_signed_axis(target_axis),
            "right",
            "user_confirmed" if confirmed else self.spec.source,
            self.spec.declared_y_screen is not None
            and self.spec.declared_y_screen != normalize_signed_axis(up_axis),
            self.spec.declared_x_screen,
            self.spec.declared_y_screen,
        )
        return ViewerFrameState(
            spec, confirmed, True, self.anatomical_up_hint, self.anatomical_target_hint
        )

    def reconcile_on_reload(
        self,
        markers: np.ndarray | None,
        marker_names: Sequence[str] | None,
        *,
        x_screen: str | None = None,
        y_screen: str | None = None,
        golfer_handedness: GolferHandedness = "right",
    ) -> ViewerFrameState:
        """Re-evaluate anatomy without clobbering user edits or confirmations."""
        fresh = init_viewer_frame_state(
            markers,
            marker_names,
            x_screen=x_screen,
            y_screen=y_screen,
            golfer_handedness=golfer_handedness,
        )
        if not self.user_touched and not self.confirmed:
            return fresh
        preserved = CoordinateFrameSpec(
            self.spec.up_axis,
            self.spec.target_axis,
            "right",
            "user_confirmed" if self.confirmed else self.spec.source,
            fresh.spec.declared_y_screen is not None
            and fresh.spec.declared_y_screen != self.spec.up_axis,
            fresh.spec.declared_x_screen,
            fresh.spec.declared_y_screen,
        )
        return ViewerFrameState(
            preserved,
            self.confirmed,
            self.user_touched,
            fresh.anatomical_up_hint,
            fresh.anatomical_target_hint,
        )


def init_viewer_frame_state(
    markers: np.ndarray | None,
    marker_names: Sequence[str] | None,
    *,
    x_screen: str | None = None,
    y_screen: str | None = None,
    golfer_handedness: GolferHandedness = "right",
) -> ViewerFrameState:
    """Initialize SwingLab Viewer frame state, auto-applying anatomical axes."""
    anat_up, anat_tgt = _optional_anatomical_axes(
        markers, marker_names, golfer_handedness=golfer_handedness
    )
    spec = resolve_coordinate_frame(
        markers,
        marker_names,
        x_screen=x_screen,
        y_screen=y_screen,
        golfer_handedness=golfer_handedness,
    )
    return ViewerFrameState(spec, False, False, anat_up, anat_tgt)
