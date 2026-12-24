"""Photos to one gated face-match receipt (#16719).

NecroMatcher Phase 1 composition: the per-photo pose stage, the shared dense
identity fit and the likeness, rig and cross-host gates become a single
:class:`FaceMatchReceipt` whose every verdict is named and fail-closed. The
held-out photos are pose-matched but never fitted, so a likeness score grades
the identity rather than the training set.

Everything here is CPU and deterministic: the basis arrives already transferred
onto the canonical head, and no photograph, checkpoint, GPL or AGPL module is
read or imported. The albedo bake runs out of process elsewhere.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from src.shared.python.model_appearance.face_determinism import (
    DeterminismPin,
    HostRun,
    compare_host_runs,
)
from src.shared.python.model_appearance.face_fit import (
    FaceBasis,
    FaceFit,
    fit_face_identity,
    predict_view,
)
from src.shared.python.model_appearance.face_observation import (
    LandmarkCorrespondence,
    align_face_photos,
)
from src.shared.python.model_appearance.face_qc import (
    LikenessScore,
    LikenessThresholds,
    score_likeness,
)
from src.shared.python.model_appearance.face_rig_qc import (
    RigQcReport,
    RigQcThresholds,
    evaluate_rig_qc,
)
from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.model_appearance.head_identity import (
    apply_identity_to_mesh,
    face_weights,
)

PASSED = "passed"
FAILED = "failed"
INCOMPLETE = "incomplete"
NOT_MEASURED = "not_measured"

# Every receipt carries these verdicts once, in this order.
GATE_NAMES = (
    "boundary_zeroing",
    "held_out_landmark_rms",
    "rig_qc",
    "sface_cosine",
    "determinism",
)

# A held-out view further than this from every fitted yaw is no longer
# pose-matched: the SFace template only tolerates a small turn, and a wider
# gap would let a frontal score stand in for an unseen profile.
DEFAULT_MAX_HELD_OUT_YAW_GAP_DEG = 15.0


def face_box_length(points: object) -> float:
    """Visible-landmark face box length, in the points' own units.

    Preconditions: a (N, 3) array whose non-finite rows are occluded landmarks;
    at least three visible rows. Postconditions: a positive finite length, the
    median of the three axis extents. The median rather than the widest axis is
    deliberate: a single stray landmark inflates one extent, and the divisor
    that normalises that outlier away must not be the extent reporting it.
    """
    rows = np.asarray(points, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 3:
        raise ValueError(f"face box points must be (N, 3), got {rows.shape}")
    visible = rows[np.isfinite(rows).all(axis=1)]
    if len(visible) < 3:
        raise ValueError(
            f"a face box needs at least 3 visible landmarks, got {len(visible)}"
        )
    length = float(np.median(np.ptp(visible, axis=0)))
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("a face box needs a positive extent; these landmarks coincide")
    return length


@dataclass(frozen=True)
class FaceMatchGate:
    """One named verdict; ``not_measured`` is neither a pass nor a failure.

    Preconditions: ``name`` is in :data:`GATE_NAMES`, ``status`` one of
    ``passed``/``failed``/``not_measured``, ``detail`` states the number the
    verdict was taken on so a reader can audit it without re-running.
    """

    name: str
    status: str
    detail: str

    def __post_init__(self) -> None:
        if self.name not in GATE_NAMES:
            raise ValueError(f"unknown face-match gate {self.name!r}")
        if self.status not in (PASSED, FAILED, NOT_MEASURED):
            raise ValueError(f"unknown gate status {self.status!r}")
        if not isinstance(self.detail, str) or not self.detail.strip():
            raise ValueError(f"gate {self.name!r} must state its detail")


@dataclass(frozen=True)
class FaceMatchEvidence:
    """What the gates need that the photos alone cannot supply.

    The pair of SFace embeddings, the jaw and neck weight ramps for the rig
    probe, this host's determinism pin, and any peer :class:`HostRun` already
    recorded for the same photos. An empty ``peer_runs`` leaves the determinism
    gate ``not_measured``: one host cannot demonstrate cross-host agreement,
    and a Phase 1 receipt is then incomplete rather than passed.
    """

    probe_embedding: object
    reference_embedding: object
    jaw_weights: object
    neck_weights: object
    host: str
    pin: DeterminismPin
    peer_runs: tuple[HostRun, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.pin, DeterminismPin):
            raise TypeError("evidence pin must be a DeterminismPin")
        peers = tuple(self.peer_runs)
        if any(not isinstance(run, HostRun) for run in peers):
            raise TypeError("evidence peer_runs must be HostRun records")
        object.__setattr__(self, "peer_runs", peers)


@dataclass(frozen=True)
class FaceMatchBounds:
    """The pass bounds of one match.

    Preconditions: ``max_held_out_yaw_gap_deg`` finite and non-negative.
    """

    max_held_out_yaw_gap_deg: float = DEFAULT_MAX_HELD_OUT_YAW_GAP_DEG
    likeness: LikenessThresholds = LikenessThresholds()
    rig: RigQcThresholds = RigQcThresholds()

    def __post_init__(self) -> None:
        gap = self.max_held_out_yaw_gap_deg
        if not math.isfinite(gap) or gap < 0.0:
            raise ValueError(
                "the held-out yaw gap bound must be finite and non-negative"
            )


@dataclass(frozen=True)
class FaceMatchReceipt:
    """One gated match: the fitted face, its mesh, the rig probe, every verdict.

    Preconditions: ``fit`` is a :class:`FaceFit`, ``mesh`` the bind mesh the fit
    was taken on, ``rig`` a :class:`RigQcReport`, ``host_run`` this host's pinned
    likeness run, and ``gates`` every name in :data:`GATE_NAMES` once and in
    order. Postcondition: ``status`` is ``failed`` when any gate failed,
    ``incomplete`` when the only gaps are unmeasured, and ``passed`` otherwise.
    """

    fit: FaceFit
    mesh: Mesh
    rig: RigQcReport
    host_run: HostRun
    gates: tuple[FaceMatchGate, ...]
    held_out_pose_gaps_deg: tuple[float, ...]

    def __post_init__(self) -> None:
        gates = tuple(self.gates)
        names = tuple(gate.name for gate in gates)
        if names != GATE_NAMES:
            raise ValueError(
                f"a receipt carries the gates {GATE_NAMES} once and in order, "
                f"got {names}"
            )
        if not isinstance(self.fit, FaceFit):
            raise TypeError("receipt fit must be a FaceFit")
        if not isinstance(self.mesh, Mesh):
            raise TypeError("receipt mesh must be a Mesh")
        if not isinstance(self.rig, RigQcReport):
            raise TypeError("receipt rig must be a RigQcReport")
        if not isinstance(self.host_run, HostRun):
            raise TypeError("receipt host_run must be a HostRun")
        gaps = tuple(float(gap) for gap in self.held_out_pose_gaps_deg)
        if not gaps or not all(math.isfinite(gap) and gap >= 0.0 for gap in gaps):
            raise ValueError("held-out pose gaps must be finite and non-negative")
        object.__setattr__(self, "gates", gates)
        object.__setattr__(self, "held_out_pose_gaps_deg", gaps)

    @property
    def failed_gates(self) -> tuple[str, ...]:
        """Names of the gates that failed, in gate order."""
        return tuple(gate.name for gate in self.gates if gate.status == FAILED)

    @property
    def status(self) -> str:
        """``failed``, ``incomplete`` or ``passed``; never a silent pass."""
        if self.failed_gates:
            return FAILED
        if any(gate.status == NOT_MEASURED for gate in self.gates):
            return INCOMPLETE
        return PASSED


class HeldOutSplitError(ValueError):
    """A held-out photo is not a held-out photo, so the score would be a fit."""


def _yaw_deg(rotation: object) -> float:
    """Signed yaw, in degrees about +z, of a photo-to-canonical rotation."""
    matrix = np.asarray(rotation, dtype=float)
    return math.degrees(math.atan2(-float(matrix[1, 0]), float(matrix[0, 0])))


def _gate(name: str, passed: bool, detail: str) -> FaceMatchGate:
    """A pass or fail verdict carrying the number it was taken on."""
    return FaceMatchGate(name, PASSED if passed else FAILED, detail)


def _bind_pose_gaps(fitted: tuple, held: tuple, max_gap: float) -> tuple[float, ...]:
    """Each held-out view's yaw distance to the nearest fitted pose.

    Precondition: both batches are pose-aligned views. Postcondition: one gap in
    degrees per held-out view, none past ``max_gap``.
    """
    fit_yaws = np.array([_yaw_deg(view.pose.rotation) for view in fitted])
    gaps = []
    for slot, view in enumerate(held):
        gap = float(np.min(np.abs(fit_yaws - _yaw_deg(view.pose.rotation))))
        if gap > max_gap:
            raise HeldOutSplitError(
                f"held-out view {slot} sits {gap:.1f} degrees of yaw from the "
                f"nearest fitted pose, past the {max_gap:g} degree bound: a score "
                "on a view the fit never saw from a similar angle grades the "
                "training set, not the identity"
            )
        gaps.append(gap)
    return tuple(gaps)


def _refuse_fitted_held_out(fitted: tuple, held: tuple) -> None:
    """Refuse any held-out view that is one of the fitted photos, pose included."""
    for slot, view in enumerate(held):
        if any(
            np.array_equal(view.points, seen.points, equal_nan=True) for seen in fitted
        ):
            raise HeldOutSplitError(
                f"held-out view {slot} is also a fitted photo: a held-out view "
                "must be an unseen photo, or the likeness gate grades its own "
                "training set"
            )


def _determinism_gate(
    host_run: HostRun, peer_runs: tuple[HostRun, ...]
) -> FaceMatchGate:
    """Cross-host agreement, ``not_measured`` when no peer has run."""
    if not peer_runs:
        return FaceMatchGate(
            "determinism",
            NOT_MEASURED,
            "one host cannot show cross-host agreement; a peer HostRun for the "
            "same photos is required",
        )
    report = compare_host_runs((host_run, *peer_runs))
    return _gate(
        "determinism",
        report.passed,
        f"{len(peer_runs) + 1} hosts, pin mismatches "
        f"{list(report.pin_mismatches)}, verdicts agree {report.verdicts_agree}, "
        f"cosine spread {report.cosine_spread:.3e}, residual spread "
        f"{report.landmark_rms_spread:.3e}",
    )


def _measured_gates(
    fit: FaceFit,
    authority: np.ndarray,
    score: LikenessScore,
    rig: RigQcReport,
    bounds: FaceMatchBounds,
) -> tuple[FaceMatchGate, ...]:
    """The four single-host verdicts, in :data:`GATE_NAMES` order."""
    sealed = authority == 0.0
    moved = int(np.count_nonzero(np.any(fit.identity.deltas[sealed] != 0.0, axis=1)))
    likeness = bounds.likeness
    return (
        _gate(
            "boundary_zeroing",
            moved == 0,
            f"{moved} of {int(sealed.sum())} sealed vertices moved off bind",
        ),
        _gate(
            "held_out_landmark_rms",
            score.worst_landmark_rms <= likeness.max_landmark_rms,
            f"worst normalised held-out residual {score.worst_landmark_rms:.6f}, "
            f"bound {likeness.max_landmark_rms}",
        ),
        _gate(
            "rig_qc",
            rig.passed,
            f"jaw stretch {rig.jaw_edge_stretch:.4f}, neck stretch "
            f"{rig.neck_edge_stretch:.4f}, bound {bounds.rig.max_edge_stretch}, "
            f"{rig.sealed_vertices_moved} sealed vertices moved",
        ),
        _gate(
            "sface_cosine",
            score.sface_cosine >= likeness.min_sface_cosine,
            f"probe/reference cosine {score.sface_cosine:.6f}, "
            f"bound {likeness.min_sface_cosine}",
        ),
    )


def _require_match_inputs(mesh: Mesh, basis: object, evidence: object) -> None:
    """The type, dense-basis and bind-mesh preconditions of a match."""
    if not isinstance(basis, FaceBasis):
        raise TypeError("basis must be a FaceBasis")
    if basis.dense_identity is None:
        raise ValueError(
            "a face match needs a dense identity basis: a landmark-only fit "
            "leaves the rest of the face on its bind position and tears under "
            "rig load"
        )
    if not isinstance(evidence, FaceMatchEvidence):
        raise TypeError("evidence must be a FaceMatchEvidence")
    if not np.array_equal(np.asarray(mesh.vertices, dtype=float), basis.bind):
        raise ValueError(
            "the matched mesh must be the basis's bind mesh: vertex order and "
            "positions are what the returned topology promises to preserve"
        )


def match_face_photos(
    mesh: Mesh,
    basis: FaceBasis,
    correspondence: LandmarkCorrespondence,
    fit_photos: Sequence[object],
    held_photos: Sequence[object],
    evidence: FaceMatchEvidence,
    bounds: FaceMatchBounds = FaceMatchBounds(),
) -> FaceMatchReceipt:
    """Fit one face from photos and gate it on unseen, pose-matched views.

    Preconditions: ``mesh`` is the canonical mesh ``basis.bind`` describes and
    ``basis`` carries a dense identity basis; ``correspondence`` maps the basis
    rows to the detector; at least one fitted and one held-out photo, none held
    out that is also fitted, every held-out yaw within ``bounds``' stated gap.
    Postconditions: a receipt whose
    mesh keeps vertex order and face indices, whose identity leaves every sealed
    vertex on its bind position, whose gates are every name in
    :data:`GATE_NAMES`, and which is bitwise repeatable for fixed inputs.
    """
    _require_match_inputs(mesh, basis, evidence)
    fitted = align_face_photos(basis, correspondence, fit_photos)
    held = align_face_photos(basis, correspondence, held_photos)
    _refuse_fitted_held_out(fitted, held)
    gaps = _bind_pose_gaps(fitted, held, bounds.max_held_out_yaw_gap_deg)
    fit = fit_face_identity(basis, [view.points for view in fitted])
    predicted = [predict_view(fit, basis, view.points) for view in held]
    authority = face_weights(basis.bind, basis.boundary)
    # Ear and neck-ring rows the mask seals are head, not face: including them
    # would inflate the divisor to the head diameter and excuse a wrong face.
    face_rows = authority[basis.vertex_indices] > 0.0
    score = score_likeness(
        evidence.probe_embedding,
        evidence.reference_embedding,
        predicted,
        [view.points for view in held],
        face_box_lengths=[face_box_length(view.points[face_rows]) for view in held],
        thresholds=bounds.likeness,
    )
    host_run = HostRun(evidence.host, evidence.pin, score)
    rig = evaluate_rig_qc(
        fit.identity,
        evidence.jaw_weights,
        evidence.neck_weights,
        faces=mesh.faces,
        thresholds=bounds.rig,
    )
    gates = (
        *_measured_gates(fit, authority, score, rig, bounds),
        _determinism_gate(host_run, evidence.peer_runs),
    )
    return FaceMatchReceipt(
        fit=fit,
        mesh=apply_identity_to_mesh(mesh, fit.identity),
        rig=rig,
        host_run=host_run,
        gates=gates,
        held_out_pose_gaps_deg=gaps,
    )
