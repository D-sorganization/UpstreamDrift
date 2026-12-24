"""Photos to a gated face-match receipt: dense identity, pose-matched held-out
split, per-gate fail-closed verdicts, determinism (#16719). Real head asset and
morph basis; photos, embeddings and rig weights are synthetic.
"""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.model_appearance import face_match_pipeline as pipeline
from src.shared.python.model_appearance.face_determinism import DeterminismPin
from src.shared.python.model_appearance.face_fit import (
    FaceBasis,
    fit_face_identity,
    morph_basis,
    predict_view,
    score_view,
)
from src.shared.python.model_appearance.face_match_pipeline import (
    GATE_NAMES,
    FaceMatchEvidence,
    FaceMatchReceipt,
    HeldOutSplitError,
    face_box_length,
    match_face_photos,
)
from src.shared.python.model_appearance.face_observation import LandmarkCorrespondence
from src.shared.python.model_appearance.face_rig_qc import evaluate_rig_qc
from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.model_appearance.head_identity import face_weights, landmark_rms
from src.shared.python.model_appearance.head_mesh import load_head_asset

pytestmark = pytest.mark.unit

SKIN = load_head_asset().skin
FIT_YAWS = (-30.0, 0.0, 30.0)
HELD_YAWS = (-22.0, 8.0)
# A gentle face: 0.2 of every slider's range. Stronger faces can break the rig
# stretch bound; test_a_strong_dense_identity_can_still_fail_rig_qc records that.
COEFFICIENTS = 0.2 * np.array([1, -1, 1, 1, -1, 1, -1, 1, -1, 1], dtype=float)


def _basis() -> FaceBasis:
    weights = face_weights(SKIN.vertices)
    core = np.flatnonzero(weights == 1.0)
    points = SKIN.vertices[core]
    core = core[(points[:, 0] > 0.15) & (points[:, 2] < 0.58)]
    sealed = np.flatnonzero(weights == 0.0)
    return morph_basis(
        SKIN.vertices,
        np.concatenate([core[:: len(core) // 48][:48], sealed[:: len(sealed) // 12]]),
    )


BASIS = _basis()
CORRESPONDENCE = LandmarkCorrespondence(
    np.arange(len(BASIS.vertex_indices)), BASIS.vertex_indices
)


def _photo(yaw_deg: float, seed: int, coefficients=COEFFICIENTS) -> np.ndarray:
    """One 478-row detection of the face, turned, scaled and with an expression."""
    smile = np.random.default_rng(seed).uniform(-0.5, 0.5, BASIS.expression.shape[2])
    face = BASIS.bind[BASIS.vertex_indices] + BASIS.identity @ coefficients
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    out = np.full((478, 3), np.nan)
    out[: len(face)] = 300.0 * (face + BASIS.expression @ smile) @ turn.T + 40.0
    return out


FIT = [_photo(yaw, i) for i, yaw in enumerate(FIT_YAWS)]
HELD = [_photo(yaw, 10 + i) for i, yaw in enumerate(HELD_YAWS)]


def _evidence(**changes: object) -> FaceMatchEvidence:
    x, _, z = SKIN.vertices.T
    ramp = np.clip((x - 0.1) / 0.4, 0.0, 1.0) * np.clip((0.4 - z) / 0.2, 0.0, 1.0)
    embedding = np.random.default_rng(7).normal(size=128)
    evidence = FaceMatchEvidence(
        probe_embedding=embedding + 0.1,
        reference_embedding=embedding,
        jaw_weights=ramp,
        neck_weights=np.clip(z, 0.0, 1.0),
        host="host-a",
        pin=DeterminismPin("a" * 64, "4.10.0", "b" * 64, 1),
    )
    return dataclasses.replace(evidence, **changes)


def _match(fit=FIT, held=HELD, evidence=None, basis=BASIS) -> FaceMatchReceipt:
    return match_face_photos(
        SKIN, basis, CORRESPONDENCE, fit, held, evidence or _evidence()
    )


@pytest.fixture(scope="module")
def alone() -> FaceMatchReceipt:
    """This host's receipt before any other host has run."""
    return _match()


def _peers(receipt: FaceMatchReceipt) -> tuple:
    return (dataclasses.replace(receipt.host_run, host="host-b"),)


def _not_passed(receipt: FaceMatchReceipt) -> dict[str, str]:
    return {g.name: g.status for g in receipt.gates if g.status != "passed"}


def test_one_host_is_incomplete_and_two_agreeing_hosts_pass(alone) -> None:
    assert tuple(gate.name for gate in alone.gates) == GATE_NAMES
    assert _not_passed(alone) == {"determinism": "not_measured"}
    assert alone.status == "incomplete"
    both = _match(evidence=_evidence(peer_runs=_peers(alone)))
    assert both.status == "passed" and not _not_passed(both)


def test_matched_mesh_is_dense_sealed_and_topology_invariant(alone) -> None:
    deltas = alone.mesh.vertices - SKIN.vertices
    weights = face_weights(SKIN.vertices)
    others = np.setdiff1d(np.flatnonzero(weights == 1.0), BASIS.vertex_indices)
    assert np.any(deltas[others] != 0.0, axis=1).mean() > 0.99
    assert np.all(deltas[weights == 0.0] == 0.0)
    assert alone.mesh.vertices.shape == SKIN.vertices.shape
    assert np.array_equal(alone.mesh.faces, SKIN.faces)
    assert np.linalg.norm(deltas, axis=1).max() <= BASIS.max_shift
    assert np.allclose(alone.fit.coefficients, COEFFICIENTS, atol=1e-5)


def test_dense_fit_passes_rig_qc_where_the_landmark_only_fit_tears(alone) -> None:
    sparse_basis = dataclasses.replace(BASIS, dense_identity=None)
    view = BASIS.bind[BASIS.vertex_indices] + BASIS.identity @ COEFFICIENTS
    sparse = fit_face_identity(sparse_basis, [view]).identity
    rig = _evidence()
    torn = evaluate_rig_qc(sparse, rig.jaw_weights, rig.neck_weights, faces=SKIN.faces)
    assert not torn.passed and torn.jaw_edge_stretch > 1.0
    assert alone.rig.passed and alone.rig.jaw_edge_stretch < 0.25
    with pytest.raises(ValueError, match="dense"):
        _match(basis=sparse_basis)


def test_a_strong_dense_identity_can_still_fail_rig_qc() -> None:
    """Measured, not wished: one full width slider alone stretches past 0.25."""
    wide = np.eye(len(COEFFICIENTS))[0]
    fit = [_photo(yaw, i, wide) for i, yaw in enumerate(FIT_YAWS)]
    held = [_photo(yaw, 10 + i, wide) for i, yaw in enumerate(HELD_YAWS)]
    receipt = _match(fit, held)
    assert receipt.status == "failed"
    assert receipt.failed_gates == ("rig_qc",)


def test_held_out_photos_never_enter_the_fit(alone) -> None:
    rival = [_photo(yaw, 10, -4.0 * COEFFICIENTS) for yaw in HELD_YAWS]
    receipt = _match(held=rival)
    assert np.array_equal(receipt.mesh.vertices, alone.mesh.vertices)
    assert receipt.failed_gates == ("held_out_landmark_rms",)
    with pytest.raises(HeldOutSplitError, match="also a fitted photo"):
        _match(held=[HELD[0], FIT[1]])


def test_an_occluded_fitted_photo_is_still_refused_as_held_out() -> None:
    occluded = FIT[1].copy()
    occluded[0] = np.nan
    with pytest.raises(HeldOutSplitError, match="also a fitted photo"):
        _match(fit=[FIT[0], occluded, FIT[2]], held=[HELD[0], occluded])


def test_held_out_pose_must_be_near_a_fitted_pose(alone) -> None:
    assert alone.held_out_pose_gaps_deg == pytest.approx((8.0, 8.0), abs=1e-3)
    with pytest.raises(HeldOutSplitError, match=r"held-out view 1 .*30\.0"):
        _match(held=[HELD[0], _photo(60.0, 11)])


def test_each_failing_gate_is_named(alone, monkeypatch) -> None:
    peers = _peers(alone)
    stranger = _evidence(peer_runs=peers)
    stranger = dataclasses.replace(
        stranger, probe_embedding=-np.asarray(stranger.reference_embedding)
    )
    assert "sface_cosine" in _match(evidence=stranger).failed_gates
    pin = dataclasses.replace(alone.host_run.pin, thread_count=2)
    drifted = _evidence(peer_runs=(dataclasses.replace(peers[0], pin=pin),))
    receipt = _match(evidence=drifted)
    assert receipt.failed_gates == ("determinism",) and receipt.status == "failed"
    sealed = int(np.flatnonzero(face_weights(SKIN.vertices) == 0.0)[0])

    def tampered(*args, **kwargs):
        fit = fit_face_identity(*args, **kwargs)
        fit.identity.deltas[sealed, 0] = 0.001
        return fit

    monkeypatch.setattr(pipeline, "fit_face_identity", tampered)
    assert "boundary_zeroing" in _match().failed_gates


def test_receipt_refuses_missing_gates(alone) -> None:
    with pytest.raises(ValueError, match="gates"):
        dataclasses.replace(alone, gates=alone.gates[:-1])


def test_repeated_runs_are_bitwise_identical(alone) -> None:
    again = _match()
    assert again.mesh.vertices.tobytes() == alone.mesh.vertices.tobytes()
    assert again.gates == alone.gates and again.host_run == alone.host_run


def test_face_box_length_comes_from_the_visible_landmarks() -> None:
    points = np.array([[9.0, 0, 0], [0, 0.3, 0.1], [0, 0.1, 0.5], [np.nan] * 3])
    assert face_box_length(points) == pytest.approx(0.5)
    for bad in (points[1:], np.zeros((3, 3))):
        with pytest.raises(ValueError, match="face box"):
            face_box_length(bad)


def test_predict_view_is_what_score_view_scores(alone) -> None:
    view = BASIS.bind[BASIS.vertex_indices] + 0.01
    predicted = predict_view(alone.fit, BASIS, view)
    assert score_view(alone.fit, BASIS, view) == landmark_rms(predicted, view)


def test_mesh_must_be_the_basis_mesh() -> None:
    other = Mesh(SKIN.vertices + 1e-3, SKIN.faces)
    with pytest.raises(ValueError, match="mesh"):
        match_face_photos(other, BASIS, CORRESPONDENCE, FIT, HELD, _evidence())


def test_module_imports_nothing_outside_the_permissive_stack() -> None:
    tree = ast.parse(Path(pipeline.__file__).read_text(encoding="utf-8"))
    names = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    names |= {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
    }
    allowed = ("__future__", "collections", "dataclasses", "math", "numpy", "src.")
    assert all(name.startswith(allowed) for name in names)
