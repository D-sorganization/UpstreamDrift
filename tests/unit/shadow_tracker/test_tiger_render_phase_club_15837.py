"""Red-first: the Tiger 2000 render must consume the reviewed held-out phase
annotations and declare the 975D club its pinned model carries (#15837). The
five-keyframe visual QC gate failed live because ``early_downswing`` was a
wrist-height guess landing still at the top (#15837 brick-claude checkpoint).
These guards pin both seams, and that the fit, facing gate and QC thresholds do
not silently change.
"""

from __future__ import annotations

import importlib
import inspect
import json

import pytest

pytestmark = pytest.mark.unit

# Top at frame 4 and impact at 7, so the quarter-point hint lands on frame 5.
# Downswing is annotated twice so onset selection is observable, and the
# reviewer's impact (8) and finish (10) differ from the derived hint (7 and 11).
_SWING = (6.0, 6.0, 5.0, 4.0, 2.0, 3.0, 5.0, 7.0, 6.0, 5.0, 4.0, 3.0)
_DIGESTS = tuple(f"{i:064x}" for i in range(len(_SWING)))
_LABELS = "0:address 4:top 6:downswing 7:downswing 8:impact 10:finish"
_PHASES = ("address", "top", "downswing", "impact", "finish")
_QC = ("address", "top", "early_downswing", "impact", "follow_through")
_KP = {"left_wrist": (640.0, 300.0)}
_METHOD = "independent_human_annotation_on_pinned_decoded_frames"


def _module():
    try:
        import cv2  # noqa: F401
        import mujoco  # noqa: F401
    except (ImportError, OSError) as exc:  # pragma: no cover - host dependent
        pytest.skip(f"render deps unavailable: {exc}")
    return importlib.import_module("scripts.render_tiger_2000_comparison")


def _rows(digests):
    """Observation rows carrying the digest identity the held-out set binds to."""
    return [
        {
            "frame": {"frame_id": f"frame-{i}", "frame_sha256": d},
            "observation": {
                "status": "detected",
                "confidence": 0.9,
                "landmarks": {
                    "left_wrist": {"x": 0.5, "y": y / 1440.0},
                    "right_wrist": {"x": 0.52, "y": y / 1440.0},
                },
            },
        }
        for i, (y, d) in enumerate(zip(_SWING, digests, strict=True))
    ]


def _annotation_set(digests, *, status="reviewed", drop=()):
    """A frozen held-out set labelling the synthetic clip, downswing onset at 6."""
    from src.shared.python.shadow_tracker import heldout_phase_annotations as ho
    from src.shared.python.shadow_tracker import markerless_scorecard as ms

    pairs = [(int(v), p) for v, p in (x.split(":") for x in _LABELS.split())]
    return ho.HeldoutPhaseAnnotations(
        schema_version=ho.HELDOUT_SCHEMA_VERSION,
        annotation_set_id="tiger-2000-heldout-test",
        status=status,
        annotator="test-annotator",
        pinned_reference=dict(ms.load_scorecard_gates().pinned_reference),
        required_phases=_PHASES,
        frames=tuple(
            ho.HeldoutFrameAnnotation(1080 + i, p, digests[i], _KP, 12.5 + i)
            for i, p in pairs
            if p not in drop
        ),
        independence=ho.IndependenceDeclaration("human_reviewed", False, False),
        noise_floor=ho.NoiseFloor("measured", 3.2, 1.1, 8),
        review=ho.AnnotationReview(_METHOD, True, "peer-reviewer", "2026-12-01"),
    )


def test_render_reads_the_frozen_annotation_set() -> None:
    """The seam must exist, be reached from the live path, and be configurable."""
    mod = _module()
    assert hasattr(mod, "keyframes_from_annotations")
    assert "load_heldout_annotations" in inspect.getsource(mod)
    assert "fit_swing(rows, annotations)" in inspect.getsource(mod.render_session)
    fit = inspect.getsource(mod.fit_swing)
    assert "keyframes_from_annotations" in fit
    # Per-frame labels are solver inputs, so they stay derived: replacing them
    # would move the fit the pinned review pose and hashes were produced from.
    assert "phases, _ = derive_phases(rows)" in fit and "tuple(phases)" in fit
    # A re-frozen set must be pointable without editing the render.
    base = ["--capture", "c", "--out", "o"]
    assert mod.parse_args(base).heldout_annotations.suffix == ".json"
    args = mod.parse_args([*base, "--heldout-annotations", "x.json"])
    assert args.heldout_annotations.name == "x.json"


def test_keyframes_land_on_the_annotated_frames() -> None:
    """Five distinct in-order keyframes, each on the row the reviewer labelled.

    The defect fixed: the wrist hint puts early downswing on frame 5, still high
    near the top, where the reviewer's annotated onset is frame 6.
    """
    mod = _module()
    hinted = mod.derive_phases(_rows(_DIGESTS))[1]
    stills, source = mod.keyframes_from_annotations(
        _rows(_DIGESTS), _annotation_set(_DIGESTS)
    )
    assert source == "heldout_annotations"
    assert tuple(stills) == mod.VISUAL_QC_KEYFRAMES
    assert list(stills.values()) == [0, 4, 6, 8, 10]
    assert hinted["early_downswing"] == 5 and stills["early_downswing"] == 6


def test_unusable_annotation_set_falls_back_and_says_so() -> None:
    """Certifying the gate on an unreviewed or partial set would be dishonest,
    and a reviewed set missing a phase must fall back rather than KeyError."""
    mod = _module()
    rows = _rows(_DIGESTS)
    for kwargs in ({"status": "pending"}, {"drop": ("impact",)}):
        stills, source = mod.keyframes_from_annotations(
            rows, _annotation_set(_DIGESTS, **kwargs)
        )
        assert source == "auto_derived_hints", kwargs
        assert stills == mod.derive_phases(rows)[1]


def test_shipped_set_leaves_keyframes_unchanged_and_is_recorded() -> None:
    """On the committed artifact (pending, no frames) the #16073 recipe still
    ships -- while the render now reads the set, and the receipt says so.
    """
    from src.shared.python.shadow_tracker import heldout_phase_annotations as ho

    mod = _module()
    shipped = ho.load_heldout_annotations()
    assert shipped.status == "pending" and not shipped.frames
    rows = _rows(_DIGESTS)
    stills, source = mod.keyframes_from_annotations(rows, shipped)
    assert source == "auto_derived_hints"
    assert stills == mod.derive_phases(rows)[1]
    assert json.dumps(mod.annotation_record(shipped))
    receipt = inspect.getsource(mod.build_receipt)
    for token in ("phase_source", "heldout_annotation_set", '"club"', '"pinned_model"'):
        assert token in receipt
    assert "auto-derived hints" in receipt


def test_foreign_or_reordered_set_fails_closed() -> None:
    """A set for another rendition must abort rather than quietly fall back.

    Falling back would let a stale digest pin certify the gate, which is what
    the image-digest binding exists to prevent; reviewer order and decode order
    must agree or the clip is not the one somebody reviewed.
    """
    mod = _module()
    stranger = _annotation_set(tuple(f"{i:064x}" for i in range(100, 112)))
    with pytest.raises(ValueError, match="absent from the capture"):
        mod.keyframes_from_annotations(_rows(_DIGESTS), stranger)
    swapped = list(_DIGESTS)
    swapped[4], swapped[8] = swapped[8], swapped[4]
    with pytest.raises(ValueError, match="order"):
        mod.keyframes_from_annotations(_rows(swapped), _annotation_set(_DIGESTS))


def test_pinned_model_is_verified_ahead_of_the_compile() -> None:
    """A drifted archive must abort before the receipt claims pinned provenance."""
    mod = _module()
    good = {"target_model_xml_sha256": "c" * 64}
    ok = mod.verify_pinned_model("c" * 64, good, {"model_xml_sha256": "c" * 64})
    assert ok["review_pose_bound"] and ok["gate_pin_matched"]
    with pytest.raises(ValueError, match="review pose"):
        mod.verify_pinned_model("c" * 64, {"target_model_xml_sha256": "d" * 64}, {})
    with pytest.raises(ValueError, match="gate pin"):
        mod.verify_pinned_model("c" * 64, good, {"model_xml_sha256": "e" * 64})
    scene = inspect.getsource(mod.open_scene)
    assert scene.index("verify_pinned_model") < scene.index("from_xml_path")


def test_club_block_reports_the_sourced_975d_against_the_pinned_club() -> None:
    """The render states which club the overlay carries, with numbers."""
    from src.shared.python.motion_matching.club_models import TIGER_2000_975D_PROVENANCE
    from src.shared.python.motion_matching.club_models import (
        TIGER_2000_975D_X100 as SPEC,
    )

    block = _module().club_identity_block(
        {
            "name": "driver",
            "length_m": 1.156,
            "total_mass_kg": 0.313,
            "shaft": {"profile_status": "default_not_measured"},
        }
    )
    assert block["sourced_length_m"] == SPEC.length_m
    assert block["sourced_total_mass_kg"] == pytest.approx(SPEC.total_mass_kg)
    assert block["pinned_length_m"] == 1.156
    assert block["length_divergence_m"] == pytest.approx(1.156 - SPEC.length_m)
    assert block["restatement_applied"] is False
    assert "deferred" in block["reason"]
    assert block["head_mass_status"] == TIGER_2000_975D_PROVENANCE["head_mass_status"]
    assert json.loads(json.dumps(block))["restatement_applied"] is False


def test_club_block_turns_applied_when_archive_matches_the_975d() -> None:
    """The guard is live, not a constant, and refuses an unreadable club record."""
    from src.shared.python.motion_matching.club_models import (
        TIGER_2000_975D_X100 as SPEC,
    )

    block = _module().club_identity_block(
        {
            "name": SPEC.name,
            "length_m": SPEC.length_m,
            "total_mass_kg": SPEC.total_mass_kg,
        }
    )
    assert block["restatement_applied"] is True
    assert block["length_divergence_m"] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="club record"):
        _module().club_identity_block({"name": "driver"})


def test_no_qc_threshold_or_gate_is_loosened() -> None:
    """The change may not buy a green gate by relaxing what the gate means."""
    mod = _module()
    assert mod.VISUAL_QC_KEYFRAMES == _QC
    assert mod._EARLY_DOWNSWING_FRACTION == 0.25
    session = inspect.getsource(mod.render_session)
    assert "gate_consistent" in session and "post_gate_verified" in session
    assert "raise RuntimeError" in session
