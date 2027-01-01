"""Admitted-interval evidence record for the full-mesh package (Refs #15808 WP-4).

The machine-readable half of WP-4: torque-channel extrema, forward-replay
errors and provenance, computed only on frames the admission block marks
valid, with no subject or solution identifiers.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.optimization.admission import (
    FRAME_VALID,
    PREREGISTERED_TOLERANCES,
    TORQUE_CHANNELS,
)
from src.shared.python.optimization.admitted_evidence import (
    ALLOCATION_ONLY,
    EVIDENCE_SCHEMA,
    FORWARD_REPLAYED,
    AdmittedEvidenceError,
    build_admitted_evidence,
    evidence_to_json,
    verify_admitted_evidence,
)
from src.shared.python.optimization.solution_bundle import (
    SolutionBundleError,
    validate_bundle_admission,
)
from tests.unit.optimization.test_solution_bundle import _bundle
from tests.unit.optimization.test_solution_bundle_admission import _admitted

pytestmark = pytest.mark.unit

REPLAY_TOL_RAD = PREREGISTERED_TOLERANCES["replay_joint_rms_rad"]
#: fraction of the replay tolerance used for a passing offset
PASSING_FRACTION = 0.5
#: an out-of-interval outlier this large must never reach the record
OUTLIER = 1.0e6
#: identifiers in the fixture that must not survive de-identification
IDENTIFYING_STRINGS = ("sol-0001", "match-0000", "c" * 64, "carry_m", "rigid shaft")


def _with_replay_offset(bundle, offset: float, outside: float = 0.0):
    """Return ``bundle`` whose rollout differs from q_ref by ``offset`` when valid."""
    arrays = dict(bundle.arrays)
    valid = np.asarray(arrays[FRAME_VALID])
    q_ref = np.asarray(arrays["q_ref"])
    delta = np.where(valid[:, None], offset, outside)
    arrays["q_rollout"] = q_ref + delta
    arrays["qd_rollout"] = np.asarray(arrays["qd_ref"]) + delta
    return replace(bundle, arrays=arrays)


def _with_feedforward_spike(bundle, index: int, value: float):
    """Return ``bundle`` with one feed-forward spike, keeping the torque identity."""
    arrays = {k: np.array(v, copy=True) for k, v in bundle.arrays.items()}
    arrays["tau_feedforward"][index, 0] += value
    arrays["tau_realized"][index, 0] += value
    return replace(bundle, arrays=arrays)


def _outside_and_inside_indices(bundle) -> tuple[int, int]:
    valid = np.asarray(bundle.arrays[FRAME_VALID])
    return int(np.flatnonzero(~valid)[0]), int(np.flatnonzero(valid)[0])


def test_legacy_bundle_without_admission_is_refused() -> None:
    """No admission block means no quantitative claim at all."""
    with pytest.raises(AdmittedEvidenceError, match="admission"):
        build_admitted_evidence(_bundle())


def test_non_bundle_is_refused() -> None:
    with pytest.raises(AdmittedEvidenceError, match="SolutionBundle"):
        build_admitted_evidence({"admission": {}})  # type: ignore[arg-type]


def test_inconsistent_in_memory_admission_fails_closed() -> None:
    """An unsaved bundle is still checked against the WP-0c contract."""
    bundle = _admitted()
    arrays = dict(bundle.arrays)
    arrays["tau_realized"] = np.asarray(arrays["tau_realized"]) + 1.0
    with pytest.raises(SolutionBundleError, match="tau_realized"):
        build_admitted_evidence(replace(bundle, arrays=arrays))


def test_interval_block_reports_admitted_frames_only() -> None:
    bundle = _admitted()
    time = np.asarray(bundle.arrays["time"])
    valid = np.asarray(bundle.arrays[FRAME_VALID])
    interval = build_admitted_evidence(bundle)["interval"]

    assert interval["t_start"] == bundle.admission["interval"]["t_start"]
    assert interval["t_end"] == bundle.admission["interval"]["t_end"]
    assert interval["n_recorded"] == time.shape[0]
    assert interval["n_admitted"] == int(valid.sum())
    assert interval["t_first_admitted"] == float(time[valid][0])
    assert interval["t_last_admitted"] == float(time[valid][-1])


def test_extrema_ignore_frames_outside_the_admitted_interval() -> None:
    bundle = _admitted()
    outside, _ = _outside_and_inside_indices(bundle)
    baseline = build_admitted_evidence(bundle)["torque_extrema"]
    spiked = build_admitted_evidence(_with_feedforward_spike(bundle, outside, OUTLIER))

    assert spiked["torque_extrema"] == baseline


def test_extrema_report_value_and_time_inside_the_interval() -> None:
    bundle = _admitted()
    _, inside = _outside_and_inside_indices(bundle)
    base = float(np.asarray(bundle.arrays["tau_feedforward"])[inside, 0])
    record = build_admitted_evidence(_with_feedforward_spike(bundle, inside, OUTLIER))
    joint = bundle.joint_order[0]
    stats = record["torque_extrema"]["tau_feedforward"][joint]
    time = float(np.asarray(bundle.arrays["time"])[inside])

    assert stats["max"] == base + OUTLIER
    assert stats["t_max"] == time
    assert stats["max_abs"] == base + OUTLIER
    assert set(record["torque_extrema"]) == set(TORQUE_CHANNELS)


def test_replay_errors_use_admitted_frames_only() -> None:
    offset = PASSING_FRACTION * REPLAY_TOL_RAD
    bundle = _with_replay_offset(_admitted(), offset, outside=OUTLIER)
    replay = build_admitted_evidence(bundle)["replay"]

    assert replay["q"]["rms_pooled"] == pytest.approx(offset)
    for joint in bundle.joint_order:
        assert replay["q"]["per_joint"][joint]["rms"] == pytest.approx(offset)
        assert replay["q"]["per_joint"][joint]["max_abs"] == pytest.approx(offset)
    assert replay["qd"]["rms_pooled"] == pytest.approx(offset)


def test_badge_is_forward_replayed_below_the_preregistered_tolerance() -> None:
    bundle = _with_replay_offset(_admitted(), PASSING_FRACTION * REPLAY_TOL_RAD)
    record = build_admitted_evidence(bundle)

    assert record["badge"] == FORWARD_REPLAYED
    assert record["replay"]["q"]["tolerance_rad"] == REPLAY_TOL_RAD


def test_badge_stays_allocation_only_at_or_above_the_tolerance() -> None:
    """The gate is strict: an RMS equal to the tolerance is not admitted replay."""
    at_tol = build_admitted_evidence(_with_replay_offset(_admitted(), REPLAY_TOL_RAD))
    assert at_tol["badge"] == ALLOCATION_ONLY


def test_badge_values_match_the_render_contract() -> None:
    """The record and the WP-0b video badge must use the same two words."""
    diagnostic_contract = pytest.importorskip(
        "src.tools.native_viewer_export.diagnostic_contract"
    )
    badges = {badge.value for badge in diagnostic_contract.ReplayBadge}
    assert badges == {ALLOCATION_ONLY, FORWARD_REPLAYED}


def test_record_is_deidentified() -> None:
    text = evidence_to_json(build_admitted_evidence(_admitted()))
    for value in IDENTIFYING_STRINGS:
        assert value not in text


def test_provenance_pins_code_model_and_controller() -> None:
    bundle = _admitted()
    provenance = build_admitted_evidence(bundle)["provenance"]

    assert provenance["git_sha"] == bundle.git_sha
    assert provenance["model_hash"] == bundle.model_hash
    assert provenance["bundle_schema_version"] == bundle.schema_version
    assert provenance["controller"] == bundle.admission["controller"]
    assert provenance["tolerances"] == PREREGISTERED_TOLERANCES


def test_digest_covers_the_record_and_changes_with_admitted_data() -> None:
    bundle = _admitted()
    record = build_admitted_evidence(bundle)
    body = {key: value for key, value in record.items() if key != "digest_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)

    assert record["schema"] == EVIDENCE_SCHEMA
    assert record["digest_sha256"] == hashlib.sha256(canonical.encode()).hexdigest()
    _, inside = _outside_and_inside_indices(bundle)
    changed = build_admitted_evidence(_with_feedforward_spike(bundle, inside, OUTLIER))
    assert changed["digest_sha256"] != record["digest_sha256"]


def test_json_is_strict_and_round_trips() -> None:
    record = build_admitted_evidence(_admitted())
    assert json.loads(evidence_to_json(record)) == record


@pytest.mark.parametrize("bad", [None, [], "record"])
def test_evidence_to_json_rejects_non_records(bad: object) -> None:
    with pytest.raises(AdmittedEvidenceError, match="record"):
        evidence_to_json(bad)  # type: ignore[arg-type]


def test_evidence_to_json_rejects_non_finite_values() -> None:
    record = build_admitted_evidence(_admitted())
    record["interval"]["t_start"] = float("nan")
    with pytest.raises(AdmittedEvidenceError, match="finite"):
        evidence_to_json(record)


def test_evidence_and_bundle_share_one_admission_validator() -> None:
    """The record reuses the bundle's own admission check, so the two cannot drift."""
    admitted = _admitted()
    validate_bundle_admission(admitted)
    arrays = dict(admitted.arrays)
    arrays[FRAME_VALID] = np.asarray(arrays[FRAME_VALID])[:-1]
    broken = replace(admitted, arrays=arrays)
    with pytest.raises(SolutionBundleError) as from_bundle:
        validate_bundle_admission(broken)
    with pytest.raises(SolutionBundleError) as from_evidence:
        build_admitted_evidence(broken)
    assert str(from_evidence.value) == str(from_bundle.value)


def test_verify_accepts_fresh_and_json_round_tripped_record() -> None:
    bundle = _admitted()
    record = build_admitted_evidence(bundle)
    assert verify_admitted_evidence(bundle, record)["badge"] == record["badge"]
    assert (
        verify_admitted_evidence(bundle, json.loads(evidence_to_json(record))) == record
    )


def _resealed(record: dict) -> dict:
    body = {k: v for k, v in record.items() if k != "digest_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    record["digest_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return record


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.update(badge=ALLOCATION_ONLY),
        lambda r: r["torque_extrema"]["tau_feedforward"][r["joint_order"][0]].update(
            max=999.0
        ),
        lambda r: r["replay"]["q"].update(rms_pooled=0.0),
        lambda r: r["provenance"].update(git_sha="0" * 40),
        lambda r: r["interval"].update(n_admitted=1),
        lambda r: r.update(schema="upstreamdrift.admitted_evidence.v999"),
    ],
)
def test_verify_rejects_forged_record_even_when_resealed(mutate) -> None:
    """A forged statistic must fail recomputation, not just its own digest."""
    bundle = _with_replay_offset(_admitted(), PASSING_FRACTION * REPLAY_TOL_RAD)
    forged = build_admitted_evidence(bundle)
    mutate(forged)
    record = _resealed(forged)
    with pytest.raises(AdmittedEvidenceError):
        verify_admitted_evidence(bundle, record)


def test_verify_rejects_forged_digest_and_mismatched_bundle() -> None:
    bundle = _admitted()
    record = build_admitted_evidence(bundle)
    record["digest_sha256"] = "0" * 64
    with pytest.raises(AdmittedEvidenceError, match="digest"):
        verify_admitted_evidence(bundle, record)
    _, inside = _outside_and_inside_indices(bundle)
    forged = build_admitted_evidence(bundle)
    with pytest.raises(AdmittedEvidenceError):
        verify_admitted_evidence(
            _with_feedforward_spike(bundle, inside, OUTLIER), forged
        )


@pytest.mark.parametrize("bad", [None, [], "record", 42, True])
def test_verify_rejects_non_record_types(bad: object) -> None:
    with pytest.raises(AdmittedEvidenceError, match="record"):
        verify_admitted_evidence(_admitted(), bad)  # type: ignore[arg-type]


def test_verify_rejects_extra_missing_and_non_finite_keys() -> None:
    bundle = _admitted()
    record = build_admitted_evidence(bundle)
    with pytest.raises(AdmittedEvidenceError):
        verify_admitted_evidence(bundle, {**record, "extra": 1})
    missing = {k: v for k, v in record.items() if k != "replay"}
    with pytest.raises(AdmittedEvidenceError):
        verify_admitted_evidence(bundle, missing)
    non_finite = build_admitted_evidence(bundle)
    non_finite["interval"]["t_start"] = float("inf")
    with pytest.raises(AdmittedEvidenceError):
        verify_admitted_evidence(bundle, non_finite)
    bool_count = build_admitted_evidence(bundle)
    bool_count["interval"]["n_admitted"] = True
    with pytest.raises(AdmittedEvidenceError):
        verify_admitted_evidence(bundle, bool_count)


@pytest.mark.parametrize("bad_value", [float("nan"), float("-inf"), object(), {1, 2}])
def test_verify_rejects_non_finite_or_unserializable_values(bad_value: object) -> None:
    record = build_admitted_evidence(_admitted())
    record["interval"]["t_start"] = bad_value  # type: ignore[assignment]
    with pytest.raises(AdmittedEvidenceError):
        verify_admitted_evidence(_admitted(), record)


def test_verify_rejects_non_string_keys_and_non_string_digest() -> None:
    bundle = _admitted()
    record = build_admitted_evidence(bundle)
    with pytest.raises(AdmittedEvidenceError):
        verify_admitted_evidence(bundle, {**record, 1: "extra"})  # type: ignore[dict-item]
    bad_digest = build_admitted_evidence(bundle)
    bad_digest["digest_sha256"] = True  # type: ignore[assignment]
    with pytest.raises(AdmittedEvidenceError):
        verify_admitted_evidence(bundle, bad_digest)
