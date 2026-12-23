"""Failing-first offline zero-mock TDD suite for UpstreamDrift#12642."""

from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from typing import Any, Callable, Literal, cast

import numpy as np
import pytest

from src.shared.python.motion_matching.provenance_retention_record import (
    CANONICAL_2026_10_11_SWINGS_MM,
    EMPTY_SHA256,
    REPRO_TOL_CEILING_MM,
    CohortRetentionLedgerV1,
    DeletionAuthorizationRequestV1,
    DeletionBlockedError,
    ProvenanceDelegationError,
    ProvenanceRetentionError,
    ProvenanceValidatorFn,
    SwingRegenerationEntryV1,
    ToleranceWideningError,
    authorize_run_input_deletion,
    default_script_provenance_validator,
    evaluate_2026_10_11_cohort_record,
    verify_ledger_digest,
)

pytestmark = pytest.mark.unit


def _sha(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _e(
    sid: str = "canonical_driver",
    rec: float = 82.0,
    reg: float | None = 82.0,
    ok: bool = True,
    st: Literal["reproduced", "not_reproduced"] = "reproduced",
    rc: Literal["recoverable", "unrecoverable"] = "recoverable",
    gp: str | None = None,
    **over: object,
) -> SwingRegenerationEntryV1:
    r_np = np.float64(rec)
    g_np = None if reg is None else np.float64(reg)
    base = SwingRegenerationEntryV1(
        sid,
        "ceffab6c07",
        r_np,
        g_np,
        ok,
        st,
        rc,
        gp,
        f"provenance/2026-10-11/{sid}.json",
        _sha(sid),
    )
    return replace(base, **cast(Any, over)) if over else base


def _cohort(
    reg: float | None = None,
    claim: Literal["reproduced", "not_reproduced"] = "not_reproduced",
) -> tuple[SwingRegenerationEntryV1, ...]:
    g = "brick_run_inputs_deleted_prior_to_datastore_ingest"
    return (
        _e("mujoco_hip_zero_twist_driver", 73.6, reg, False, claim, "unrecoverable", g),
        _e("canonical_driver", 82.0, 82.06),
        _e("hip_zero_twist_7iron", 82.8, 82.72),
        _e("drake_own_fit_driver", 86.4, 86.49),
    )


def _eval(
    entries: tuple[SwingRegenerationEntryV1, ...],
    tol: float = 0.1,
    fn: ProvenanceValidatorFn = lambda _p, _d: True,
) -> CohortRetentionLedgerV1:
    return evaluate_2026_10_11_cohort_record(
        entries,
        evaluated_at_utc="2026-12-17T05:00:00Z",
        repro_tol_mm=tol,
        provenance_validator=fn,
    )


def test_tv01_retention_guard_blocks_until_datastore_and_receipt_verified() -> None:
    calls: list[str] = []

    def ok(rel: str, dig: str) -> bool:
        calls.append(f"{rel}:{dig[:8]}")
        return True

    req = DeletionAuthorizationRequestV1(
        "canonical_driver",
        "runs/2026-10-11/canonical_driver/manifest.json",
        True,
        True,
        _sha("ds"),
        _sha("rcpt"),
        "2026-12-17T05:00:00Z",
    )
    permit = authorize_run_input_deletion(req, provenance_validator=ok)
    assert permit.deletion_permitted and len(calls) == 1
    for bad in (
        {"datastore_ingested": False},
        {"provenance_complete_verified": False},
        {"datastore_record_sha256": EMPTY_SHA256},
    ):
        with pytest.raises(ProvenanceRetentionError):
            authorize_run_input_deletion(replace(req, **bad), provenance_validator=ok)


def test_tv02_cohort_3_reproduced_within_0p1mm_and_1_unrecoverable() -> None:
    assert REPRO_TOL_CEILING_MM == 0.1 and len(CANONICAL_2026_10_11_SWINGS_MM) == 4
    ledger = _eval(_cohort())
    assert ledger.reproduced_count == 3 and ledger.unrecoverable_count == 1
    assert ledger.owner_closure_gated is True
    assert ledger.repro_tol_mm == pytest.approx(0.1, abs=1e-15)
    assert ledger.repro_tol_m == pytest.approx(1.0e-4, abs=1e-18)
    by_id = {r.swing_id: r for r in ledger.outcomes}
    hip = by_id["mujoco_hip_zero_twist_driver"]
    assert hip.reproduction_status == "not_reproduced"
    assert hip.recoverability == "unrecoverable"
    assert hip.owner_refit_decision == "pending_owner_ruling"
    delta_mm = by_id["canonical_driver"].abs_fd_delta_mm
    delta_m = by_id["canonical_driver"].abs_fd_delta_m
    assert delta_mm is not None and delta_m is not None
    assert math.isclose(delta_mm, 0.06, abs_tol=1e-12)
    assert math.isclose(delta_m, 6.0e-5, abs_tol=1e-15)
    assert verify_ledger_digest(ledger) is True


@pytest.mark.parametrize("bad_tol", [0.100001, 0.25, 1.0, 0.0, -0.05])
def test_tv03_rejects_widening_0p1mm_criterion(bad_tol: float) -> None:
    with pytest.raises((ToleranceWideningError, ProvenanceRetentionError)):
        _eval(_cohort(), tol=bad_tol)


def test_tv04_rejects_spoofed_reproduced_on_exceedance_or_deleted_inputs() -> None:
    with pytest.raises(ProvenanceRetentionError):
        _eval(_cohort(reg=73.85, claim="reproduced"))


def test_tv05_dry_delegation_failure_propagates_fail_closed() -> None:
    with pytest.raises(ProvenanceDelegationError):
        _eval(_cohort(), fn=lambda p, _d: "canonical_driver" not in p)


@pytest.mark.parametrize(
    "bad_num",
    [True, False, np.bool_(True), float("nan"), float("inf"), float("-inf"), -1.0],
)
def test_tv06_pre_coercion_rejects_bool_nan_inf_and_negative_fd(
    bad_num: object,
) -> None:
    with pytest.raises(ProvenanceRetentionError):
        _e(recorded_fd_mm=bad_num)


@pytest.mark.parametrize(
    "bad_path",
    [
        r"D:\FleetData\s.json",
        "/Users/a/s.json",
        "/home/r/c.mp4",
        "file:///tmp/r.json",
        "provenance/../s.json",
        "provenance/2026-10-11/raw.c3d",
    ],
)
def test_tv07_rejects_private_paths_and_raw_capture_extensions(bad_path: str) -> None:
    with pytest.raises(ProvenanceRetentionError):
        _e(artifact_relpath=bad_path)


def _verdict_fn(verdict: object) -> ProvenanceValidatorFn:
    """Build a validator that returns ``verdict`` regardless of its type."""
    return cast(ProvenanceValidatorFn, lambda _p, _d: cast(Any, verdict))


@pytest.mark.parametrize("verdict", ["False", "True", 1, np.bool_(True), None])
def test_tv08_deletion_gate_fails_closed_on_non_bool_validator_verdict(
    verdict: object,
) -> None:
    req = DeletionAuthorizationRequestV1(
        "canonical_driver",
        "runs/2026-10-11/canonical_driver/manifest.json",
        True,
        True,
        _sha("ds"),
        _sha("rcpt"),
        "2026-12-17T05:00:00Z",
    )
    with pytest.raises(DeletionBlockedError):
        authorize_run_input_deletion(req, provenance_validator=_verdict_fn(verdict))


@pytest.mark.parametrize("verdict", ["False", 1, np.bool_(True), None])
def test_tv09_cohort_fails_closed_on_non_bool_validator_verdict(
    verdict: object,
) -> None:
    with pytest.raises(ProvenanceDelegationError):
        _eval(_cohort(), fn=_verdict_fn(verdict))


def test_tv10_overflowing_integer_fd_raises_contract_error() -> None:
    with pytest.raises(ProvenanceRetentionError):
        _e(recorded_fd_mm=10**400)


def test_tv11_non_request_argument_raises_contract_error() -> None:
    with pytest.raises(DeletionBlockedError):
        authorize_run_input_deletion(
            cast(Any, {}), provenance_validator=_verdict_fn(True)
        )


@pytest.mark.parametrize(
    "bad_entries",
    [[{}] * 4, None, iter(()), "abcd"],
    ids=["dicts", "none", "generator", "str"],
)
def test_tv12_malformed_entries_raise_contract_error(bad_entries: object) -> None:
    with pytest.raises(ProvenanceRetentionError):
        _eval(cast(Any, bad_entries))


def test_tv13_verify_ledger_digest_rejects_non_ledger() -> None:
    with pytest.raises(ProvenanceRetentionError):
        verify_ledger_digest(cast(Any, "x"))


def test_tv15_verify_ledger_digest_rejects_nonserializable_payload() -> None:
    ledger = _eval(_cohort())
    tampered = replace(ledger, repro_tol_mm=cast(Any, object()))
    with pytest.raises(ProvenanceRetentionError):
        verify_ledger_digest(tampered)


def test_tv16_verify_ledger_digest_rejects_nonserializable_outcomes() -> None:
    ledger = _eval(_cohort())
    tampered = replace(ledger, outcomes=cast(Any, (object(),)))
    with pytest.raises(ProvenanceRetentionError):
        verify_ledger_digest(tampered)


def test_tv17_future_verification_timestamp_is_rejected() -> None:
    req = DeletionAuthorizationRequestV1(
        "canonical_driver",
        "runs/2026-10-11/canonical_driver/manifest.json",
        True,
        True,
        _sha("ds"),
        _sha("rcpt"),
        "2999-01-01T00:00:00+00:00",
    )
    with pytest.raises(DeletionBlockedError):
        authorize_run_input_deletion(req, provenance_validator=_verdict_fn(True))
    with pytest.raises(ProvenanceRetentionError):
        evaluate_2026_10_11_cohort_record(
            _cohort(),
            evaluated_at_utc="2999-01-01T00:00:00+00:00",
            provenance_validator=_verdict_fn(True),
        )


@pytest.mark.parametrize(
    "bad_digest",
    [5, None, "not-a-sha256", "", "0" * 63],
    ids=["int", "none", "nonhex", "empty", "short"],
)
def test_tv14_verify_ledger_digest_rejects_malformed_seal(
    bad_digest: object,
) -> None:
    ledger = _eval(_cohort())
    tampered = replace(ledger, ledger_sha256=cast(Any, bad_digest))
    with pytest.raises(ProvenanceRetentionError):
        verify_ledger_digest(tampered)


@pytest.mark.parametrize(
    "forge",
    [
        {"unrecoverable_count": 0},
        {"owner_closure_gated": False},
        {"outcome_status": "reproduced"},
    ],
    ids=["unrecoverable_count", "owner_closure_gated", "outcome_status"],
)
def test_tv18_verify_ledger_digest_returns_false_for_forged_content(
    forge: dict[str, object],
) -> None:
    ledger = _eval(_cohort())
    if "outcome_status" in forge:
        hip = replace(ledger.outcomes[0], reproduction_status="reproduced")
        forged = replace(ledger, outcomes=(hip, *ledger.outcomes[1:]))
    else:
        forged = replace(ledger, **cast(Any, forge))
    assert forged != ledger and forged.ledger_sha256 == ledger.ledger_sha256
    assert verify_ledger_digest(forged) is False


def test_tv19_deleted_inputs_within_tolerance_claimed_reproduced_is_spoofed() -> None:
    g = "brick_run_inputs_deleted_prior_to_datastore_ingest"
    hip = _e("mujoco_hip_zero_twist_driver", 73.6, 73.65, False, gp=g)
    with pytest.raises(ProvenanceRetentionError, match="spoofed"):
        _eval((hip, *_cohort()[1:]))


def _write_record(root: Path, record: object) -> tuple[str, str]:
    rel = "provenance/2026-10-11/canonical_driver.json"
    raw = json.dumps(record).encode("utf-8")
    (root / rel).parent.mkdir(parents=True)
    (root / rel).write_bytes(raw)
    return rel, hashlib.sha256(raw).hexdigest()


_COMPLETE_RECORD: dict[str, object] = {
    "swing_id": "canonical_driver",
    "commit": "ceffab6c07",
    "command": "python3 -m motion_matching.fit canonical_driver",
    "inputs_sha256": hashlib.sha256(b"inputs").hexdigest(),
    "artifacts": [{"sha256": hashlib.sha256(b"artifact").hexdigest()}],
    "regeneration_check": {
        "recorded_metrics_mm": {"fd": 82.0},
        "regenerated_metrics_mm": {"fd": 82.0},
    },
}


def test_tv20_default_validator_accepts_complete_matching_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    rel, digest = _write_record(tmp_path, _COMPLETE_RECORD)
    assert default_script_provenance_validator(rel, digest) is True
    assert default_script_provenance_validator(rel, _sha("other")) is False


def test_tv21_default_validator_rejects_incomplete_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    incomplete = {k: v for k, v in _COMPLETE_RECORD.items() if k != "command"}
    rel, digest = _write_record(tmp_path, incomplete)
    assert default_script_provenance_validator(rel, digest) is False


def test_tv22_default_validator_refuses_traversal_to_a_valid_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _, digest = _write_record(tmp_path, _COMPLETE_RECORD)
    dotted = "provenance/2026-10-11/../2026-10-11/canonical_driver.json"
    with pytest.raises(ProvenanceDelegationError):
        default_script_provenance_validator(dotted, digest)


@pytest.mark.parametrize("case", ["missing", "non_mapping", "deeply_nested"])
def test_tv22b_default_validator_raises_on_unreadable_record(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    if case == "deeply_nested":
        rel = "provenance/2026-10-11/nested.json"
        raw = ("[" * 100000 + "]" * 100000).encode("utf-8")
        (tmp_path / rel).parent.mkdir(parents=True)
        (tmp_path / rel).write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        target = rel
    else:
        rel, digest = _write_record(tmp_path, [_COMPLETE_RECORD])
        target = "provenance/2026-10-11/absent.json" if case == "missing" else rel
    with pytest.raises(ProvenanceDelegationError):
        default_script_provenance_validator(target, digest)


def test_tv23_recoverability_contradicting_derived_outcome_is_refused() -> None:
    hip, *rest = _cohort()
    with pytest.raises(ProvenanceRetentionError, match="recoverability"):
        _eval((replace(hip, recoverability="recoverable"), *rest))
    with pytest.raises(ProvenanceRetentionError, match="recoverability"):
        _eval((hip, replace(rest[0], recoverability="unrecoverable"), *rest[1:]))


def test_tv24_verify_ledger_digest_rejects_cyclic_outcomes_payload() -> None:
    ledger = _eval(_cohort())
    circ: list[object] = []
    circ.append(circ)
    forged = replace(ledger, outcomes=cast(Any, (circ,)))
    with pytest.raises(ProvenanceRetentionError):
        verify_ledger_digest(forged)


def test_tv25_deletion_request_to_dict_rejects_cyclic_payload() -> None:
    circ: list[object] = []
    circ.append(circ)
    with pytest.raises(ProvenanceRetentionError):
        DeletionAuthorizationRequestV1(
            cast(Any, circ),
            "runs/2026-10-11/canonical_driver/manifest.json",
            True,
            True,
            _sha("ds"),
            _sha("rcpt"),
            "2026-12-17T05:00:00Z",
        )


@pytest.mark.parametrize(
    "bad_ts",
    ["2026-12-17 05:00:00+00:00", "20261217T050000+00:00"],
    ids=["space_separator", "basic_format"],
)
def test_tv26_non_rfc3339_timestamps_are_rejected(bad_ts: str) -> None:
    with pytest.raises(ProvenanceRetentionError):
        DeletionAuthorizationRequestV1(
            "canonical_driver",
            "runs/2026-10-11/canonical_driver/manifest.json",
            True,
            True,
            _sha("ds"),
            _sha("rcpt"),
            bad_ts,
        )
    with pytest.raises(ProvenanceRetentionError):
        evaluate_2026_10_11_cohort_record(
            _cohort(),
            evaluated_at_utc=bad_ts,
            provenance_validator=_verdict_fn(True),
        )


def test_tv27_underclaimed_reproduction_is_refused() -> None:
    entries = _cohort()
    underclaimed = replace(entries[1], claimed_status="not_reproduced")
    with pytest.raises(ProvenanceRetentionError, match="underclaimed"):
        _eval((entries[0], underclaimed, *entries[2:]))


def test_tv28_trailing_newline_digest_and_relpath_are_rejected() -> None:
    with pytest.raises(ProvenanceRetentionError):
        _e(provenance_sha256=_sha("x") + "\n")
    with pytest.raises(ProvenanceRetentionError):
        _e(artifact_relpath="provenance/2026-10-11/canonical_driver.json\n")


def test_tv29_default_validator_refuses_symlink_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    outside = tmp_path.parent / f"{tmp_path.name}-outside-16896"
    outside.mkdir(exist_ok=True)
    raw = json.dumps(_COMPLETE_RECORD).encode("utf-8")
    (outside / "rec.json").write_bytes(raw)
    try:
        os.symlink(outside, tmp_path / "provenance", target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")
    with pytest.raises(ProvenanceDelegationError):
        default_script_provenance_validator(
            "provenance/rec.json", hashlib.sha256(raw).hexdigest()
        )


def test_tv30_default_validator_refuses_oversize_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    rel = "provenance/2026-10-11/canonical_driver.json"
    raw = json.dumps(_COMPLETE_RECORD).encode("utf-8") + b" " * 1_100_000
    (tmp_path / rel).parent.mkdir(parents=True)
    (tmp_path / rel).write_bytes(raw)
    with pytest.raises(ProvenanceDelegationError):
        default_script_provenance_validator(rel, hashlib.sha256(raw).hexdigest())


def test_tv31_shared_numeric_coercion_normalizes_negative_zero() -> None:
    from src.shared.python.motion_matching.provenance_retention_record import (
        _as_nonneg,
        _as_pos,
        _nonneg,
        _pos,
    )

    # -0.0 is accepted as non-negative and normalized to +0.0 by _nz.
    assert _nonneg(-0.0, "x") == 0.0
    assert math.copysign(1.0, _nonneg(-0.0, "x")) == 1.0
    coerced = _as_nonneg(-0.0)
    assert coerced is not None and math.copysign(1.0, coerced) == 1.0
    # Bool, non-finite, wrong-type and overflow values are rejected.
    for bad in (True, np.True_, float("nan"), float("inf"), "1", 10**400):
        assert _as_nonneg(bad) is None
        assert _as_pos(bad) is None
    assert _as_pos(0.0) is None
    assert _as_pos(2) == 2.0
    with pytest.raises(ProvenanceRetentionError):
        _pos(-0.0, "x")
    with pytest.raises(ProvenanceRetentionError):
        _nonneg(float("nan"), "x")


def _reseal(ledger: CohortRetentionLedgerV1) -> CohortRetentionLedgerV1:
    """Re-seal a forged ledger with the module's own canonical digest.

    Mirrors the module's canonical payload: every digest-covered field, with
    the seal itself and any underscore-prefixed construction evidence dropped,
    so a resealed forgery is digest-valid and can only be refused on semantics.
    """
    payload = {k: v for k, v in asdict(ledger).items() if not k.startswith("_")}
    payload.pop("ledger_sha256", None)
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return replace(
        ledger, ledger_sha256=hashlib.sha256(raw.encode("utf-8")).hexdigest()
    )


def test_tv32_resealed_status_flip_with_retained_numbers_is_refused() -> None:
    """The sealed outcome must keep the reproduction-input operand (audit 2944).

    ``verify_ledger_digest`` re-derives the status from the sealed payload, so a
    re-sealed per-swing flip that keeps ``recorded_fd_mm``/``regenerated_fd_mm``
    untouched cannot pass the tamper-evident gate in either direction.
    """
    legit = _eval(_cohort())
    assert verify_ledger_digest(legit) is True

    o = next(x for x in legit.outcomes if x.swing_id == "canonical_driver")
    assert o.abs_fd_delta_mm is not None and o.abs_fd_delta_mm <= REPRO_TOL_CEILING_MM
    # reproduced -> not_reproduced, numbers retained.
    down = replace(
        o,
        reproduction_status="not_reproduced",
        recoverability="unrecoverable",
        owner_refit_decision="pending_owner_ruling",
    )
    forged = _reseal(
        replace(
            legit,
            outcomes=tuple(
                down if x.swing_id == o.swing_id else x for x in legit.outcomes
            ),
            reproduced_count=2,
            unrecoverable_count=2,
            owner_closure_gated=True,
        )
    )
    assert verify_ledger_digest(forged) is False

    # not_reproduced -> reproduced, numbers retained on the missing-input swing.
    hip = next(
        x for x in legit.outcomes if x.swing_id == "mujoco_hip_zero_twist_driver"
    )
    assert hip.regenerated_fd_mm is None
    up = replace(
        hip,
        regenerated_fd_mm=hip.recorded_fd_mm,
        abs_fd_delta_mm=0.0,
        abs_fd_delta_m=0.0,
        reproduction_status="reproduced",
        recoverability="recoverable",
        owner_refit_decision="not_required",
    )
    mirror = _reseal(
        replace(
            legit,
            outcomes=(up, *legit.outcomes[1:]),
            reproduced_count=4,
            unrecoverable_count=0,
            owner_closure_gated=False,
        )
    )
    assert verify_ledger_digest(mirror) is False

    # The sealed operand itself is derivation input, not a free label.
    assert o.brick_inputs_present is True
    assert hip.brick_inputs_present is False


@pytest.mark.parametrize("bad", [1, 0, "True", np.bool_(True), None])
def test_tv33_outcome_rejects_non_bool_brick_inputs_present(bad: object) -> None:
    o = next(x for x in _eval(_cohort()).outcomes if x.swing_id == "canonical_driver")
    with pytest.raises(ProvenanceRetentionError):
        replace(o, brick_inputs_present=cast(Any, bad))


def test_tv34_resealed_brick_and_status_flip_with_retained_numbers_is_refused() -> None:
    """Flipping the sealed brick operand too must not launder a status flip.

    A swing whose Brick run inputs are absent cannot carry a regenerated
    measurement in this record, so a re-sealed outcome that retains
    ``regenerated_fd_mm``/deltas while claiming ``brick_inputs_present=False``
    and ``not_reproduced`` is internally inconsistent and must not verify.
    The evaluation path must refuse the same combination.
    """
    legit = _eval(_cohort())
    o = next(x for x in legit.outcomes if x.swing_id == "canonical_driver")
    down = replace(
        o,
        brick_inputs_present=False,
        reproduction_status="not_reproduced",
        recoverability="unrecoverable",
        owner_refit_decision="pending_owner_ruling",
    )
    forged = _reseal(
        replace(
            legit,
            outcomes=tuple(
                down if x.swing_id == o.swing_id else x for x in legit.outcomes
            ),
            reproduced_count=2,
            unrecoverable_count=2,
            owner_closure_gated=True,
        )
    )
    assert verify_ledger_digest(forged) is False

    g = "brick_run_inputs_deleted_prior_to_datastore_ingest"
    entry = _e(
        "canonical_driver", 82.0, 82.06, False, "not_reproduced", "unrecoverable", g
    )
    with pytest.raises(ProvenanceRetentionError, match="regenerated without"):
        _eval(
            tuple(entry if x.swing_id == "canonical_driver" else x for x in _cohort())
        )


_REPO_ROOT = Path(__file__).resolve().parents[3]


def test_tv35_hand_built_self_consistent_ledger_cannot_be_sealed() -> None:
    """F1: the seal proves integrity, not provenance; fabrication is refused.

    ``frozen=True`` stops attribute assignment, not construction, so a caller
    could otherwise build a ``CohortRetentionLedgerV1`` with attacker-chosen
    fields and compute a canonical digest over it. Only the evaluation path
    may seal a ledger; a bypass of ``__init__``/``__post_init__`` must not
    verify either.
    """
    from src.shared.python.motion_matching.provenance_retention_record import (
        _canon_sha,
    )

    legit = _eval(_cohort())
    assert verify_ledger_digest(legit) is True

    drake = next(x for x in legit.outcomes if x.swing_id == "drake_own_fit_driver")
    invented = replace(
        drake,
        regenerated_fd_mm=86.35,
        abs_fd_delta_mm=0.05,
        abs_fd_delta_m=0.05 * 1e-3,
    )
    outcomes = tuple(
        invented if x.swing_id == drake.swing_id else x for x in legit.outcomes
    )
    payload: dict[str, object] = {
        "schema_version": "swing-provenance-retention-ledger/3",
        "commit_sha": "ceffab6c07",
        "repro_tol_mm": 0.1,
        "repro_tol_m": 1.0e-4,
        "outcomes": [asdict(o) for o in outcomes],
        "reproduced_count": 3,
        "unrecoverable_count": 1,
        "owner_closure_gated": True,
        "evaluated_at_utc": "2026-12-17T05:00:00Z",
    }
    digest = _canon_sha(payload)
    assert digest != legit.ledger_sha256

    # Self-consistent numbers and a canonical digest are not enough to build a
    # ledger: the constructor refuses anything the evaluation path did not seal.
    with pytest.raises(
        ProvenanceRetentionError, match="evaluate_2026_10_11_cohort_record"
    ):
        CohortRetentionLedgerV1(
            "swing-provenance-retention-ledger/3",
            "ceffab6c07",
            0.1,
            1.0e-4,
            outcomes,
            3,
            1,
            True,
            "2026-12-17T05:00:00Z",
            digest,
        )

    # The remaining route is bypassing __init__/__post_init__ entirely.
    forged = object.__new__(CohortRetentionLedgerV1)
    for name, value in payload.items():
        object.__setattr__(forged, name, value)
    object.__setattr__(forged, "outcomes", outcomes)
    object.__setattr__(forged, "ledger_sha256", digest)
    with pytest.raises(ProvenanceRetentionError):
        verify_ledger_digest(forged)


def _nested(depth: int) -> dict[str, object]:
    node: object = 0.0
    for _ in range(depth):
        node = [node]
    return {"deep": node}


def test_tv36_payload_nesting_depth_cap_raises_contract_error() -> None:
    """F2: a depth-1000 payload hits the depth cap, not the recursion limit."""
    from src.shared.python.motion_matching.provenance_retention_record import (
        _canon_sha,
    )

    with pytest.raises(ProvenanceRetentionError, match="depth"):
        _canon_sha(_nested(1000))

    ledger = _eval(_cohort())
    with pytest.raises(ProvenanceRetentionError):
        verify_ledger_digest(replace(ledger, outcomes=cast(Any, (_nested(1000),))))


def test_tv37_cyclic_payload_raised_by_normalize_is_a_contract_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F2: a cycle must surface as ProvenanceRetentionError from ``_normalize``.

    Without the depth cap a cyclic payload recurses inside ``_normalize`` and
    raises ``RecursionError``; the canonicaliser must convert that too, not
    only the one ``asdict`` raises for ``verify_ledger_digest``.
    """
    from src.shared.python.motion_matching import provenance_retention_record as m

    circ: dict[str, object] = {}
    circ["self"] = circ
    with pytest.raises(ProvenanceRetentionError):
        m._canon_sha(circ)

    # Raise the cap out of the way so the RecursionError path is the one taken.
    monkeypatch.setattr(m, "_MAX_NORMALIZE_DEPTH", 10**6)
    with pytest.raises(ProvenanceRetentionError):
        m._canon_sha(circ)


def test_tv38_tolerance_ceiling_holds_under_python_optimize() -> None:
    """F3: the 0.1 mm ceiling is structural, so ``python -O`` must keep it."""
    script = textwrap.dedent(
        """
        from src.shared.python.motion_matching.provenance_retention_record import (
            SwingRegenerationEntryV1,
            ToleranceWideningError,
            evaluate_2026_10_11_cohort_record,
        )

        swings = (
            ("mujoco_hip_zero_twist_driver", 73.6),
            ("canonical_driver", 82.0),
            ("hip_zero_twist_7iron", 82.8),
            ("drake_own_fit_driver", 86.4),
        )
        entries = tuple(
            SwingRegenerationEntryV1(
                sid,
                "ceffab6c07",
                base,
                base,
                True,
                "reproduced",
                "recoverable",
                None,
                f"provenance/2026-10-11/{sid}.json",
                "a" * 64,
            )
            for sid, base in swings
        )
        try:
            evaluate_2026_10_11_cohort_record(
                entries,
                evaluated_at_utc="2026-12-17T05:00:00Z",
                repro_tol_mm=0.2,
                provenance_validator=lambda _p, _d: True,
            )
        except ToleranceWideningError:
            print("refused")
        """
    )
    result = subprocess.run(
        [sys.executable, "-O", "-c", script],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.stdout.strip().endswith("refused"), result.stderr[-2000:]


def test_tv39_verify_refuses_ledger_stripped_of_seal_authority() -> None:
    """Pin ``verify_ledger_digest``'s seal precondition independently of tv35.

    tv35's ``object.__new__`` case leaves the authority slot unset, so
    ``asdict`` raises ``AttributeError`` there and the call is refused even if
    verify's own seal precondition is deleted. This ledger is complete and
    digest-valid, so only that precondition can refuse it.
    """
    legit = _eval(_cohort())
    assert verify_ledger_digest(legit) is True

    hollow = object.__new__(CohortRetentionLedgerV1)
    for name in CohortRetentionLedgerV1.__dataclass_fields__:
        object.__setattr__(hollow, name, getattr(legit, name))
    object.__setattr__(hollow, "_seal_authority", None)

    with pytest.raises(
        ProvenanceRetentionError, match="evaluate_2026_10_11_cohort_record"
    ):
        verify_ledger_digest(hollow)


# Each entry breaks exactly one sealed invariant of the ledger, leaving every
# other digest-covered field consistent, so it can only be refused by that
# clause of ``_ledger_semantics_ok``.
_SINGLE_INVARIANT_FORGERIES: dict[
    str, Callable[[CohortRetentionLedgerV1], CohortRetentionLedgerV1]
] = {
    "duplicated_swing_row": lambda led: replace(
        led,
        outcomes=(*led.outcomes, led.outcomes[1]),
        reproduced_count=4,
        unrecoverable_count=1,
    ),
    "non_utc_timestamp": lambda led: replace(
        led, evaluated_at_utc="2026-12-17T07:00:00+02:00"
    ),
    "owner_gate_cleared": lambda led: replace(led, owner_closure_gated=False),
    "reproduced_count": lambda led: replace(led, reproduced_count=2),
    "tol_si_mismatch": lambda led: replace(led, repro_tol_m=2.5e-4),
    "underclaimed_delta": lambda led: replace(
        led,
        outcomes=tuple(
            replace(o, abs_fd_delta_mm=0.05, abs_fd_delta_m=5.0e-5)
            if o.swing_id == "canonical_driver"
            else o
            for o in led.outcomes
        ),
    ),
    "unrecoverable_count": lambda led: replace(led, unrecoverable_count=2),
    "widened_tolerance": lambda led: replace(
        led, repro_tol_mm=0.25, repro_tol_m=2.5e-4
    ),
}


@pytest.mark.parametrize("case", sorted(_SINGLE_INVARIANT_FORGERIES))
def test_tv40_resealed_single_invariant_forgery_is_refused(case: str) -> None:
    """Every clause of the semantic re-derivation is individually load-bearing.

    The re-seal vectors pinned so far (tv32/tv34/tv35) exercise only the
    schema, canonical-commit and brick-operand clauses: deleting any other
    clause of ``_ledger_semantics_ok`` left the whole suite green, while each
    ledger below is a digest-valid re-seal that widens the recorded acceptance
    criterion, launders the owner-closure gate or breaks count conservation.
    Refusal must therefore come from semantics, not the hash -- the positive
    control re-seals an untouched ledger and still verifies.
    """
    legit = _eval(_cohort())
    assert verify_ledger_digest(_reseal(legit)) is True

    forged = _reseal(_SINGLE_INVARIANT_FORGERIES[case](legit))
    assert verify_ledger_digest(forged) is False


def _published_cohort() -> tuple[SwingRegenerationEntryV1, ...]:
    """The #12642 re-fit table: 82.0 / 82.8 / 86.3 reproduced, hip 62.9 not."""
    g = "brick_run_inputs_deleted_prior_to_datastore_ingest"
    return (
        _e(
            "mujoco_hip_zero_twist_driver",
            73.6,
            62.9,
            True,
            "not_reproduced",
            "unrecoverable",
            g,
        ),
        _e("canonical_driver", 82.0, 82.0),
        _e("hip_zero_twist_7iron", 82.8, 82.8),
        _e("drake_own_fit_driver", 86.4, 86.3),
    )


def test_tv41_published_cohort_seals_3_reproduced_1_unrecoverable() -> None:
    """86.3 vs 86.4 is 0.10000000000000853 in binary float but within 0.1 mm.

    The delegated ``classify_regeneration`` allows 1e-9 for exactly this
    representation artefact; the retention rule must share that one rule
    without widening the 0.1 mm criterion.
    """
    ledger = _eval(_published_cohort())
    assert ledger.reproduced_count == 3 and ledger.unrecoverable_count == 1
    assert verify_ledger_digest(ledger) is True


def test_tv42_missing_gap_reason_on_unrecoverable_is_refused() -> None:
    hip, *rest = _cohort()
    with pytest.raises(ProvenanceRetentionError, match="gap_reason"):
        _eval((replace(hip, gap_reason=None), *rest))


def test_tv43_four_swing_roster_guard_is_load_bearing() -> None:
    entries = _cohort()
    with pytest.raises(ProvenanceRetentionError, match="bad IDs"):
        _eval(())


def test_tv44_commit_and_baseline_guards_are_load_bearing() -> None:
    entries = _cohort()
    with pytest.raises(ProvenanceRetentionError, match="commit_sha"):
        _eval((replace(entries[1], commit_sha="deadbeef00"), *entries[2:], entries[0]))
    with pytest.raises(ProvenanceRetentionError, match="baseline"):
        _eval((entries[0], replace(entries[1], recorded_fd_mm=1.0), *entries[2:]))


def test_tv45_verify_refuses_tampered_digest() -> None:
    ledger = _eval(_cohort())
    tampered = replace(ledger, ledger_sha256=_sha("tampered"))
    assert verify_ledger_digest(tampered) is False


def _receipt_record(
    swing_id: str = "canonical_driver",
    *,
    commit: str = "ceffab6c07",
    recorded_fd: float = 82.0,
    regenerated_fd: float | None = 82.0,
) -> dict[str, object]:
    regen: dict[str, object] = {"recorded_metrics_mm": {"fd": recorded_fd}}
    if regenerated_fd is not None:
        regen["regenerated_metrics_mm"] = {"fd": regenerated_fd}
    return {
        "swing_id": swing_id,
        "commit": commit,
        "command": "python3 -m motion_matching.fit x",
        "inputs_sha256": _sha("inputs"),
        "artifacts": [{"sha256": _sha("artifact")}],
        "regeneration_check": regen,
    }


def _write_receipt(
    root: Path, swing_id: str, record: dict[str, object]
) -> tuple[str, str]:
    rel = f"provenance/2026-10-11/{swing_id}.json"
    raw = json.dumps(record).encode("utf-8")
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_bytes(raw)
    return rel, hashlib.sha256(raw).hexdigest()


def _delete_request(
    swing_id: str, rel: str, rcpt: str
) -> DeletionAuthorizationRequestV1:
    return DeletionAuthorizationRequestV1(
        swing_id,
        rel,
        True,
        True,
        _sha("ds"),
        rcpt,
        "2026-12-17T05:00:00Z",
    )


@pytest.mark.parametrize(
    "swing_id,record",
    [
        (
            "mujoco_hip_zero_twist_driver",
            _receipt_record(
                "mujoco_hip_zero_twist_driver", recorded_fd=73.6, regenerated_fd=62.9
            ),
        ),
        (
            "canonical_driver",
            _receipt_record("canonical_driver", regenerated_fd=None),
        ),
        ("canonical_driver", _receipt_record("hip_zero_twist_7iron", recorded_fd=82.8)),
        ("no_such_swing", _receipt_record("hip_zero_twist_7iron", recorded_fd=82.8)),
    ],
    ids=["not_reproduced", "inputs_lost", "unrelated_swing", "unknown_swing"],
)
def test_tv46_default_validator_deletion_gate_refuses_unfit_receipts(
    swing_id: str,
    record: dict[str, object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default validator must not grant deletion on a lost/unrelated receipt."""
    monkeypatch.chdir(tmp_path)
    rel, digest = _write_receipt(tmp_path, "canonical_driver", record)
    with pytest.raises(DeletionBlockedError):
        authorize_run_input_deletion(_delete_request(swing_id, rel, digest))


def test_tv46b_default_validator_deletion_gate_permits_reproduced_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    rel, digest = _write_receipt(tmp_path, "canonical_driver", _receipt_record())
    permit = authorize_run_input_deletion(
        _delete_request("canonical_driver", rel, digest)
    )
    assert permit.deletion_permitted is True


def test_tv47_default_validator_binds_evaluator_to_receipt_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wrong-swing, wrong-commit, and restated-regenerated receipts are refused."""
    monkeypatch.chdir(tmp_path)
    hip_rel, hip_digest = _write_receipt(
        tmp_path,
        "mujoco_hip_zero_twist_driver",
        _receipt_record(
            "mujoco_hip_zero_twist_driver", recorded_fd=73.6, regenerated_fd=62.9
        ),
    )
    assert hip_rel.endswith("mujoco_hip_zero_twist_driver.json")
    entries: dict[str, SwingRegenerationEntryV1] = {
        e.swing_id: e for e in _published_cohort()
    }
    # All four entries cite the hip driver's NOT_REPRODUCED receipt.
    spoofed = tuple(
        replace(e, artifact_relpath=hip_rel, provenance_sha256=hip_digest)
        for e in entries.values()
    )
    with pytest.raises(ProvenanceRetentionError):
        evaluate_2026_10_11_cohort_record(
            spoofed, evaluated_at_utc="2026-12-17T05:00:00Z"
        )

    # Regenerated value restated by the caller (82.0) vs artifact (999.0).
    bad_rel, bad_digest = _write_receipt(
        tmp_path,
        "canonical_driver",
        _receipt_record("canonical_driver", regenerated_fd=999.0),
    )
    restated = replace(
        entries["canonical_driver"],
        artifact_relpath=bad_rel,
        provenance_sha256=bad_digest,
    )
    bound: list[SwingRegenerationEntryV1] = []
    for sid, entry in entries.items():
        if sid == "canonical_driver":
            bound.append(restated)
            continue
        rel_s, digest_s = _write_receipt(
            tmp_path,
            sid,
            _receipt_record(
                sid,
                recorded_fd=entry.recorded_fd_mm,
                regenerated_fd=entry.regenerated_fd_mm,
            ),
        )
        bound.append(replace(entry, artifact_relpath=rel_s, provenance_sha256=digest_s))
    with pytest.raises(ProvenanceRetentionError):
        evaluate_2026_10_11_cohort_record(
            tuple(bound), evaluated_at_utc="2026-12-17T05:00:00Z"
        )


def test_tv48_outcome_seals_receipt_provenance_and_gap_reason() -> None:
    """Different artifacts/gap reasons must produce different sealed ledgers."""
    base = _eval(_cohort())
    hip = base.outcomes[0]
    assert hip.artifact_relpath.endswith("mujoco_hip_zero_twist_driver.json")
    assert hip.commit_sha == "ceffab6c07"
    assert hip.gap_reason is not None and "deleted" in hip.gap_reason
    assert hip.claimed_status == "not_reproduced"
    alt_entries = tuple(
        replace(
            e,
            artifact_relpath="provenance/alt/mujoco_hip_zero_twist_driver.json",
            provenance_sha256=_sha("alt-hip"),
            gap_reason="alt_gap_reason",
        )
        if e.swing_id == "mujoco_hip_zero_twist_driver"
        else e
        for e in _cohort()
    )
    # The alt artifact path must still name the swing file; resealing the
    # alt cohort above keeps that suffix, so digests differ by content.
    alt = _eval(alt_entries)
    assert alt.ledger_sha256 != base.ledger_sha256
    assert verify_ledger_digest(alt) is True

    stripped = _reseal(
        replace(
            base,
            outcomes=tuple(
                replace(o, gap_reason=None) if o.swing_id == hip.swing_id else o
                for o in base.outcomes
            ),
        )
    )
    assert verify_ledger_digest(stripped) is False
