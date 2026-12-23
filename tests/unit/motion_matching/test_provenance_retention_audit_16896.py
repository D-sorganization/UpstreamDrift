"""Audit regression suite for UpstreamDrift#16896 (band2 audit 2944)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_matching.provenance_retention_record import (
    EMPTY_SHA256,
    CohortRetentionLedgerV1,
    DeletionAuthorizationRequestV1,
    DeletionPermitV1,
    ProvenanceDelegationError,
    ProvenanceRetentionError,
    SwingCohortOutcomeV1,
    SwingRegenerationEntryV1,
    default_script_provenance_validator,
    evaluate_2026_10_11_cohort_record,
    verify_ledger_digest,
)

pytestmark = pytest.mark.unit


def _sha(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _seal(ledger: CohortRetentionLedgerV1) -> CohortRetentionLedgerV1:
    """Reseal with the module's canonical payload (construction evidence dropped)."""
    payload = {k: v for k, v in asdict(ledger).items() if not k.startswith("_")}
    payload.pop("ledger_sha256")
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return replace(ledger, ledger_sha256=digest)


def _legit() -> CohortRetentionLedgerV1:
    """A ledger sealed by the evaluation path, the only construction authority."""
    swings = (
        ("mujoco_hip_zero_twist_driver", 73.6, None, False),
        ("canonical_driver", 82.0, 82.06, True),
        ("hip_zero_twist_7iron", 82.8, 82.8, True),
        ("drake_own_fit_driver", 86.4, 86.4, True),
    )
    entries = tuple(
        SwingRegenerationEntryV1(
            sid,
            "ceffab6c07",
            base,
            reg,
            brick,
            "reproduced" if brick else "not_reproduced",
            "recoverable" if brick else "unrecoverable",
            None if brick else "brick_run_inputs_deleted_prior_to_datastore_ingest",
            f"provenance/2026-10-11/{sid}.json",
            _sha(sid),
        )
        for sid, base, reg, brick in swings
    )
    return evaluate_2026_10_11_cohort_record(
        entries,
        evaluated_at_utc="2026-12-19T00:00:00Z",
        provenance_validator=lambda _p, _d: True,
    )


def test_p0_1_verify_ledger_digest_rejects_semantically_forged_ledger() -> None:
    forged = _seal(
        replace(
            _legit(),
            schema_version="forged/9",  # type: ignore[arg-type]
            commit_sha="0000000000",
            repro_tol_mm=100.0,
            repro_tol_m=1.0e-4,
            outcomes=(),
            reproduced_count=4,
            unrecoverable_count=4,
            owner_closure_gated=False,
            evaluated_at_utc="1970-01-01T00:00:00Z",
        )
    )
    assert verify_ledger_digest(forged) is False


@pytest.mark.parametrize("bad_rel", ["./payload.json", "a/./b.json", ".json"])
def test_p0_2_rejects_dot_segments_and_nan_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_rel: str
) -> None:
    monkeypatch.chdir(tmp_path)
    p = tmp_path / "payload.json"
    raw = b'{"fd_mm": NaN, "inf_val": Infinity}'
    p.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    with pytest.raises(
        (ProvenanceRetentionError, ProvenanceDelegationError, ValueError)
    ):
        default_script_provenance_validator(bad_rel, digest)


def test_p0_2_rejects_nonstandard_json_constants_on_valid_relpath(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    raw = b'{"fd_mm": NaN, "inf_val": Infinity}'
    (tmp_path / "payload.json").write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    with pytest.raises(ProvenanceDelegationError):
        default_script_provenance_validator("payload.json", digest)


@pytest.mark.parametrize(
    "bad_num",
    [
        True,
        False,
        np.bool_(True),
        float("nan"),
        float("inf"),
        float("-inf"),
        -1.0,
        0.0,
        "82.0",
    ],
)
def test_p1_1_outcome_and_permit_dtos_fail_closed_in_post_init(bad_num: object) -> None:
    with pytest.raises((ProvenanceRetentionError, TypeError, ValueError)):
        SwingCohortOutcomeV1(
            swing_id="canonical_driver",
            recorded_fd_mm=bad_num,  # type: ignore[arg-type]
            regenerated_fd_mm=82.0,
            abs_fd_delta_mm=0.0,
            abs_fd_delta_m=0.0,
            brick_inputs_present=True,
            reproduction_status="reproduced",
            recoverability="recoverable",
            owner_refit_decision="not_required",
            commit_sha="ceffab6c07",
            artifact_relpath="provenance/2026-10-11/canonical_driver.json",
            provenance_sha256=_sha("canonical"),
            claimed_status="reproduced",
            gap_reason=None,
        )
    with pytest.raises((ProvenanceRetentionError, ValueError)):
        DeletionPermitV1(
            swing_id="",
            deletion_permitted=False,  # type: ignore[arg-type]
            permit_sha256=EMPTY_SHA256,
        )
    with pytest.raises((ProvenanceRetentionError, ValueError)):
        DeletionAuthorizationRequestV1(
            swing_id="",
            run_input_relpath="/Users/leak/x.mp4",
            datastore_ingested=1,  # type: ignore[arg-type]
            provenance_complete_verified=True,
            datastore_record_sha256=EMPTY_SHA256,
            provenance_receipt_sha256=EMPTY_SHA256,
            verified_at_utc="1970-01-01T00:00:00Z",
        )


def _request(**overrides: object) -> DeletionAuthorizationRequestV1:
    fields: dict[str, object] = {
        "swing_id": "canonical_driver",
        "run_input_relpath": "runs/2026-10-11/canonical_driver/manifest.json",
        "datastore_ingested": True,
        "provenance_complete_verified": True,
        "datastore_record_sha256": _sha("ds"),
        "provenance_receipt_sha256": _sha("rcpt"),
        "verified_at_utc": "2026-12-17T05:00:00Z",
    }
    fields.update(overrides)
    return DeletionAuthorizationRequestV1(**fields)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "override",
    [
        {"swing_id": ""},
        {"run_input_relpath": "/Users/leak/x.mp4"},
        {"run_input_relpath": "runs/../escape.json"},
        {"datastore_record_sha256": EMPTY_SHA256},
        {"provenance_receipt_sha256": EMPTY_SHA256},
        {"verified_at_utc": "not-a-timestamp"},
    ],
    ids=[
        "empty_swing",
        "leak_path",
        "dotdot_path",
        "empty_ds_sha",
        "empty_rcpt_sha",
        "bad_ts",
    ],
)
def test_p1_1_request_dto_rejects_each_bad_field_in_post_init(
    override: dict[str, object],
) -> None:
    with pytest.raises((ProvenanceRetentionError, ValueError)):
        _request(**override)


def test_p0_2_explicit_repo_root_ignores_cwd_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd_dir = tmp_path / "cwd"
    root_dir = tmp_path / "root"
    rel = "provenance/2026-10-11/rec.json"
    raw = json.dumps(
        {
            "swing_id": "canonical_driver",
            "commit": "ceffab6c07",
            "command": "python3 -m motion_matching.fit canonical_driver",
            "inputs_sha256": _sha("inputs"),
            "artifacts": [{"sha256": _sha("artifact")}],
        }
    ).encode("utf-8")
    (cwd_dir / rel).parent.mkdir(parents=True)
    (cwd_dir / rel).write_bytes(raw)
    root_dir.mkdir()
    monkeypatch.chdir(cwd_dir)
    with pytest.raises(ProvenanceDelegationError):
        default_script_provenance_validator(
            rel, hashlib.sha256(raw).hexdigest(), repo_root=root_dir
        )


def test_relative_si_parity_scales_with_delta_magnitude() -> None:
    # 5e-15 m exceeds a bare 1e-15 m absolute bound, but is only ~6e-14
    # relative to the 0.0864 m delta, so a relative check must accept it.
    outcome = SwingCohortOutcomeV1(
        swing_id="canonical_driver",
        recorded_fd_mm=82.0,
        regenerated_fd_mm=168.4,
        abs_fd_delta_mm=86.4,
        abs_fd_delta_m=0.0864 + 5e-15,
        brick_inputs_present=True,
        reproduction_status="not_reproduced",
        recoverability="unrecoverable",
        owner_refit_decision="pending_owner_ruling",
        commit_sha="ceffab6c07",
        artifact_relpath="provenance/2026-10-11/canonical_driver.json",
        provenance_sha256=_sha("canonical"),
        claimed_status="not_reproduced",
        gap_reason="gap",
    )
    assert outcome.abs_fd_delta_m == 0.0864 + 5e-15


def test_relative_delta_recompute_scales_with_operand_norm() -> None:
    # Delta differs from |82.06 - 82.0| by 5e-12 mm (> a bare 1e-12 mm
    # bound) but is ~6e-14 relative to the ~82 mm operands involved.
    forged_delta = 0.06 + 5e-12
    legit = _legit()
    ledger = _seal(
        replace(
            legit,
            outcomes=(
                legit.outcomes[0],
                replace(
                    legit.outcomes[1],
                    abs_fd_delta_mm=forged_delta,
                    abs_fd_delta_m=forged_delta * 1e-3,
                ),
                *legit.outcomes[2:],
            ),
        )
    )
    assert verify_ledger_digest(ledger) is True


def test_p2_1_baseline_tol_cannot_widen_canonical_0p1mm_ceiling() -> None:
    entries = (
        SwingRegenerationEntryV1(
            "mujoco_hip_zero_twist_driver",
            "ceffab6c07",
            73.6,
            None,
            False,
            "not_reproduced",
            "unrecoverable",
            "deleted_brick_inputs",
            "provenance/2026-10-11/s1.json",
            _sha("s1"),
        ),
        SwingRegenerationEntryV1(
            "canonical_driver",
            "ceffab6c07",
            82.0 + 9e-10,
            82.1 + 8e-10,
            True,
            "reproduced",
            "recoverable",
            None,
            "provenance/2026-10-11/s2.json",
            _sha("s2"),
        ),
        SwingRegenerationEntryV1(
            "hip_zero_twist_7iron",
            "ceffab6c07",
            82.8,
            82.8,
            True,
            "reproduced",
            "recoverable",
            None,
            "provenance/2026-10-11/s3.json",
            _sha("s3"),
        ),
        SwingRegenerationEntryV1(
            "drake_own_fit_driver",
            "ceffab6c07",
            86.4,
            86.4,
            True,
            "reproduced",
            "recoverable",
            None,
            "provenance/2026-10-11/s4.json",
            _sha("s4"),
        ),
    )
    with pytest.raises(ProvenanceRetentionError):
        evaluate_2026_10_11_cohort_record(
            entries,
            evaluated_at_utc="2026-12-19T00:00:00Z",
            repro_tol_mm=0.1,
            provenance_validator=lambda _p, _d: True,
        )


def test_p3_resealed_unhashable_swing_id_returns_false_not_raw_typeerror() -> None:
    import copy

    legit = _legit()
    bad = copy.copy(legit.outcomes[0])
    object.__setattr__(bad, "swing_id", ["x"])
    forged = _seal(replace(legit, outcomes=(bad, *legit.outcomes[1:])))
    assert verify_ledger_digest(forged) is False


def test_p3_bare_ledger_without_fields_raises_contract_error() -> None:
    bare = CohortRetentionLedgerV1.__new__(CohortRetentionLedgerV1)
    object.__setattr__(bare, "ledger_sha256", "a" * 64)
    with pytest.raises(ProvenanceRetentionError):
        verify_ledger_digest(bare)
