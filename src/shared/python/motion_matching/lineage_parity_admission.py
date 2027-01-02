"""Fail-closed admission API for cross-engine fit submissions (#18554).

API only, with no production caller: no engine pipeline step calls
:func:`admit_engine_fit_submission` yet, and ``git grep`` finds no
``src/`` or ``scripts/`` builder of ``EngineFitSubmissionV1`` or consumer
of its receipt outside this module and the gate. Callers who choose to
use this API admit a candidate through ``admit_engine_fit_submission``,
which runs the lineage-bound parity gate in
``lineage_parity_admission_gate`` and raises
``LineageAdmissionContractError`` unless the sealed receipt is admitted.
Wiring this API into a real fit-acceptance step remains #18554's open
acceptance item; this PR does not wire it into any production path.
"""

from __future__ import annotations

from src.shared.python.motion_matching.lineage_parity_admission_gate import (
    AdmissionPolicyV1,
    BoundedTorqueSummaryV1,
    EngineFitSubmissionV1,
    LineageAdmissionContractError,
    LineageParityAdmissionReceiptV1,
    evaluate_lineage_parity_admission,
    verify_admission_receipt_sha256,
)

__all__ = ["admit_engine_fit_submission"]


def admit_engine_fit_submission(
    reference: EngineFitSubmissionV1,
    candidate: EngineFitSubmissionV1,
    torque_summary: BoundedTorqueSummaryV1,
    expected_chain_tip_sha256: str,
    expected_chain_index: int,
    policy: AdmissionPolicyV1 | None = None,
    quat_wxyz_slices: tuple[tuple[int, int], ...] = (),
) -> LineageParityAdmissionReceiptV1:
    """Run the parity gate and fail closed unless it admits the candidate.

    Raises ``LineageAdmissionContractError`` carrying the gate's reason
    codes when the receipt is not admitted or its seal does not verify.
    """
    receipt = evaluate_lineage_parity_admission(
        reference,
        candidate,
        torque_summary,
        expected_chain_tip_sha256,
        expected_chain_index,
        policy,
        quat_wxyz_slices,
    )
    if not receipt.admitted or not verify_admission_receipt_sha256(receipt):
        raise LineageAdmissionContractError(
            "lineage parity admission rejected: " + ",".join(receipt.reason_codes),
            receipt.reason_codes,
        )
    return receipt
