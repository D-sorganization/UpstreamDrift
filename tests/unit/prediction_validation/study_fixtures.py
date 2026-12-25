"""Builders for paired-study plans in tests. Nothing here is a measurement."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

from src.shared.python.prediction_validation.study_design import (
    PairedStudyDesign,
    block_order,
    block_order_digest,
)
from src.shared.python.prediction_validation.study_plan import signed_study_plan

SEED = 17187


def placeholder_digest(name: str) -> str:
    """Return a digest that belongs to no real record."""
    return hashlib.sha256(name.encode()).hexdigest()


def repeat_sequence(fitted: Sequence[str], index: int) -> list[str]:
    """Return R-R-C, C-R-R or R-C-R in turn, with ``fitted[0]`` as R."""
    reference, *others = fitted
    return [
        [reference, reference, *others],
        [*others, reference, reference],
        [reference, *others, reference],
    ][index % 3]


def plan_document(
    preregistration_digest: str,
    quantities: Sequence[str],
    *,
    shafts: Mapping[str, str],
    scored_blocks: Sequence[tuple[str, str]],
    calibration_blocks: Sequence[tuple[str, str]],
    shots: int,
    warm_up: int,
    protocol_id: str,
    bench_digests: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return an unsigned plan with one epoch.

    Args:
        preregistration_digest: Body digest of the cited document.
        quantities: Quantities the one instrument observes directly.
        shafts: Role by shaft id; the reference shaft first.
        scored_blocks: ``(golfer, block id)`` of each block on held-out shafts.
        calibration_blocks: The same for blocks on every other shaft. Each visits
            the reference shaft twice, first, last or around the other shafts.
        shots: Scored shots per visit.
        warm_up: Dropped shots per visit.
        protocol_id: Protocol of the cited document.
        bench_digests: Digest by shaft id; a placeholder where absent.
    """
    fitted = [shaft for shaft, role in shafts.items() if role != "held_out"]
    held_out = [shaft for shaft, role in shafts.items() if role == "held_out"]
    design = PairedStudyDesign(
        shaft_ids=(fitted[0], *held_out),
        blocks=len(scored_blocks),
        shots_per_shaft_per_block=shots + warm_up,
        seed=SEED,
        calibration_shaft=fitted[0],
    )
    sequences = [
        *(
            (*block, repeat_sequence(fitted, index))
            for index, block in enumerate(calibration_blocks)
        ),
        *(
            (*block, list(order))
            for block, order in zip(scored_blocks, block_order(design), strict=True)
        ),
    ]
    digests = bench_digests or {}
    return {
        "schema": "ud-prediction-study-plan/v1",
        "study_id": "fixture-study",
        "protocol_id": protocol_id,
        "preregistration_digest": preregistration_digest,
        "golfers": list(dict.fromkeys(golfer for golfer, _ in scored_blocks)),
        "head_id": "head-1",
        "shafts": [
            {
                "shaft_id": shaft,
                "role": role,
                "bench_record_digest": digests.get(shaft, placeholder_digest(shaft)),
            }
            for shaft, role in shafts.items()
        ],
        "instruments": [
            {
                "instrument_id": "monitor",
                "channels": {
                    name: {
                        "observation": "direct",
                        "shot_sd": None,
                        "shot_sd_source": None,
                    }
                    for name in quantities
                },
            }
        ],
        "epochs": [{"epoch_id": "epoch-1", "instrument_id": "monitor"}],
        "blocks": [
            {
                "block_id": block,
                "epoch_id": "epoch-1",
                "golfer_id": golfer,
                "shaft_sequence": sequence,
                "shots_per_shaft": shots + warm_up,
                "warm_up_shots": warm_up,
            }
            for golfer, block, sequence in sequences
        ],
        "scored_shots_per_shaft": shots,
        "randomisation_seed": SEED,
        "block_order_digest": block_order_digest(design),
        "sign_off": {
            "status": "draft",
            "signed_by": None,
            "signed_on": None,
            "pinned_digest": None,
        },
    }


def sign_plan(document: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy signed by a fictitious person, for this test process only."""
    return signed_study_plan(
        document, signed_by="Rowan Achterberg", signed_on="2026-12-24"
    )


def pilot_edit(draft: dict[str, Any]) -> None:
    """Make a plan document that of a pilot: another study and other blocks."""
    draft["study_id"] = f"{draft['study_id']}-pilot"
    for block in draft["blocks"]:
        block["block_id"] = f"pilot-{block['block_id']}"
