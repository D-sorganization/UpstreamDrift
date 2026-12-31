"""R11 (#12691) receipt verifier: verdicts are recomputed, never trusted.

A forged receipt that records small differences (or a claimed pass) while
its raw per-engine values are out of tolerance, negative, non-finite,
boolean, mistyped, or missing a chain engine must not produce a pass.

The #16962 P0 follow-ups additionally pin the receipt's provenance (schema,
frame, units, canonical shaft-spec digest, RFC-8259 seal, window horizon)
and bound the deflection scale to a physical SI envelope.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.motion_matching.club_shaft_chain import (
    CHAIN_ENGINES,
    verify_chain_receipt,
)

#: sha256 of the empty string — a placeholder, never a real seal.
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
RECEIPT = (
    ROOT
    / "docs/development/full_body_models/evidence/flex_shaft/r11/r11_chain_receipt.json"
)


@pytest.fixture(scope="module")
def receipt() -> dict[str, Any]:
    return json.loads(RECEIPT.read_text(encoding="utf-8"))


def _canonical(payload: dict[str, Any]) -> bytes:
    """RFC-8259 canonical bytes, re-derived here as an independent oracle."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _reseal(receipt: dict[str, Any]) -> dict[str, Any]:
    """Seal ``receipt`` with the test-local oracle (never the module's own)."""
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    return {
        **receipt,
        "receipt_sha256": hashlib.sha256(_canonical(body)).hexdigest(),
    }


def _mutated(receipt: dict[str, Any], mutate: Any) -> dict[str, Any]:
    """Deep-copy ``receipt``, apply ``mutate`` and re-seal the result."""
    forged = copy.deepcopy(receipt)
    mutate(forged)
    return _reseal(forged)


def test_committed_receipt_recomputes_to_pass(receipt: dict[str, Any]) -> None:
    verdict = verify_chain_receipt(receipt)
    assert verdict["pass"] is True
    assert set(verdict["engines"]) == set(CHAIN_ENGINES)
    for name, entry in verdict["engines"].items():
        assert entry["within_tolerance"] is True, name
        assert entry["relative_difference"] >= 0.0


def test_forged_small_recorded_difference_does_not_pass(
    receipt: dict[str, Any],
) -> None:
    forged = copy.deepcopy(receipt)
    forged["verdict"] = "pass"
    forged["impact_window"]["engines"]["drake"][
        "max_deflection_difference_vs_mujoco_m"
    ] = 0.5
    forged["impact_window"]["engines"]["drake"]["claimed_pass"] = True
    verdict = verify_chain_receipt(_reseal(forged))
    assert verdict["pass"] is False
    assert verdict["engines"]["drake"]["within_tolerance"] is False


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["impact_window"]["engines"].pop("pinocchio"),
        lambda r: r["impact_window"]["engines"].update(extra={}),
        lambda r: r["impact_window"].update(max_clubhead_deflection_m=0.0),
        lambda r: r["impact_window"].update(max_clubhead_deflection_m=-1.0),
        lambda r: r["impact_window"]["engines"]["opensim"].update(
            max_deflection_difference_vs_mujoco_m=-1e-12
        ),
        lambda r: r["impact_window"]["engines"]["opensim"].update(
            max_deflection_difference_vs_mujoco_m=float("nan")
        ),
        lambda r: r["impact_window"]["engines"]["opensim"].update(
            max_coordinate_error_vs_reference_rad=float("inf")
        ),
        lambda r: r["impact_window"]["engines"]["opensim"].update(
            max_deflection_difference_vs_mujoco_m=True
        ),
        lambda r: r["impact_window"]["engines"]["opensim"].update(
            max_deflection_difference_vs_mujoco_m="0.0"
        ),
        lambda r: r["impact_window"]["engines"]["mujoco"].update(
            max_deflection_difference_vs_mujoco_m=1e-12
        ),
        lambda r: r.update(refusal="drake refused"),
        lambda r: r.update(refusal=123),
        lambda r: r["impact_window"]["engines"]["drake"].pop(
            "max_coordinate_error_vs_reference_rad"
        ),
    ],
    ids=[
        "missing-engine",
        "extra-engine",
        "zero-scale",
        "negative-scale",
        "negative-difference",
        "nan-difference",
        "inf-coordinate-error",
        "bool-difference",
        "string-difference",
        "1776-mujoco-nonzero-self-difference",
        "refusal-claims-chain-engine",
        "refusal-wrong-type",
        "missing-coordinate-error",
    ],
)
def test_invalid_or_forged_receipt_never_passes(
    receipt: dict[str, Any], mutate: Any
) -> None:
    forged = copy.deepcopy(receipt)
    mutate(forged)
    with pytest.raises(ValueError, match="r11_chain_receipt|receipt|refusal"):
        verify_chain_receipt(forged)


def test_out_of_tolerance_is_a_recomputed_fail_not_an_exception(
    receipt: dict[str, Any],
) -> None:
    forged = copy.deepcopy(receipt)
    forged["impact_window"]["engines"]["pinocchio"][
        "max_coordinate_error_vs_reference_rad"
    ] = 1.0
    verdict = verify_chain_receipt(_reseal(forged))
    assert verdict["pass"] is False


def test_wrong_top_level_type_is_refused() -> None:
    with pytest.raises(ValueError, match="receipt"):
        verify_chain_receipt(["not-a-mapping"])  # type: ignore[arg-type]


# --- #16962 P0-1: provenance-free, stale and contradicted receipts -----------


def test_p0_1_provenance_free_synthetic_receipt_is_refused() -> None:
    # The audit-3142 bypass: a 3-key dict with pre-subtracted zero errors.
    synthetic = {
        "refusal": "simscape",
        "verdict": "fail",
        "pass": False,
        "impact_window": {
            "max_clubhead_deflection_m": 0.05,
            "engines": {
                name: {
                    "max_deflection_difference_vs_mujoco_m": 0.0,
                    "max_coordinate_error_vs_reference_rad": 0.0,
                }
                for name in CHAIN_ENGINES
            },
        },
    }
    with pytest.raises(ValueError, match="r11_chain_receipt"):
        verify_chain_receipt(synthetic)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema", "r11-chain-shaft-evidence/v0"),
        ("coordinate_frame", "y_up_lh"),
        ("units", "imperial"),
    ],
    ids=["stale-schema", "wrong-coordinate-frame", "non-SI-units"],
)
def test_p0_1_provenance_tags_are_pinned(
    receipt: dict[str, Any], field: str, value: str
) -> None:
    forged = _mutated(receipt, lambda r: r.update({field: value}))
    with pytest.raises(ValueError, match=field):
        verify_chain_receipt(forged)


def test_p0_1_seal_tampering_and_placeholders_are_refused(
    receipt: dict[str, Any],
) -> None:
    tampered = copy.deepcopy(receipt)
    tampered["impact_window"]["engines"]["drake"][
        "max_deflection_difference_vs_mujoco_m"
    ] = 0.0
    with pytest.raises(ValueError, match="receipt_sha256"):
        verify_chain_receipt(tampered)

    for bad_seal in (EMPTY_SHA256, "0" * 63, "Z" * 64):
        placeholder = copy.deepcopy(receipt)
        placeholder["receipt_sha256"] = bad_seal
        with pytest.raises(ValueError, match="receipt_sha256"):
            verify_chain_receipt(placeholder)

    unsealed = copy.deepcopy(receipt)
    unsealed.pop("receipt_sha256")
    with pytest.raises(ValueError, match="receipt_sha256"):
        verify_chain_receipt(unsealed)


def test_p0_1_stale_shaft_spec_digest_is_refused(receipt: dict[str, Any]) -> None:
    def mutate(forged: dict[str, Any]) -> None:
        forged["shaft_spec"]["n_links"] = 8
        forged["shaft_spec_sha256"] = hashlib.sha256(
            _canonical(forged["shaft_spec"])
        ).hexdigest()

    with pytest.raises(ValueError, match="shaft_spec"):
        verify_chain_receipt(_mutated(receipt, mutate))


def test_p0_1_short_or_reversed_impact_window_is_refused(
    receipt: dict[str, Any],
) -> None:
    short = _mutated(
        receipt,
        lambda r: r["impact_window"].update(window_s_from_impact=[0.0, 0.0005]),
    )
    with pytest.raises(ValueError, match="window_s_from_impact|frame"):
        verify_chain_receipt(short)
    reversed_window = _mutated(
        receipt,
        lambda r: r["impact_window"].update(window_s_from_impact=[0.0, -0.08]),
    )
    with pytest.raises(ValueError, match="window_s_from_impact"):
        verify_chain_receipt(reversed_window)


def test_p0_1_recorded_fail_contradicting_the_recompute_is_refused(
    receipt: dict[str, Any],
) -> None:
    # A zeroed-error record that recomputes to pass but records "fail" is a
    # provenance contradiction, not a silent flip to pass (audit 3142 P0-1).
    def mutate(forged: dict[str, Any]) -> None:
        forged["verdict"] = "fail"
        for entry in forged["impact_window"]["engines"].values():
            entry["max_deflection_difference_vs_mujoco_m"] = 0.0
            entry["max_coordinate_error_vs_reference_rad"] = 0.0

    with pytest.raises(ValueError, match="r11_chain_receipt"):
        verify_chain_receipt(_mutated(receipt, mutate))


def test_p0_1_seal_helper_agrees_with_the_test_oracle(receipt: dict[str, Any]) -> None:
    from src.shared.python.motion_matching import club_shaft_chain as shaft_mod

    sealed = shaft_mod.seal_chain_receipt(receipt)
    assert sealed["receipt_sha256"] == receipt["receipt_sha256"]
    assert sealed["receipt_sha256"] != EMPTY_SHA256
    assert verify_chain_receipt(sealed)["pass"] is True


# --- #16962 P0-2: physical envelope on the deflection scale ------------------


@pytest.mark.parametrize(
    "bad_scale",
    [100.0, 1e-15, 1e-310],
    ids=["100m-scale-inflation", "rigid-dead-excitation-scale", "subnormal-scale"],
)
def test_p0_2_unphysical_deflection_scale_is_refused(
    receipt: dict[str, Any], bad_scale: float
) -> None:
    forged = _mutated(
        receipt,
        lambda r: r["impact_window"].update(max_clubhead_deflection_m=bad_scale),
    )
    with pytest.raises(ValueError, match="max_clubhead_deflection_m"):
        verify_chain_receipt(forged)


@pytest.mark.parametrize("edge", [1e-4, 0.50], ids=["min-envelope", "max-envelope"])
def test_p0_2_envelope_edges_still_recompute(
    receipt: dict[str, Any], edge: float
) -> None:
    forged = _mutated(
        receipt,
        lambda r: r["impact_window"].update(max_clubhead_deflection_m=edge),
    )
    verdict = verify_chain_receipt(forged)
    assert all(
        math.isfinite(e["relative_difference"]) for e in verdict["engines"].values()
    )


def test_p0_2_huge_difference_never_emits_an_infinite_relative(
    receipt: dict[str, Any],
) -> None:
    def mutate(forged: dict[str, Any]) -> None:
        forged["impact_window"]["max_clubhead_deflection_m"] = 1e-4
        forged["impact_window"]["engines"]["drake"][
            "max_deflection_difference_vs_mujoco_m"
        ] = 1e308

    with pytest.raises(ValueError, match="relative"):
        verify_chain_receipt(_mutated(receipt, mutate))


# --- #16962 DbC numeric hygiene (audit 3142 P1-2 subset) ---------------------


def test_hygiene_fraction_np_bool_and_huge_int_are_refused(
    receipt: dict[str, Any],
) -> None:
    from fractions import Fraction

    import numpy as np

    frac = copy.deepcopy(receipt)
    # Not resealable by definition: a Fraction is not RFC-8259 JSON, and the
    # field check must refuse it before the seal is ever consulted.
    frac["impact_window"]["engines"]["drake"][
        "max_deflection_difference_vs_mujoco_m"
    ] = Fraction(0, 1)
    with pytest.raises(ValueError, match="number"):
        verify_chain_receipt(frac)

    for bad in (10**400, np.bool_(True), np.nan):
        forged = copy.deepcopy(receipt)
        forged["impact_window"]["max_clubhead_deflection_m"] = bad
        with pytest.raises(ValueError, match="max_clubhead_deflection_m"):
            verify_chain_receipt(forged)


def test_hygiene_negative_zero_surrogates_and_radian_ceiling(
    receipt: dict[str, Any],
) -> None:
    neg_zero = _mutated(
        receipt,
        lambda r: r["impact_window"]["engines"]["drake"].update(
            max_deflection_difference_vs_mujoco_m=-0.0
        ),
    )
    verdict = verify_chain_receipt(neg_zero)
    assert (
        math.copysign(1.0, verdict["engines"]["drake"]["deflection_difference_m"])
        == 1.0
    )
    assert math.copysign(1.0, verdict["engines"]["drake"]["relative_difference"]) == 1.0

    surrogate = _mutated(receipt, lambda r: r.update(refusal="simscape \ud800"))
    with pytest.raises(ValueError, match="refusal"):
        verify_chain_receipt(surrogate)

    wild = _mutated(
        receipt,
        lambda r: r["impact_window"]["engines"]["opensim"].update(
            max_coordinate_error_vs_reference_rad=1e50
        ),
    )
    with pytest.raises(ValueError, match="coordinate"):
        verify_chain_receipt(wild)
