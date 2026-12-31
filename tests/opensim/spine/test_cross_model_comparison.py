"""Cross-model comparison and attribution (SPN-14b, #12770).

Every number is INVENTED: receipts and load artifacts are synthetic.  Tests
cover attribution, integrity and availability rules, not physiology.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.opensim.python.spine.cross_model_comparison import (
    ComparisonArm,
    ComparisonIntegrityError,
    build_cross_model_comparison,
)
from src.engines.physics_engines.opensim.python.spine.study_receipt import (
    FileRecord,
    load_receipt,
    write_receipt,
)
from tests.opensim.spine.test_study_aggregation import _write_study

pytestmark = pytest.mark.unit


def _hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _arm(
    folder: Path,
    arm_id: str,
    *,
    base: str = "model-a",
    law: str = "law-1",
    passive: bool = True,
    scale: float = 1.0,
    status: str = "pass",
    motion: str = "swing",
    own_couplers: bool = False,
    model_file: str | None = None,
    **request: Any,
) -> ComparisonArm:
    source = "native" if own_couplers else "shipped"
    path = _write_study(folder, arm_id, status, source, scale)
    model = model_file or f"{base}-{passive}"
    law_id = None if own_couplers else law
    fields = {"model": model, "model_id": base, "coupling_law_id": law_id}
    receipt = replace(
        load_receipt(path),
        law=law,
        request={"study_id": arm_id, "cost_exponent": 3, **fields, **request},
        inputs=(
            FileRecord("motion", "swing.sto", _hex(motion.encode())),
            FileRecord("segmental_model", "m.osim", _hex(model.encode())),
        ),
    )
    write_receipt(receipt, path)
    return ComparisonArm(arm_id, base, passive, receipt_path=path)


def _relabel_levels(arm: ComparisonArm, levels: list[str]) -> None:
    """Rewrite the level names of an arm's artifact and its recorded hash."""
    path = arm.receipt_path
    assert path is not None
    receipt = load_receipt(path)
    (record,) = receipt.artifacts
    npz = path.parent / record.name
    with np.load(npz) as data:
        arrays = {**data, "levels": np.array(levels)}
    np.savez(npz, **arrays)
    artifact = replace(record, sha256=_hex(npz.read_bytes()))
    write_receipt(replace(receipt, artifacts=(artifact,)), path)


@pytest.mark.parametrize(
    ("change", "factors", "attribution"),
    [
        ({"passive": False}, ("passive_stiffness",), "passive_stiffness"),
        ({"law": "law-2"}, ("distribution",), "distribution"),
        (
            {"law": "law-2", "passive": False},
            ("distribution", "passive_stiffness"),
            "confounded",
        ),
        ({"base": "model-b"}, ("geometry", "muscles"), "confounded"),
    ],
)
def test_attribution_is_confounded_unless_exactly_one_factor_differs(
    tmp_path: Path,
    change: dict[str, Any],
    factors: tuple[str, ...],
    attribution: str,
) -> None:
    report = build_cross_model_comparison(
        [_arm(tmp_path, "a"), _arm(tmp_path, "b", scale=1.5, **change)]
    )
    (pair,) = report.pairs
    assert pair.differing_factors == factors
    assert pair.attribution == attribution
    compression = {d.level: d for d in pair.deltas if d.quantity == "compression"}
    delta = compression["L5_S1"]
    assert (delta.baseline_peak, delta.variant_peak, delta.delta) == (300, 450, 150)


def test_own_couplers_of_two_models_never_share_a_law(tmp_path: Path) -> None:
    arms = [
        _arm(tmp_path, "a", own_couplers=True),
        _arm(tmp_path, "b", base="model-b", own_couplers=True),
    ]
    (pair,) = build_cross_model_comparison(arms).pairs
    assert pair.differing_factors == ("distribution", "geometry", "muscles")


def test_missing_and_unqualified_arms_are_never_compared(tmp_path: Path) -> None:
    arms = [
        _arm(tmp_path, "a"),
        _arm(tmp_path, "b", base="model-b", status="unqualified"),
        ComparisonArm("c", "model-c", True, unavailable_reason="asset not pinned"),
    ]
    report = build_cross_model_comparison(arms)
    assert [(a.arm_id, a.status, a.reasons) for a in report.arms] == [
        ("a", "pass", ()),
        ("b", "unqualified", ("invented reason",)),
        ("c", "unavailable", ("asset not pinned",)),
    ]
    assert report.pairs == ()
    assert report.scientific_status == "unqualified" and not report.is_acceptance
    assert "at least two" in report.note


def test_levels_missing_from_one_model_are_unmatched_and_thoracic_dropped(
    tmp_path: Path,
) -> None:
    arms = [_arm(tmp_path, "a"), _arm(tmp_path, "b", base="model-b")]
    _relabel_levels(arms[1], ["L5_S1", "T1_T2"])
    (pair,) = build_cross_model_comparison(arms).pairs
    assert {d.level for d in pair.deltas} == {"L5_S1"}
    assert {u[2] for u in pair.unmatched} == {"L4_L5"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"base": "model-b", "motion": "other swing"}, "input"),
        ({"base": "model-b", "cost_exponent": 2}, "cost_exponent"),
        ({"law": "law-2", "model_file": "edited"}, "segmental model"),
        ({"passive": False, "model_file": "model-a-True"}, "segmental model"),
        ({"law": "law-2", "torso_alignment": "other"}, "torso_alignment"),
        ({}, "no factor"),
    ],
)
def test_arms_that_break_the_design_are_refused(
    tmp_path: Path, change: dict[str, Any], message: str
) -> None:
    arms = [_arm(tmp_path, "a"), _arm(tmp_path, "b", **change)]
    with pytest.raises(ComparisonIntegrityError, match=message):
        build_cross_model_comparison(arms)


def test_code_version_must_match(tmp_path: Path) -> None:
    arms = [_arm(tmp_path, "a"), _arm(tmp_path, "b", base="model-b")]
    path = arms[1].receipt_path
    assert path is not None
    write_receipt(replace(load_receipt(path), code_version="y"), path)
    with pytest.raises(ComparisonIntegrityError, match="code_version"):
        build_cross_model_comparison(arms)


def test_arm_and_request_preconditions(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        ComparisonArm("a", "model-a", True)
    with pytest.raises(TypeError, match="passive_stiffness"):
        ComparisonArm("a", "model-a", 1, unavailable_reason="x")  # type: ignore[arg-type]
    arm = _arm(tmp_path, "a")
    with pytest.raises(ValueError, match="duplicate"):
        build_cross_model_comparison([arm, arm])
    with pytest.raises(ValueError, match="at least two"):
        build_cross_model_comparison([arm])


def _stamp_own_coupler_law(arm: ComparisonArm, version: str | None = None) -> None:
    """Write the law and source strings the drive produces for model couplers."""
    path = arm.receipt_path
    assert path is not None
    receipt = load_receipt(path)
    (model,) = [r for r in receipt.inputs if r.role == "segmental_model"]
    law = f"model-a:model_couplers@{version or f'sha256:{model.sha256[:12]}'}"
    write_receipt(
        replace(receipt, law=law, distribution_source=f"coupling:{law}"), path
    )


@pytest.mark.parametrize(
    ("version", "factors"),
    [
        (None, ("passive_stiffness",)),
        # a hash that is not the arm's own model is a real law difference
        ("sha256:000000000000", ("distribution", "passive_stiffness")),
    ],
)
def test_own_couplers_of_a_passive_variant_are_the_same_distribution(
    tmp_path: Path, version: str | None, factors: tuple[str, ...]
) -> None:
    """The model hash in the law version is not a distribution change (#17112)."""
    arms = [
        _arm(tmp_path, "a", own_couplers=True),
        _arm(tmp_path, "b", passive=False, own_couplers=True),
    ]
    _stamp_own_coupler_law(arms[0])
    _stamp_own_coupler_law(arms[1], version)
    (pair,) = build_cross_model_comparison(arms).pairs
    assert pair.differing_factors == factors
    assert pair.attribution == (factors[0] if len(factors) == 1 else "confounded")
