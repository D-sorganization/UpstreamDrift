"""Contract tests for probe certificates and the numpy verifier (NSX-25).

Previously untested: ``probe_certificates``. A minimal one-frame stacked
system (``-z1 <= -0.5``) certifies ``f(z) = z1 >= 0.4`` with dual ``d = 1``,
bound ``0.5`` and minimising witness ``z = (0.5, 0)``.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from src.shared.python.loop_nullspace.evidence import (
    AllocationDependence,
    InputProvenance,
    ModelProvenance,
    QuantityRecord,
)
from src.shared.python.loop_nullspace.probe_certificates import (
    KIND_FARKAS,
    KIND_LOWER,
    KIND_WITNESS,
    LeafCertificate,
    Verdict,
    Witness,
    arr_or_none,
    dumps,
    leaf_verdict,
    record_from_dict,
    record_to_dict,
    verify_leaf,
)
from src.shared.python.loop_nullspace.trajectory_system import StackedSystem

pytestmark = pytest.mark.unit


def _system() -> StackedSystem:
    return StackedSystem(
        n_var=2,
        offsets=(0, 2),
        G=np.array([[-1.0, 0.0]]),
        h=np.array([-0.5]),
        row_labels=("lower",),
        row_hypotheses=("test",),
        cones=(),
        hypothesis_ids=("test",),
        cone_mode="exact",
    )


def _leaf(**overrides: object) -> LeafCertificate:
    defaults: dict[str, object] = {
        "kind": KIND_LOWER,
        "frame": 0,
        "c": np.array([1.0, 0.0]),
        "const": 0.0,
        "threshold": 0.4,
        "atol": 0.01,
        "verdict": Verdict.HOLDS,
        "witness": np.array([0.5, 0.0]),
        "witness_value": 0.5,
        "dual": np.array([1.0]),
        "lower_bound": 0.5,
    }
    defaults.update(overrides)
    return LeafCertificate(**defaults)  # type: ignore[arg-type]


def test_verify_leaf_accepts_sound_lower_bound() -> None:
    assert verify_leaf(_leaf(), _system()) == []


def test_verify_leaf_rejects_tampered_dual() -> None:
    msgs = verify_leaf(_leaf(dual=np.array([2.0])), _system())
    assert msgs  # stationarity and/or bound must be flagged


def test_verify_leaf_rejects_infeasible_witness() -> None:
    bad = _leaf(witness=np.array([0.0, 0.0]), witness_value=0.0)
    msgs = verify_leaf(bad, _system())
    assert any("violates row" in m for m in msgs)


def test_verify_leaf_rejects_wrong_stored_verdict() -> None:
    msgs = verify_leaf(_leaf(verdict=Verdict.FAILS), _system())
    assert any("stored verdict" in m for m in msgs)


def test_verify_leaf_rejects_wrong_c_shape() -> None:
    msgs = verify_leaf(_leaf(c=np.array([1.0, 0.0, 0.0])), _system())
    assert msgs and "c has shape" in msgs[0]


def test_verify_leaf_requires_leaf_type() -> None:
    with pytest.raises(TypeError):
        verify_leaf("not a leaf", _system())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kind", "bound", "witness_value", "expected", "reason"),
    [
        (KIND_FARKAS, None, None, Verdict.UNDECIDED, "EMPTY_FEASIBLE_SET"),
        (KIND_LOWER, 0.5, 0.1, Verdict.FAILS, ""),
        (KIND_LOWER, 0.5, None, Verdict.HOLDS, ""),
        (KIND_LOWER, 0.405, None, Verdict.UNDECIDED, "BOUNDARY"),
        (KIND_LOWER, None, None, Verdict.UNDECIDED, "NO_DUAL_CERTIFICATE"),
        (KIND_WITNESS, None, 0.9, Verdict.UNDECIDED, "WITNESS_NOT_VIOLATING"),
        (KIND_WITNESS, None, 0.1, Verdict.FAILS, ""),
    ],
)
def test_leaf_verdict_rules(
    kind: str,
    bound: float | None,
    witness_value: float | None,
    expected: Verdict,
    reason: str,
) -> None:
    verdict, why = leaf_verdict(kind, bound, witness_value, 0.4, 0.01)
    assert verdict is expected
    assert why == reason


def test_leaf_rejects_unknown_kind_and_negative_atol() -> None:
    with pytest.raises(ValueError, match="leaf kind"):
        _leaf(kind="BOGUS")
    with pytest.raises(ValueError, match="atol"):
        _leaf(atol=-0.1)


def test_leaf_dict_roundtrip() -> None:
    leaf = _leaf()
    restored = LeafCertificate.from_dict(leaf.to_dict())
    assert restored.kind == leaf.kind
    assert restored.verdict is leaf.verdict
    np.testing.assert_array_equal(restored.c, leaf.c)
    np.testing.assert_array_equal(restored.witness, leaf.witness)
    np.testing.assert_array_equal(restored.dual, leaf.dual)
    assert restored.lower_bound == leaf.lower_bound


def test_leaf_from_dict_rejects_malformed() -> None:
    with pytest.raises(ValueError, match="malformed leaf"):
        LeafCertificate.from_dict({"kind": KIND_LOWER})


def test_witness_dict_roundtrip() -> None:
    witness = Witness(frame=1, z=(np.array([1.0, 2.0]),), value=-0.25)
    restored = Witness.from_dict(witness.to_dict())
    assert restored.frame == 1
    assert restored.value == -0.25
    np.testing.assert_array_equal(restored.z[0], [1.0, 2.0])
    assert restored.x is None


def test_witness_from_dict_rejects_malformed() -> None:
    with pytest.raises(ValueError, match="malformed witness"):
        Witness.from_dict({"frame": 0})


def test_record_dict_roundtrip_with_nan_none_mapping() -> None:
    rec = QuantityRecord(
        values=np.array([[np.nan, np.nan]]),
        units="deg",
        allocation_dependence=AllocationDependence.UNAVAILABLE,
        model_provenance=ModelProvenance("m", "v", "h"),
        input_provenance=InputProvenance("synthetic", "src", "note"),
        reason="missing",
    )
    data = record_to_dict(rec)
    assert data is not None and data["values"] == [None, None]
    restored = record_from_dict(data)
    assert restored is not None
    assert restored.units == "deg"
    assert restored.reason == "missing"
    assert np.isnan(restored.values).all()
    assert record_to_dict(None) is None
    assert record_from_dict(None) is None


def test_arr_or_none_is_readonly_copy() -> None:
    arr = arr_or_none([1.0, 2.0])
    assert arr is not None and not arr.flags.writeable
    assert arr_or_none(None) is None


def test_dumps_is_sorted_and_rejects_nan() -> None:
    assert dumps({"b": 1, "a": 2}) == '{"a": 2, "b": 1}'
    with pytest.raises(ValueError):
        dumps({"a": float("nan")})


def test_leaf_arrays_are_frozen_copies() -> None:
    leaf = _leaf()
    assert leaf.c is not None and not leaf.c.flags.writeable
    with pytest.raises(dataclasses.FrozenInstanceError):
        leaf.threshold = 9.0  # type: ignore[misc]
