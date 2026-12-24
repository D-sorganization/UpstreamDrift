"""Tests for scale-relative URDF/MJCF extent parity (issue #16971).

The parity bound is ``abs(a - b) <= atol + rtol * max(abs(a), abs(b))``
with ``atol = 1e-12`` m kept as the floor and ``rtol = 1e-9``. A bare
absolute bound false-rejects float64 roundoff once
``eps * extent > 1e-12`` m (e.g. extents near 1e6 m).
"""

from __future__ import annotations

import pytest
from src.shared.python.physics import extent_parity as ep
from src.shared.python.physics.extent_parity import (
    EXTENT_PARITY_ATOL_M,
    EXTENT_PARITY_RTOL,
    ExtentParityError,
    extents_match,
)


@pytest.mark.unit
def test_named_constants_pin_spec_values() -> None:
    assert EXTENT_PARITY_ATOL_M == 1e-12
    assert EXTENT_PARITY_RTOL == 1e-9


@pytest.mark.unit
def test_large_magnitude_representation_delta_passes() -> None:
    # delta ~1e-4 m at 1e6 m scale is 1e-10 relative (< rtol).
    assert extents_match(1_000_000.0, 1_000_000.0001) is True


@pytest.mark.unit
def test_same_absolute_delta_at_unit_scale_fails() -> None:
    with pytest.raises(ExtentParityError):
        extents_match(1.0, 1.0 + 1e-4)


@pytest.mark.unit
def test_atol_floor_preserved() -> None:
    assert extents_match(0.0, 1e-13) is True
    with pytest.raises(ExtentParityError):
        extents_match(0.0, 1e-6)


@pytest.mark.unit
def test_both_zero_passes() -> None:
    assert extents_match(0.0, 0.0) is True


@pytest.mark.unit
def test_exact_boundary_passes_and_one_ulp_beyond_fails() -> None:
    a = 2.0
    tol = 1e-12 + 1e-9 * (a + (1e-12 + 1e-9 * a))
    assert extents_match(a, a + tol * 0.999999) is True
    with pytest.raises(ExtentParityError):
        extents_match(a, a + tol * 1.000001 + 1e-15)


@pytest.mark.unit
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_extent_rejected(bad: float) -> None:
    with pytest.raises(ExtentParityError):
        extents_match(bad, 1.0)
    with pytest.raises(ExtentParityError):
        extents_match(1.0, bad)


@pytest.mark.unit
@pytest.mark.parametrize("bad", [True, False, "1.0", None, [1.0]])
def test_wrong_type_rejected(bad: object) -> None:
    with pytest.raises(ExtentParityError):
        extents_match(bad, 1.0)  # type: ignore[arg-type]
    with pytest.raises(ExtentParityError):
        extents_match(1.0, bad)  # type: ignore[arg-type]


@pytest.mark.unit
def test_negative_extent_rejected() -> None:
    with pytest.raises(ExtentParityError):
        extents_match(-1.0, 1.0)


@pytest.mark.unit
def test_negative_extent_refused_by_precondition_not_mismatch() -> None:
    # The exception type alone does not pin the guard: without the
    # non-negative check a negative max(left, right) makes the tolerance
    # negative, so equal negatives still raise -- as a bogus "parity
    # mismatch". Assert on the refusal reason.
    with pytest.raises(ExtentParityError, match="non-negative"):
        extents_match(-1.0, 1.0)
    with pytest.raises(ExtentParityError, match="non-negative"):
        extents_match(1.0, -1.0)
    with pytest.raises(ExtentParityError, match="non-negative"):
        extents_match(-2.0, -2.0)


@pytest.mark.unit
def test_int_beyond_float_range_is_typed_refusal() -> None:
    # float() on such an int raises OverflowError; the contract is the
    # typed refusal, never a bare OverflowError escaping the gate.
    with pytest.raises(ExtentParityError):
        extents_match(10**400, 1.0)
    with pytest.raises(ExtentParityError):
        extents_match(1.0, 10**400)


@pytest.mark.unit
def test_genuine_unit_slip_still_refused_at_large_scale() -> None:
    # Diameter-vs-half-extent slip (factor 2) must fail at every scale.
    with pytest.raises(ExtentParityError):
        extents_match(1e6, 2e6)


@pytest.mark.unit
def test_huge_magnitude_overflow_safe() -> None:
    assert extents_match(1e308, 1e308) is True
    with pytest.raises(ExtentParityError):
        extents_match(1e308, 1e307)


@pytest.mark.unit
def test_int_extents_accepted() -> None:
    assert extents_match(2, 2) is True
    with pytest.raises(ExtentParityError):
        extents_match(2, 3)


@pytest.mark.unit
def test_verdict_recomputed_from_constants_not_inline_literal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Forged-constant probe: tightening rtol at runtime must flip the
    # verdict, proving the comparison reads the named constants.
    assert extents_match(1.0, 1.0 + 5e-10) is True
    monkeypatch.setattr(ep, "EXTENT_PARITY_RTOL", 1e-12)
    with pytest.raises(ExtentParityError):
        extents_match(1.0, 1.0 + 5e-10)
