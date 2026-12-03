"""Non-finite and WARN-mode coverage for the UD-only validator twin (#16143).

``src/shared/python/_contracts_validators.py`` is the UpstreamDrift-only twin of
the Tools-canonical ``contracts.py`` helpers. It carried the same two defects:
``NaN <= 0`` is false, so ``require_positive(nan)`` passed, and a ``NaN`` norm
made ``abs(norm - 1.0) > tol`` false, so ``require_unit_vector`` passed too.
Its ``require_*`` helpers and ``ensure_valid_result`` also raised directly, so
WARN raised instead of logging and continuing. These tests pin the twin to the
same semantics the canonical copy adopts in #16144.
"""

from __future__ import annotations

from collections.abc import Iterator
from math import inf, nan
from types import SimpleNamespace

import pytest

from src.shared.python._contracts_exceptions import (
    PostconditionError,
    PreconditionError,
)
from src.shared.python._contracts_level import (
    ContractLevel,
    _ContractState,
    set_contract_level,
)
from src.shared.python._contracts_validators import (
    ensure_valid_result,
    require_finite,
    require_positive,
    require_unit_vector,
)

pytestmark = pytest.mark.unit

_INVALID = SimpleNamespace(is_valid=False, get_error_messages=lambda: ["bad pose"])


@pytest.fixture(autouse=True)
def _enforce_then_restore() -> Iterator[None]:
    previous = _ContractState.level
    set_contract_level(ContractLevel.ENFORCE)
    try:
        yield
    finally:
        set_contract_level(previous)


@pytest.mark.parametrize("value", [nan, inf, -inf])
def test_require_positive_rejects_nonfinite(value: float) -> None:
    with pytest.raises(PreconditionError, match="mass"):
        require_positive(value, "mass")


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_require_positive_still_rejects_non_positive(value: float) -> None:
    with pytest.raises(PreconditionError, match="mass"):
        require_positive(value, "mass")


def test_require_positive_accepts_finite_positive() -> None:
    require_positive(1e-300, "mass")


@pytest.mark.parametrize("component", [nan, inf, -inf])
def test_require_unit_vector_rejects_nonfinite(component: float) -> None:
    with pytest.raises(PreconditionError, match="axis"):
        require_unit_vector([component, 0.0, 0.0], "axis")


def test_require_unit_vector_accepts_unit_and_rejects_off_tolerance() -> None:
    require_unit_vector([0.0, 0.6, 0.8], "axis")
    with pytest.raises(PreconditionError, match="axis"):
        require_unit_vector([0.0, 0.0, 1.1], "axis")


def test_enforce_keeps_typed_exceptions_for_finite_and_result() -> None:
    with pytest.raises(PreconditionError, match="positions"):
        require_finite([1.0, inf], "positions")
    with pytest.raises(PostconditionError, match="bad pose"):
        ensure_valid_result(_INVALID)


def test_warn_logs_each_violation_and_continues(
    caplog: pytest.LogCaptureFixture,
) -> None:
    set_contract_level(ContractLevel.WARN)
    with caplog.at_level("WARNING"):
        require_positive(nan, "mass")
        require_unit_vector([nan, 0.0, 0.0], "axis")
        require_finite([inf], "positions")
        ensure_valid_result(_INVALID)
    for kind, detail in [
        ("pre-condition", "mass"),
        ("pre-condition", "axis"),
        ("pre-condition", "positions"),
        ("post-condition", "bad pose"),
    ]:
        assert any(
            f"[DbC {kind}]" in msg and detail in msg for msg in caplog.messages
        ), (kind, detail, caplog.messages)


def test_off_skips_evaluation(caplog: pytest.LogCaptureFixture) -> None:
    set_contract_level(ContractLevel.OFF)
    with caplog.at_level("WARNING"):
        require_positive(nan, "mass")
        require_unit_vector([nan, 0.0, 0.0], "axis")
        require_finite([inf], "positions")
        ensure_valid_result(_INVALID)
    assert not [m for m in caplog.messages if "[DbC" in m]
