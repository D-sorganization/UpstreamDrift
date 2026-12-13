"""Amplitude-thresholded chatter gate for unilateral contact (#16112).

The epic's chatter gate measures the settled-hold oscillation amplitude as a
fraction of the static hold force. These tests pin that definition, the settled
window, and the honest handling of a trace with no contact.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.grip_contact.contact_acceptance import (
    NO_CONTACT_CHATTER_STATUS,
    SettledHoldChatter,
    amplitude_chatter_fraction,
    evaluate_settled_hold_chatter,
    oscillation_amplitude_n,
    settled_hold_force_n,
)

pytestmark = pytest.mark.unit


def _hold(value: float, n: int = 100) -> np.ndarray:
    return np.full(n, value, dtype=float)


def _sine(
    mean: float, amplitude: float, n: int = 96, cycles: float = 8.0
) -> np.ndarray:
    """Whole cycles with 12 samples per cycle, so the settled tail hits the peaks."""
    phase = np.linspace(0.0, 2.0 * math.pi * cycles, n, endpoint=False)
    return mean + amplitude * np.sin(phase)


def test_constant_preload_has_zero_amplitude_and_passes() -> None:
    summary = evaluate_settled_hold_chatter(_hold(100.0))
    assert isinstance(summary, SettledHoldChatter)
    assert summary.static_hold_force_n == pytest.approx(100.0)
    assert summary.oscillation_amplitude_n == pytest.approx(0.0)
    assert summary.amplitude_fraction == pytest.approx(0.0)
    assert summary.passes is True
    assert summary.status == "pass"
    assert summary.to_dict()["amplitude_fraction"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("amplitude", "passes"),
    [(1.0, True), (10.0, False)],
)
def test_amplitude_is_the_fraction_of_the_hold_force(
    amplitude: float, passes: bool
) -> None:
    summary = evaluate_settled_hold_chatter(_sine(100.0, amplitude), tolerance=0.05)
    assert summary.oscillation_amplitude_n == pytest.approx(amplitude, rel=1e-6)
    assert summary.amplitude_fraction == pytest.approx(amplitude / 100.0, rel=1e-6)
    assert summary.passes is passes
    assert summary.status == ("pass" if passes else "fail")


@pytest.mark.parametrize(("mean", "passes"), [(50.0, False), (200.0, True)])
def test_fraction_is_relative_to_the_static_hold_force(
    mean: float, passes: bool
) -> None:
    """The same absolute wobble is chatter on a light hold and noise on a heavy one."""
    summary = evaluate_settled_hold_chatter(_sine(mean, 5.0), tolerance=0.05)
    assert summary.amplitude_fraction == pytest.approx(5.0 / mean, rel=1e-6)
    assert summary.passes is passes


def test_the_settled_window_is_the_tail_of_the_record() -> None:
    trace = np.concatenate([np.linspace(0.0, 400.0, 20), _hold(100.0, 80)])
    late = evaluate_settled_hold_chatter(trace, settle_fraction=0.5)
    early = evaluate_settled_hold_chatter(trace, settle_fraction=0.05)
    assert late.static_hold_force_n == pytest.approx(100.0)
    assert early.static_hold_force_n > late.static_hold_force_n
    assert late.oscillation_amplitude_n < early.oscillation_amplitude_n
    assert late.settled_from_sample == 50
    assert early.settled_from_sample == 5


def test_tolerance_is_inclusive_at_the_threshold() -> None:
    trace = _sine(100.0, 5.0)
    fraction = amplitude_chatter_fraction(trace)
    assert evaluate_settled_hold_chatter(trace, tolerance=fraction).passes is True
    assert (
        evaluate_settled_hold_chatter(trace, tolerance=fraction * 0.999).passes is False
    )


@pytest.mark.parametrize(
    "trace",
    [
        np.zeros(50),
        -_hold(10.0, 50),
        np.concatenate([_hold(-100.0, 50), _hold(0.0, 50)]),
    ],
)
def test_a_non_positive_hold_force_cannot_pass(trace: np.ndarray) -> None:
    summary = evaluate_settled_hold_chatter(trace)
    assert math.isnan(summary.amplitude_fraction)
    assert summary.passes is False
    assert summary.status == NO_CONTACT_CHATTER_STATUS
    assert summary.to_dict()["amplitude_fraction"] is None


def test_a_trace_too_short_for_the_settled_window_is_rejected() -> None:
    with pytest.raises(ValueError, match="settled"):
        settled_hold_force_n(_hold(1.0, 2), settle_fraction=0.5)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [1.0],
        [[1.0, 2.0]],
        np.array([1.0, np.nan]),
        np.array([1.0, np.inf]),
        np.array([1.0, -np.inf]),
        "abc",
        None,
        True,
    ],
)
def test_invalid_trace_is_rejected(bad: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        settled_hold_force_n(bad)
    with pytest.raises((TypeError, ValueError)):
        oscillation_amplitude_n(bad)
    with pytest.raises((TypeError, ValueError)):
        evaluate_settled_hold_chatter(bad)


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.1, math.nan, math.inf, True, "0.5"])
def test_invalid_settle_fraction_is_rejected(bad: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        settled_hold_force_n(_hold(1.0, 10), settle_fraction=bad)


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.1, math.nan, math.inf, True, "0.1"])
def test_invalid_tolerance_is_rejected(bad: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        evaluate_settled_hold_chatter(_hold(1.0, 10), tolerance=bad)


def test_gate_is_exported_from_the_package_facade() -> None:
    from src.shared.python.grip_contact import (
        evaluate_settled_hold_chatter as exported,
    )

    assert exported is evaluate_settled_hold_chatter


def test_module_holds_no_named_person_or_private_capture_provenance() -> None:
    from src.shared.python.grip_contact import contact_acceptance as module

    text = Path(str(module.__file__)).read_text(encoding="utf-8").lower()
    assert (
        re.search(r"palmer|woods|nicklaus|watson|faldo|snow owl|d-sport", text) is None
    )
    assert re.search(r"/users/|[a-z]:\\users|\.fits\b|\.(csv|xlsx)\b", text) is None
