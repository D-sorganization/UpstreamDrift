"""Marker-residual gate coverage and degeneracy fail closed (issue #16984).

Findings F3a-c and F5a-d of the post-merge audit of #16976. The gate blessed
inputs it should refuse:

1. ``expected_segments=None`` was the default, so an omitted whole segment was
   undetectable and the run passed.
2. An omitted marker inside a declared segment could not be detected, because
   only the markers present were compared; coverage was never checked.
3. All-zero or coincident-marker residual sets passed, so a degenerate marker
   set scored as a perfect fit.

Every refusal here is an ordinary ``raise`` or a verdict token, never a bare
``assert`` or a :func:`require` call, so ``python -O`` reports identical
verdicts; the subprocess probe at the end pins that.

Model: qwen/qwen-code
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching import opensim_inertia_gate as oig

from .test_opensim_inertia_gate_13991 import _full_event_residuals

pytestmark = pytest.mark.unit

_DECLARED_SEGMENTS = ("pelvis", "thigh_r")


def _honest_segments() -> dict[str, list[float]]:
    """Two declared segments, two distinct non-zero markers each."""
    return {"pelvis": [0.008, 0.011], "thigh_r": [0.014, 0.018]}


def _run_gate(
    segments: dict[str, list[float]],
    **kwargs: Any,  # noqa: ANN401 - forwards to the gate's keyword-only contract
) -> oig.MarkerGateVerdict:
    return oig.evaluate_marker_residual_gate(
        segments, _full_event_residuals(), **kwargs
    )


def test_undeclared_segment_coverage_is_refused_not_passed() -> None:
    """F3a: silence about the segment set is no longer a free pass."""
    with pytest.raises(oig.MarkerResidualGateError):
        _run_gate(_honest_segments())
    with pytest.raises(oig.MarkerResidualGateError):
        _run_gate(
            _honest_segments(), expected_segments=None, infer_expected_segments=False
        )


def test_named_opt_out_restores_map_authoritative_coverage() -> None:
    """The old behaviour survives, but only when the caller names it."""
    verdict = _run_gate(_honest_segments(), infer_expected_segments=True)
    assert verdict.passed is True
    assert verdict.failed_gates == ()


@pytest.mark.parametrize("opt_out", ["yes", 1, 1.0, np.True_, None, [True], object()])
def test_opt_out_refuses_every_non_bool_truthy_form(opt_out: object) -> None:
    """A truthy string or int must not be able to opt out by accident."""
    with pytest.raises(oig.InertiaNumericHygieneError):
        _run_gate(_honest_segments(), infer_expected_segments=opt_out)


def test_declared_segments_and_counts_still_accept_an_honest_run() -> None:
    verdict = _run_gate(
        _honest_segments(),
        expected_segments=_DECLARED_SEGMENTS,
        expected_marker_counts_m={"pelvis": 2, "thigh_r": 2},
    )
    assert verdict.passed is True
    assert verdict.failed_gates == ()


def test_omitted_marker_inside_declared_segment_is_detected() -> None:
    """F3b: three markers expected, two reported is a coverage failure."""
    verdict = _run_gate(
        {"pelvis": [0.008, 0.011], "thigh_r": [0.014]},
        expected_segments=_DECLARED_SEGMENTS,
        expected_marker_counts_m={"pelvis": 3, "thigh_r": 1},
    )
    assert verdict.passed is False
    assert "MISSING_MARKERS:pelvis" in verdict.failed_gates
    assert "EXTRA_MARKERS:pelvis" not in verdict.failed_gates


def test_extra_marker_beyond_the_declared_count_is_detected() -> None:
    verdict = _run_gate(
        {"pelvis": [0.008, 0.011, 0.004], "thigh_r": [0.014]},
        expected_segments=_DECLARED_SEGMENTS,
        expected_marker_counts_m={"pelvis": 2, "thigh_r": 1},
    )
    assert verdict.passed is False
    assert "EXTRA_MARKERS:pelvis" in verdict.failed_gates


def test_marker_counts_are_required_for_every_declared_segment() -> None:
    with pytest.raises(oig.MarkerResidualGateError):
        _run_gate(
            _honest_segments(),
            expected_segments=_DECLARED_SEGMENTS,
            expected_marker_counts_m={"pelvis": 2},
        )


def test_marker_counts_reject_a_segment_outside_the_declared_set() -> None:
    with pytest.raises(oig.MarkerResidualGateError):
        _run_gate(
            _honest_segments(),
            expected_segments=_DECLARED_SEGMENTS,
            expected_marker_counts_m={"pelvis": 2, "thigh_r": 2, "hand_r": 4},
        )


def test_marker_counts_must_be_a_mapping_of_names() -> None:
    with pytest.raises(oig.InertiaNumericHygieneError):
        _run_gate(
            _honest_segments(),
            expected_segments=_DECLARED_SEGMENTS,
            expected_marker_counts_m="pelvis:2",
        )


@pytest.mark.parametrize("bad", [True, np.bool_(True), 2.5, "2", np.array(2)])
def test_non_integral_marker_count_is_a_hygiene_failure(bad: object) -> None:
    with pytest.raises(oig.InertiaNumericHygieneError):
        _run_gate(
            _honest_segments(),
            expected_segments=_DECLARED_SEGMENTS,
            expected_marker_counts_m={"pelvis": bad, "thigh_r": 2},
        )


@pytest.mark.parametrize("bad", [0, -1, np.int64(-3)])
def test_non_positive_marker_count_is_a_policy_failure(bad: object) -> None:
    with pytest.raises(oig.MarkerResidualGateError):
        _run_gate(
            _honest_segments(),
            expected_segments=_DECLARED_SEGMENTS,
            expected_marker_counts_m={"pelvis": bad, "thigh_r": 2},
        )


def test_numpy_integer_marker_count_is_accepted() -> None:
    verdict = _run_gate(
        _honest_segments(),
        expected_segments=_DECLARED_SEGMENTS,
        expected_marker_counts_m={"pelvis": np.int64(2), "thigh_r": 2},
    )
    assert verdict.passed is True


def test_all_zero_marker_residual_set_is_degenerate() -> None:
    """F5: an all-zero set is no measurement, not a perfect fit."""
    verdict = _run_gate(
        {"pelvis": [0.0, 0.0], "thigh_r": [0.014, 0.018]},
        expected_segments=_DECLARED_SEGMENTS,
    )
    assert verdict.passed is False
    assert "DEGENERATE_MARKERS:pelvis" in verdict.failed_gates
    assert "DEGENERATE_MARKERS:thigh_r" not in verdict.failed_gates


def test_coincident_marker_residuals_are_degenerate() -> None:
    """F5: two markers reporting one identical value are a degenerate set."""
    verdict = _run_gate(
        {"pelvis": [0.011, 0.011], "thigh_r": [0.014, 0.018]},
        expected_segments=_DECLARED_SEGMENTS,
    )
    assert verdict.passed is False
    assert "DEGENERATE_MARKERS:pelvis" in verdict.failed_gates


def test_single_marker_segment_is_not_degenerate() -> None:
    verdict = _run_gate(
        {"pelvis": [0.008], "thigh_r": [0.014]},
        infer_expected_segments=True,
    )
    assert verdict.passed is True
    assert verdict.failed_gates == ()


def test_degeneracy_rule_holds_on_the_explicit_opt_out_path() -> None:
    verdict = _run_gate({"pelvis": [0.007, 0.007]}, infer_expected_segments=True)
    assert verdict.passed is False
    assert "DEGENERATE_MARKERS:pelvis" in verdict.failed_gates


def probe_verdicts() -> list[str]:
    """Evaluate every rule added for #16984 from ordinary statements.

    Called by the ``python -O`` probe below; a refusal is recorded as a label so
    the optimized and unoptimized fingerprints can be compared directly.
    """
    outcomes: list[str] = []
    honest = _honest_segments()
    cases: list[tuple[str, Callable[[], oig.MarkerGateVerdict]]] = [
        ("undeclared", lambda: _run_gate(honest)),
        ("opt_out", lambda: _run_gate(honest, infer_expected_segments=True)),
        (
            "missing_marker",
            lambda: _run_gate(
                {"pelvis": [0.008, 0.011], "thigh_r": [0.014]},
                expected_segments=_DECLARED_SEGMENTS,
                expected_marker_counts_m={"pelvis": 3, "thigh_r": 1},
            ),
        ),
        (
            "extra_marker",
            lambda: _run_gate(
                {"pelvis": [0.008, 0.011, 0.004], "thigh_r": [0.014]},
                expected_segments=_DECLARED_SEGMENTS,
                expected_marker_counts_m={"pelvis": 2, "thigh_r": 1},
            ),
        ),
        (
            "zero_residuals",
            lambda: _run_gate(
                {"pelvis": [0.0, 0.0], "thigh_r": [0.014, 0.018]},
                expected_segments=_DECLARED_SEGMENTS,
            ),
        ),
        (
            "coincident",
            lambda: _run_gate(
                {"pelvis": [0.011, 0.011], "thigh_r": [0.014, 0.018]},
                expected_segments=_DECLARED_SEGMENTS,
            ),
        ),
        (
            "count_incomplete",
            lambda: _run_gate(
                honest,
                expected_segments=_DECLARED_SEGMENTS,
                expected_marker_counts_m={"pelvis": 2},
            ),
        ),
        (
            "bool_opt_out",
            lambda: _run_gate(honest, infer_expected_segments="yes"),
        ),
        (
            "zero_count",
            lambda: _run_gate(
                honest,
                expected_segments=_DECLARED_SEGMENTS,
                expected_marker_counts_m={"pelvis": 0, "thigh_r": 2},
            ),
        ),
    ]
    for label, call in cases:
        try:
            verdict = call()
        except (oig.MarkerResidualGateError, oig.InertiaNumericHygieneError) as exc:
            outcomes.append(f"{label}:raised:{type(exc).__name__}")
            continue
        outcomes.append(
            f"{label}:verdict:{int(verdict.passed)}:{','.join(verdict.failed_gates)}"
        )
    return outcomes


_O_PROBE = """
import hashlib
import json
import sys
import tests.unit.motion_matching.test_opensim_inertia_gate_16984 as gate_tests

payload = json.dumps(gate_tests.probe_verdicts(), sort_keys=True)
print(
    sys.flags.optimize,
    hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    len(gate_tests.probe_verdicts()),
)
"""


def _probe_env() -> dict[str, str]:
    """Return the child environment the ``-O`` probe runs in.

    ``PYTHONOPTIMIZE`` is dropped so the ``[]`` arm really runs at optimize 0
    even when the parent ran under that variable; otherwise both arms inherit
    optimize 1 and the mode check below can never be satisfied.
    """
    root = str(Path(__file__).resolve().parents[3])
    env = dict(os.environ)
    env.pop("PYTHONOPTIMIZE", None)
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    return env


def test_o_probe_arm_runs_at_optimize_zero_under_inherited_pythonoptimize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A parent that sets PYTHONOPTIMIZE must not leak it into the ``[]`` arm.
    monkeypatch.setenv("PYTHONOPTIMIZE", "1")
    env = _probe_env()
    if "PYTHONOPTIMIZE" in env:
        raise AssertionError(
            f"probe env leaks PYTHONOPTIMIZE=1: {env['PYTHONOPTIMIZE']}"
        )
    probe = subprocess.run(
        [sys.executable, "-c", "import sys; print(sys.flags.optimize)"],
        cwd=str(Path(__file__).resolve().parents[3]),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if probe.returncode != 0 or probe.stdout.strip() != "0":
        raise AssertionError(
            f"probe arm did not run at optimize 0: {probe.stdout.strip()!r} "
            f"{probe.stderr[-400:]}"
        )


def test_marker_gate_refusals_are_identical_under_python_O() -> None:
    # The -O lane must not turn a refusal back into a pass: the probe runs the
    # same nine cases in a fresh interpreter and the digests have to match.
    root = str(Path(__file__).resolve().parents[3])
    env = _probe_env()
    reports: list[list[str]] = []
    for flags in ([], ["-O"]):
        probe = subprocess.run(
            [sys.executable, *flags, "-c", _O_PROBE],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if probe.returncode != 0:
            raise AssertionError(f"probe {flags} failed: {probe.stderr[-400:]}")
        reports.append(probe.stdout.strip().splitlines()[-1].split())
    if [entry[0] for entry in reports] != ["0", "1"]:
        raise AssertionError(f"probe did not run both modes: {reports}")
    if reports[0][2] == "0" or reports[0][1] != reports[1][1]:
        raise AssertionError(f"gate verdicts diverge under -O: {reports}")
