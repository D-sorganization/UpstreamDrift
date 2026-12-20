"""Fail-closed hardening for face_determinism (#16944 audit follow-up)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from src.shared.python.model_appearance.face_determinism import (
    SFACE_ALIGNMENT_TEMPLATE,
    DeterminismPin,
    DeterminismReport,
    HostRun,
    compare_host_runs,
    template_digest,
)
from src.shared.python.model_appearance.face_qc import LikenessScore

pytestmark = pytest.mark.unit

_HEX = "a" * 64
_EMPTY = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def _pin(**overrides: object) -> DeterminismPin:
    base: dict[str, object] = {
        "sface_onnx_sha256": _HEX,
        "opencv_build": "4.10.0",
        "alignment_template_sha256": template_digest(SFACE_ALIGNMENT_TEMPLATE),
        "thread_count": 1,
    }
    base.update(overrides)
    return DeterminismPin(**base)  # type: ignore[arg-type]


def _score(
    cosine: object = 0.7, rms: object = (0.01,), passed: object = True
) -> LikenessScore:
    return LikenessScore(cosine, rms, passed)  # type: ignore[arg-type]


def _run(
    host: str = "a", cosine: object = 0.7, rms: object = (0.01,), passed: object = True
) -> HostRun:
    return HostRun(host, _pin(), _score(cosine, rms, passed))


def _forged_score(cosine: object, rms: object, passed: object) -> LikenessScore:
    score = object.__new__(LikenessScore)
    object.__setattr__(score, "sface_cosine", cosine)
    object.__setattr__(score, "view_landmark_rms", rms)
    object.__setattr__(score, "passed", passed)
    return score


@pytest.mark.parametrize(
    "host", ["node-a ", " node-a", "node-a\n", "node\ta", "node\x01a", ""]
)
def test_host_whitespace_and_control_rejected(host: str) -> None:
    with pytest.raises((ValueError, TypeError)):
        HostRun(host, _pin(), _score())


# Invisible format characters (Cf), C1 controls and line/paragraph separators
# (Zl/Zp) are all ways to make one host look like two, so they fail closed too.
@pytest.mark.parametrize(
    "suffix", ["\u200b", "\u200d", "\ufeff", "\u2028", "\u2029", "\x85", "\x9b"]
)
def test_host_invisible_characters_rejected(suffix: str) -> None:
    with pytest.raises((ValueError, TypeError)):
        HostRun("node-a" + suffix, _pin(), _score())


def test_host_duplicate_through_invisible_char_stays_distinct() -> None:
    with pytest.raises((ValueError, TypeError)):
        compare_host_runs([_run("node-a"), _run("node-a\u200b")])


@pytest.mark.parametrize("build", ["4.10.0\n", " 4.10.0", "4.10.0 ", "4.10\x00.0"])
def test_opencv_build_whitespace_rejected(build: str) -> None:
    with pytest.raises((ValueError, TypeError)):
        _pin(opencv_build=build)


@pytest.mark.parametrize("build", ["4.10.0\u200b", "4.10.0\ufeff", "4.10.0\x9b"])
def test_opencv_build_invisible_characters_rejected(build: str) -> None:
    with pytest.raises((ValueError, TypeError)):
        _pin(opencv_build=build)


@pytest.mark.parametrize("suffix", ["\n", "\r\n", " ", "\t"])
def test_pin_sha256_trailing_whitespace_rejected(suffix: str) -> None:
    with pytest.raises((ValueError, TypeError)):
        _pin(sface_onnx_sha256=_HEX + suffix)


def test_pin_sha256_trailing_newline_rejected_on_template() -> None:
    with pytest.raises((ValueError, TypeError)):
        _pin(alignment_template_sha256=_HEX + "\n")


@pytest.mark.parametrize("huge", [10**400, -(10**400)])
def test_oversized_numbers_are_value_errors(huge: object) -> None:
    # An int too large for float64 must fail closed as ValueError, never
    # leak a raw OverflowError outside the documented contract.
    with pytest.raises(ValueError):
        HostRun("a", _pin(), _forged_score(huge, (0.01,), True))
    with pytest.raises(ValueError):
        compare_host_runs([_run("a"), _run("b")], cosine_spread=huge)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compare_host_runs([_run("a"), _run("b")], landmark_rms_spread=huge)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DeterminismReport(("a", "b"), (), True, huge, 0.0, False)  # type: ignore[arg-type]


@pytest.mark.parametrize("cosine", [True, float("nan"), float("inf"), 1.5, "0.7"])
def test_forged_cosine_rejected_by_host_run(cosine: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        HostRun("a", _pin(), _forged_score(cosine, (0.01,), True))


@pytest.mark.parametrize(
    "rms", [(), (float("nan"),), (float("inf"),), (-0.1,), (True,), ("x",), [0.01]]
)
def test_forged_rms_rejected_by_host_run(rms: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        HostRun("a", _pin(), _forged_score(0.7, rms, True))


@pytest.mark.parametrize("passed", [1, 0, "no", None, np.bool_(True)])
def test_forged_passed_rejected(passed: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        HostRun("a", _pin(), _forged_score(0.7, (0.01,), passed))


def test_forged_zero_view_does_not_crash_compare() -> None:
    forged_run = object.__new__(HostRun)
    object.__setattr__(forged_run, "host", "b")
    object.__setattr__(forged_run, "pin", _pin())
    object.__setattr__(forged_run, "score", _forged_score(0.7, (), True))
    with pytest.raises((ValueError, TypeError)):
        compare_host_runs([_run("a"), forged_run])


def test_compare_rejects_bad_containers() -> None:
    with pytest.raises((ValueError, TypeError)):
        compare_host_runs("ab")  # type: ignore[arg-type]
    with pytest.raises((ValueError, TypeError)):
        compare_host_runs(r for r in [_run("a"), _run("b")])  # type: ignore[arg-type]
    with pytest.raises((ValueError, TypeError)):
        compare_host_runs({_run("a"), _run("b")})  # type: ignore[arg-type]
    with pytest.raises((ValueError, TypeError)):
        compare_host_runs([_run("a"), object()])  # type: ignore[list-item]
    with pytest.raises((ValueError, TypeError)):
        compare_host_runs([_run("a"), None])  # type: ignore[list-item]


@pytest.mark.parametrize(
    "template",
    [
        True,
        "123",
        1.0,
        [[True, False]],
        [[1.0]],
        [1.0, 2.0],
        [[[1.0, 2.0]]],
        [],
        [[1.0], [1.0, 2.0]],
        {"a": 1},
        None,
        [[float("nan"), 1.0]],
    ],
)
def test_template_digest_rejects_bad_inputs(template: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        template_digest(template)


def test_template_digest_normalises_negative_zero_and_endianness() -> None:
    assert template_digest([[-0.0, 1.0]]) == template_digest([[0.0, 1.0]])
    big = np.array([[0.0, 1.0]], dtype=">f8")
    assert template_digest(big) == template_digest([[0.0, 1.0]])


def test_pin_rejects_empty_sha256() -> None:
    with pytest.raises((ValueError, TypeError)):
        _pin(sface_onnx_sha256=_EMPTY)


def test_report_postconditions_reject_nan_and_forged_pass() -> None:
    with pytest.raises((ValueError, TypeError)):
        DeterminismReport(("a", "b"), (), True, float("nan"), 0.0, True)
    with pytest.raises((ValueError, TypeError)):
        DeterminismReport(("a", "b"), (), True, float("inf"), 0.0, False)
    with pytest.raises((ValueError, TypeError)):
        DeterminismReport(("a", "b"), ("thread_count",), True, 0.0, 0.0, True)
    with pytest.raises((ValueError, TypeError)):
        DeterminismReport(("a", "a"), (), True, 0.0, 0.0, False)
    with pytest.raises((ValueError, TypeError)):
        DeterminismReport(("a", "b"), (), 1, 0.0, 0.0, True)  # type: ignore[arg-type]


def test_forged_record_verifier_recomputes_verdict() -> None:
    # A forged HostRun (bypassing __init__) with mismatched pin must not pass,
    # and a nan cosine must raise rather than leak into the report.
    forged = object.__new__(HostRun)
    object.__setattr__(forged, "host", "b")
    object.__setattr__(forged, "pin", _pin(thread_count=8))
    object.__setattr__(forged, "score", _score())
    report = compare_host_runs([_run("a"), forged])
    assert not report.passed
    assert report.pin_mismatches == ("thread_count",)
    json.dumps(report.__dict__, allow_nan=False)
    with pytest.raises((ValueError, TypeError)):
        DeterminismReport(
            *dataclasses_fields(report), passed=True
        ) if False else compare_host_runs(
            [
                _run("a"),
                HostRun("b", _pin(), _forged_score(float("nan"), (0.01,), True)),
            ]
        )


def dataclasses_fields(
    report: DeterminismReport,
) -> tuple[object, ...]:  # pragma: no cover
    return ()


def test_valid_report_is_json_safe() -> None:
    report = compare_host_runs([_run("a"), _run("b")])
    assert report.passed
    assert math.isfinite(report.cosine_spread)
    json.dumps(
        {"c": report.cosine_spread, "r": report.landmark_rms_spread}, allow_nan=False
    )
