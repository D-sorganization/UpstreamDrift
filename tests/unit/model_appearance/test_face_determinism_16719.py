"""Cross-host determinism benchmark for the likeness QC gate (#16719)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from src.shared.python.model_appearance.face_determinism import (
    DEFAULT_COSINE_SPREAD,
    DEFAULT_LANDMARK_RMS_SPREAD,
    SFACE_ALIGNMENT_TEMPLATE,
    DeterminismPin,
    HostRun,
    compare_host_runs,
    pin_from_manifest,
    template_digest,
)
from src.shared.python.model_appearance.face_provenance import load_provenance
from src.shared.python.model_appearance.face_qc import LikenessScore

pytestmark = pytest.mark.unit

_HEX = "a" * 64


def _pin(**overrides: object) -> DeterminismPin:
    base: dict[str, object] = {
        "sface_onnx_sha256": _HEX,
        "opencv_build": "4.10.0",
        "alignment_template_sha256": template_digest(SFACE_ALIGNMENT_TEMPLATE),
        "thread_count": 1,
    }
    base.update(overrides)
    return DeterminismPin(**base)  # type: ignore[arg-type]


def _run(host: str, cosine: float, rms: tuple[float, ...], **pin: object) -> HostRun:
    return HostRun(host, _pin(**pin), LikenessScore(cosine, rms, True))


def test_template_digest_is_stable_and_shape_sensitive() -> None:
    digest = template_digest(SFACE_ALIGNMENT_TEMPLATE)
    assert digest == template_digest(np.array(SFACE_ALIGNMENT_TEMPLATE))
    assert len(digest) == 64
    with pytest.raises(ValueError, match=r"\(N, 2\)"):
        template_digest(np.asarray(SFACE_ALIGNMENT_TEMPLATE).ravel())
    shifted = np.asarray(SFACE_ALIGNMENT_TEMPLATE) + 1e-9
    assert digest != template_digest(shifted)


def test_template_digest_rejects_non_finite() -> None:
    bad = np.asarray(SFACE_ALIGNMENT_TEMPLATE).copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        template_digest(bad)


def test_sface_template_is_five_points_in_the_112_crop() -> None:
    template = np.asarray(SFACE_ALIGNMENT_TEMPLATE)
    assert template.shape == (5, 2)
    assert ((template > 0.0) & (template < 112.0)).all()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sface_onnx_sha256", "A" * 64),
        ("sface_onnx_sha256", "a" * 63),
        ("alignment_template_sha256", ""),
        ("opencv_build", ""),
        ("opencv_build", 4),
        ("thread_count", 0),
        ("thread_count", True),
        ("thread_count", 1.0),
    ],
)
def test_pin_contracts_fail_closed(field: str, value: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        _pin(**{field: value})


def test_pin_from_manifest_uses_the_pinned_sface_hash() -> None:
    pin = pin_from_manifest(opencv_build="4.10.0", thread_count=2)
    sface = {a.artifact_id: a for a in load_provenance().artifacts}["opencv_zoo_sface"]
    assert pin.sface_onnx_sha256 == sface.sha256
    assert pin.alignment_template_sha256 == template_digest(SFACE_ALIGNMENT_TEMPLATE)
    assert pin.thread_count == 2


def test_identical_runs_pass() -> None:
    report = compare_host_runs(
        [_run("hub", 0.71, (0.01, 0.02)), _run("node-1", 0.71, (0.01, 0.02))]
    )
    assert report.passed
    assert report.pin_mismatches == ()
    assert report.cosine_spread == 0.0
    assert report.landmark_rms_spread == 0.0


def test_spread_inside_tolerance_passes_and_outside_fails() -> None:
    small = DEFAULT_COSINE_SPREAD / 2
    ok = compare_host_runs([_run("a", 0.7, (0.01,)), _run("b", 0.7 + small, (0.01,))])
    assert ok.passed
    big = DEFAULT_LANDMARK_RMS_SPREAD * 2
    bad = compare_host_runs([_run("a", 0.7, (0.01,)), _run("b", 0.7, (0.01 + big,))])
    assert not bad.passed
    assert bad.landmark_rms_spread == pytest.approx(big)


def test_pin_mismatch_fails_and_names_the_field() -> None:
    report = compare_host_runs(
        [_run("a", 0.7, (0.01,)), _run("b", 0.7, (0.01,), thread_count=8)]
    )
    assert not report.passed
    assert report.pin_mismatches == ("thread_count",)


def test_verdict_disagreement_fails_even_inside_spread() -> None:
    left = _run("a", 0.7, (0.01,))
    right = dataclasses.replace(
        left, host="b", score=LikenessScore(0.7, (0.01,), False)
    )
    assert not compare_host_runs([left, right]).passed


@pytest.mark.parametrize(
    "runs",
    [
        [],
        [_run("a", 0.7, (0.01,))],
        [_run("a", 0.7, (0.01,)), _run("a", 0.7, (0.01,))],
        [_run("a", 0.7, (0.01,)), _run("b", 0.7, (0.01, 0.02))],
    ],
)
def test_compare_preconditions(runs: list[HostRun]) -> None:
    with pytest.raises(ValueError):
        compare_host_runs(runs)


def test_tolerance_preconditions() -> None:
    runs = [_run("a", 0.7, (0.01,)), _run("b", 0.7, (0.01,))]
    with pytest.raises(ValueError):
        compare_host_runs(runs, cosine_spread=-1.0)
    with pytest.raises(ValueError):
        compare_host_runs(runs, landmark_rms_spread=float("nan"))


def test_host_run_contracts() -> None:
    with pytest.raises(ValueError):
        HostRun("", _pin(), LikenessScore(0.7, (0.01,), True))
    with pytest.raises(TypeError):
        HostRun("a", "pin", LikenessScore(0.7, (0.01,), True))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        HostRun("a", _pin(), (0.7, (0.01,), True))  # type: ignore[arg-type]
