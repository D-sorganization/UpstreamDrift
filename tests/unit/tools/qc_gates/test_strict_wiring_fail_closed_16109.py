"""Fail-closed acceptance tests for strict exporter wiring (#16109 fixes 2+3)."""

from __future__ import annotations

from typing import Any

import pytest

from src.tools.qc_gates.strict_wiring import (
    REQUIRED_HAND_BACKEND,
    REQUIRED_HAND_LOAD_OBJECTIVE,
    REQUIRED_SPEC_REVISION,
    StrictWiringConfig,
    StrictWiringError,
    verify_strict_wiring,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _modern_spec() -> dict[str, Any]:
    return {
        "spec_revision": {"version": 1, "configuration": REQUIRED_SPEC_REVISION},
        "subject": {"hand_visual_backend": REQUIRED_HAND_BACKEND},
    }


def _pinocchio_ok() -> object:
    return object()


def _valid_kwargs() -> dict[str, Any]:
    return {
        "spec": _modern_spec(),
        "hand_load_objective": REQUIRED_HAND_LOAD_OBJECTIVE,
        "isp_scene": {"schema_version": "isp_scene.v1"},
        "isp_3d_overlay": True,
        "rnea_checker": _pinocchio_ok,
    }


def _strict_call(**overrides: Any) -> Any:
    kwargs = _valid_kwargs()
    kwargs.update(overrides)
    return verify_strict_wiring(StrictWiringConfig(strict_wiring=True), **kwargs)


def test_bare_call_cannot_return_a_clean_strict_verdict() -> None:
    with pytest.raises(StrictWiringError, match="Missing exporter spec"):
        verify_strict_wiring()


def test_missing_spec_is_a_strict_violation() -> None:
    with pytest.raises(StrictWiringError, match="Missing exporter spec"):
        _strict_call(spec=None)


def test_non_mapping_spec_is_a_strict_violation() -> None:
    with pytest.raises(StrictWiringError, match="Missing exporter spec"):
        _strict_call(spec=["skinned_hand_wrists"])


def test_missing_hand_load_objective_is_not_echoed_from_config() -> None:
    with pytest.raises(
        StrictWiringError, match="Missing hand load nullspace objective"
    ):
        _strict_call(hand_load_objective=None)


def test_missing_isp_scene_is_a_strict_violation() -> None:
    with pytest.raises(StrictWiringError, match="Missing isp_scene handle"):
        _strict_call(isp_scene=None)


def test_disabled_isp_scene_is_rejected_as_disabled_not_missing() -> None:
    with pytest.raises(StrictWiringError, match="isp_scene is disabled"):
        _strict_call(isp_scene={})


def test_missing_isp_3d_overlay_is_a_strict_violation() -> None:
    with pytest.raises(StrictWiringError, match="Missing isp_3d_overlay flag"):
        _strict_call(isp_3d_overlay=None)


def test_permissive_isp_scene_default_is_removed() -> None:
    kwargs = _valid_kwargs()
    kwargs.pop("isp_scene")
    with pytest.raises(StrictWiringError, match="Missing isp_scene handle"):
        verify_strict_wiring(StrictWiringConfig(strict_wiring=True), **kwargs)


def test_no_observed_setting_may_be_omitted() -> None:
    for omitted in ("spec", "hand_load_objective", "isp_3d_overlay"):
        kwargs = _valid_kwargs()
        kwargs.pop(omitted)
        with pytest.raises(StrictWiringError):
            verify_strict_wiring(StrictWiringConfig(strict_wiring=True), **kwargs)


def test_strict_disallowing_pinocchio_requirement_is_a_violation() -> None:
    cfg = StrictWiringConfig(strict_wiring=True, require_ztcf_zvcf_pinocchio=False)
    with pytest.raises(StrictWiringError, match="require_ztcf_zvcf_pinocchio"):
        verify_strict_wiring(cfg, **_valid_kwargs())


def test_non_strict_pinocchio_skip_records_a_warning() -> None:
    cfg = StrictWiringConfig(strict_wiring=False, require_ztcf_zvcf_pinocchio=False)
    report = verify_strict_wiring(cfg, **_valid_kwargs())
    assert report.pinocchio_rnea_available is False
    assert any(
        "require_ztcf_zvcf_pinocchio" in warning for warning in report.fallback_warnings
    )


def test_non_strict_missing_inputs_are_recorded_not_echoed() -> None:
    report = verify_strict_wiring(
        StrictWiringConfig(strict_wiring=False),
        spec=None,
        hand_load_objective=None,
        isp_scene=None,
        isp_3d_overlay=None,
        rnea_checker=_pinocchio_ok,
    )
    assert report.hand_backend != REQUIRED_HAND_BACKEND
    assert report.spec_revision_configuration != REQUIRED_SPEC_REVISION
    assert report.hand_load_objective != REQUIRED_HAND_LOAD_OBJECTIVE
    assert report.isp_scene_enabled is False
    assert report.isp_3d_overlay_enabled is False
    assert len(report.fallback_warnings) >= 4


def test_fully_explicit_modern_wiring_is_accepted() -> None:
    report = _strict_call()
    assert report.strict_wiring is True
    assert report.hand_backend == REQUIRED_HAND_BACKEND
    assert report.spec_revision_configuration == REQUIRED_SPEC_REVISION
    assert report.hand_load_objective == REQUIRED_HAND_LOAD_OBJECTIVE
    assert report.isp_scene_enabled is True
    assert report.isp_3d_overlay_enabled is True
    assert report.pinocchio_rnea_available is True
    assert report.fallback_warnings == ()
