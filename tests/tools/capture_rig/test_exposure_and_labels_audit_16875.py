from __future__ import annotations

import pytest

from src.tools.capture_rig.exposure_and_labels import (
    BindCachedExposureController,
    BindCachedSliderSpec,
    CameraExposureSpec,
    ExposureContractError,
    format_exposure_units,
)

pytestmark = pytest.mark.unit


def test_p0_1_slider_spec_rejects_inconsistent_tick_count() -> None:
    with pytest.raises(ExposureContractError):
        BindCachedSliderSpec(
            unit="us", min_value=100.0, max_value=200.0, step_value=50.0, tick_count=100
        )


def test_p1_1_tick_to_value_rejects_overflow_instead_of_silent_clamp() -> None:
    with pytest.raises(ExposureContractError):
        slider = BindCachedSliderSpec(
            unit="us",
            min_value=0.0,
            max_value=1e308,
            step_value=1e305,
            tick_count=10_000_000,
        )
        slider.tick_to_value(10_000)


def test_p1_2_rebind_invalidates_and_syncs_hardware_state() -> None:
    calls: list[tuple[str, bool, float, float]] = []
    ctrl = BindCachedExposureController(
        lambda cam, auto, exp, gain: calls.append((cam, auto, exp, gain))
    )
    spec1 = CameraExposureSpec("cam0", 60.0, 100.0, 10000.0, 10.0, 0.0, 12.0, 0.5)
    ctrl.bind_camera(spec1)
    ctrl.set_auto_exposure("cam0", False)
    ctrl.set_exposure_us("cam0", 500.0)
    calls.clear()
    spec2 = CameraExposureSpec("cam0", 60.0, 200.0, 10000.0, 10.0, 0.0, 12.0, 0.5)
    ctrl.bind_camera(spec2)
    assert calls == [("cam0", True, 200.0, 0.0)]


def test_p1_2_identical_rebind_resyncs_known_hardware_state() -> None:
    # P1-2 sub-defect 1: an identical-spec re-bind must not trust the cache
    # blindly - once a write has reached the driver, re-binding has to re-emit
    # that state so a camera that drifted while the cache was held is re-synced.
    calls: list[tuple[str, bool, float, float]] = []
    ctrl = BindCachedExposureController(
        lambda cam, auto, exp, gain: calls.append((cam, auto, exp, gain))
    )
    spec = CameraExposureSpec("cam0", 60.0, 100.0, 10000.0, 10.0, 0.0, 12.0, 0.5)
    ctrl.bind_camera(spec)
    ctrl.set_auto_exposure("cam0", False)
    ctrl.set_exposure_us("cam0", 500.0)
    written = len(calls)
    ctrl.bind_camera(spec)
    assert len(calls) == written + 1, "identical re-bind must re-sync hardware"
    assert calls[-1] == ("cam0", False, 500.0, 0.0)


def test_p1_2_identical_rebind_before_first_write_stays_silent() -> None:
    # The bind-cache AC pins that a fresh camera's first (identical) re-bind
    # cannot spam hardware: the driver state is unknown, so there is nothing
    # to re-sync and the deduplication contract holds.
    calls: list[tuple[str, bool, float, float]] = []
    ctrl = BindCachedExposureController(
        lambda cam, auto, exp, gain: calls.append((cam, auto, exp, gain))
    )
    spec = CameraExposureSpec("cam0", 60.0, 100.0, 10000.0, 10.0, 0.0, 12.0, 0.5)
    ctrl.bind_camera(spec)
    ctrl.bind_camera(spec)
    assert calls == []


def test_p1_3_format_exposure_units_rejects_invalid_types_and_subnormal() -> None:
    for bad in (
        True,
        False,
        float("nan"),
        float("inf"),
        float("-inf"),
        -1.0,
        0.0,
        "100",
        1e-320,
    ):
        with pytest.raises(ExposureContractError):
            format_exposure_units(bad, 0.0)  # type: ignore[arg-type]


def test_p2_1_set_exposure_us_rejects_negative_or_non_finite() -> None:
    ctrl = BindCachedExposureController(lambda *_: None)
    ctrl.bind_camera(
        CameraExposureSpec("cam0", 60.0, 100.0, 10000.0, 10.0, 0.0, 12.0, 0.5)
    )
    ctrl.set_auto_exposure("cam0", False)
    for bad in (True, float("nan"), float("inf"), -500.0):
        with pytest.raises(ExposureContractError):
            ctrl.set_exposure_us("cam0", bad)  # type: ignore[arg-type]


def test_p1_3_near_one_second_renders_seconds_not_one_over_one() -> None:
    readout = format_exposure_units(999_999.6, 0.0)
    assert readout.shutter_denominator == 0
    assert readout.display_text.startswith("1.00 s")


def test_p0_1_degenerate_step_rejects_inconsistent_tick_count() -> None:
    # Quotient (1e308 - 0) / 5e-324 exceeds _MAX_SLIDER_TICKS, so a
    # tick_count of 10 cannot be bijective; construction must fail closed
    # instead of silently clamping every value to the last tick.
    with pytest.raises(ExposureContractError):
        BindCachedSliderSpec("us", 0.0, 1e308, 5e-324, 10)


def test_p0_1_nonfinite_quotient_rejects_inconsistent_tick_count() -> None:
    # (max - min) overflows to inf, so the quotient is non-finite; the
    # consistency check must reject rather than skip.
    with pytest.raises(ExposureContractError):
        BindCachedSliderSpec("us", -1e308, 1e308, 1.0, 10)


def test_p2_2_camera_exposure_spec_rejects_inverted_exposure_bounds() -> None:
    with pytest.raises(ExposureContractError):
        CameraExposureSpec("cam0", 60.0, 5000.0, 1000.0, 10.0, 0.0, 12.0, 0.5)


def test_slider_spec_rejects_step_below_float_resolution_at_offset() -> None:
    # AC-03 tick bijection: at a 1e16 offset the float spacing is 2.0, so a
    # 1.0 step is absorbed - tick 1 maps to the same value as tick 0 and
    # value_to_tick(tick_to_value(1)) returns 0. Such a spec must fail closed
    # at construction instead of silently collapsing distinct ticks.
    with pytest.raises(ExposureContractError):
        BindCachedSliderSpec("us", 1e16, 1e16 + 100.0, 1.0, 100)
