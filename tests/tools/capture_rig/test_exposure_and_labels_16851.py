from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.tools.capture_rig.exposure_and_labels import (
    REQUIRED_JARGON_KEYS,
    BindCachedExposureController,
    CameraExposureSpec,
    ExposureContractError,
    compute_effective_max_exposure_us,
    format_exposure_units,
    load_advanced_label_catalog,
)

pytestmark = pytest.mark.unit


def _face_on_spec(fps_hz: float = 200.0) -> CameraExposureSpec:
    return CameraExposureSpec(
        camera_id="face_on",
        fps_hz=fps_hz,
        min_exposure_us=100.0,
        hw_max_exposure_us=10_000.0,
        exposure_step_us=50.0,
        min_gain_db=0.0,
        max_gain_db=24.0,
        gain_step_db=0.5,
    )


def _valid_catalog_payload() -> dict[str, object]:
    labels: dict[str, dict[str, str]] = {}
    for key in REQUIRED_JARGON_KEYS:
        labels[key] = {
            "jargon_term": f"term {key}",
            "plain_label": f"plain explanation for {key}",
            "tooltip": f"Explains {key} shutter timing in ms units and db gain",
        }
    return {"schema_version": "1.0.0", "labels": labels}


def test_ac01_ac02_exposure_si_units_and_fps_shutter_ceiling() -> None:
    ceiling_us = compute_effective_max_exposure_us(hw_max_us=10_000.0, fps_hz=200.0)
    if not math.isclose(ceiling_us, 4750.0, rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError(f"Expected 4750.0 us ceiling at 200 Hz, got {ceiling_us}")

    readout = format_exposure_units(exposure_us=1500.0, gain_db=6.0)
    if not math.isclose(readout.exposure_s, 0.0015, rel_tol=1e-12):
        raise AssertionError(f"Expected 0.0015 s SI, got {readout.exposure_s}")
    if not math.isclose(readout.exposure_ms, 1.5, rel_tol=1e-12):
        raise AssertionError(f"Expected 1.5 ms, got {readout.exposure_ms}")
    if readout.shutter_denominator != 667:
        raise AssertionError(
            f"Expected ~1/667 s denominator, got {readout.shutter_denominator}"
        )
    if readout.display_text != "1.50 ms (1500 us | ~1/667 s), Gain 6.0 dB":
        raise AssertionError(f"Unexpected display_text: {readout.display_text!r}")


def test_ac03_ac04_bind_cached_sliders_suppress_duplicate_driver_writes() -> None:
    calls: list[tuple[str, bool, float, float]] = []
    ctrl = BindCachedExposureController(
        apply_fn=lambda cam, auto, exp_us, gain_db: calls.append(
            (cam, auto, exp_us, gain_db)
        )
    )
    spec = CameraExposureSpec(
        camera_id="face_on",
        fps_hz=200.0,
        min_exposure_us=100.0,
        hw_max_exposure_us=10_000.0,
        exposure_step_us=50.0,
        min_gain_db=0.0,
        max_gain_db=24.0,
        gain_step_db=0.5,
    )
    binding = ctrl.bind_camera(spec)
    if binding.exposure_slider.tick_count != 93:  # (4750 - 100) / 50
        raise AssertionError(
            f"Expected 93 ticks, got {binding.exposure_slider.tick_count}"
        )
    if len(calls) != 0:
        raise AssertionError("Initial bind_camera should not spam hardware writes")

    # Re-binding identical spec returns cached binding without side effects
    if ctrl.bind_camera(spec) is not binding:
        raise AssertionError(
            "Expected bind-cached identity on unchanged CameraExposureSpec"
        )

    # Cannot move manual slider while auto_exposure is still enabled (default True)
    with pytest.raises(ExposureContractError, match="auto_exposure"):
        ctrl.set_exposure_tick("face_on", 28)

    ctrl.set_auto_exposure("face_on", False)
    if len(calls) != 1:
        raise AssertionError(
            f"Expected 1 write disabling auto-exposure, got {len(calls)}"
        )

    state = ctrl.set_exposure_tick("face_on", 28)  # 100 + 28*50 = 1500.0 us
    if len(calls) != 2 or not math.isclose(state.exposure_us, 1500.0, rel_tol=1e-12):
        raise AssertionError(f"Expected write #2 at 1500.0 us, got {calls}, {state}")

    # Same tick and sub-step jitter (1512 us -> tick 28) are suppressed by bind cache
    ctrl.set_exposure_tick("face_on", 28)
    ctrl.set_exposure_us("face_on", 1512.0)
    ctrl.set_gain_db("face_on", 0.1)  # rounds to tick 0 (0.0 dB, already cached)
    if len(calls) != 2:
        raise AssertionError(f"Bind cache failed to suppress redundant writes: {calls}")

    ctrl.set_gain_db("face_on", 6.0)
    if len(calls) != 3 or not math.isclose(calls[-1][3], 6.0, rel_tol=1e-12):
        raise AssertionError(f"Expected write #3 at 6.0 dB, got {calls}")


def test_ac05_advanced_label_catalog_covers_all_ten_jargon_terms() -> None:
    catalog = load_advanced_label_catalog()
    expected = {
        "mode",
        "views",
        "gain",
        "auto_exposure",
        "proxies",
        "ingest",
        "plan",
        "reconstruct",
        "kinetics",
        "provenance",
    }
    if set(REQUIRED_JARGON_KEYS) != expected or set(catalog.keys()) != expected:
        raise AssertionError(f"Catalog keys mismatch: {catalog.keys()}")

    for key in expected:
        entry = catalog.resolve(key)
        if entry.plain_label.strip().casefold() == entry.jargon_term.strip().casefold():
            raise AssertionError(f"Term {key!r} was not renamed: {entry.plain_label!r}")
        if len(entry.tooltip.strip()) < 25:
            raise AssertionError(f"Tooltip too short for {key!r}: {entry.tooltip!r}")

    if "db" not in catalog.resolve("gain").tooltip.lower():
        raise AssertionError("Gain tooltip must explain decibel (dB) units")
    if "ms" not in catalog.resolve("auto_exposure").tooltip.lower():
        raise AssertionError(
            "Auto-exposure tooltip must reference shutter time units (ms/us)"
        )


def test_ac06_dbc_rejects_bool_nan_and_private_tokens(tmp_path: Path) -> None:
    with pytest.raises(ExposureContractError):
        format_exposure_units(True, 0.0)  # type: ignore[arg-type]
    with pytest.raises(ExposureContractError):
        compute_effective_max_exposure_us(float("nan"), 200.0)

    bad_json = tmp_path / "bad_labels.json"
    bad_json.write_text(
        '{"schema_version": "1.0.0", "labels": {"mode": '
        '{"jargon_term": "Mode", "plain_label": "Workflow", '
        '"tooltip": "Leaked hacking-motion/owner path /Users/alice"}}}',
        encoding="utf-8",
    )
    with pytest.raises(ExposureContractError):
        load_advanced_label_catalog(bad_json)


def test_first_commit_after_bind_writes_despite_seeded_auto_key() -> None:
    calls: list[tuple[str, bool, float, float]] = []
    ctrl = BindCachedExposureController(
        apply_fn=lambda cam, auto, exp_us, gain_db: calls.append(
            (cam, auto, exp_us, gain_db)
        )
    )
    ctrl.bind_camera(_face_on_spec())
    if calls:
        raise AssertionError("bind_camera itself must not write")

    # The hardware state was never written at bind time, so the first commit
    # must reach the driver even when its key matches the seeded default.
    ctrl.set_auto_exposure("face_on", True)
    if len(calls) != 1:
        raise AssertionError(
            f"Expected the first post-bind commit to write once, got {calls}"
        )


def test_rebind_with_changed_spec_invalidates_dedup_cache() -> None:
    calls: list[tuple[str, bool, float, float]] = []
    ctrl = BindCachedExposureController(
        apply_fn=lambda cam, auto, exp_us, gain_db: calls.append(
            (cam, auto, exp_us, gain_db)
        )
    )
    ctrl.bind_camera(_face_on_spec(fps_hz=200.0))
    ctrl.set_auto_exposure("face_on", False)
    ctrl.set_exposure_tick("face_on", 28)  # 1500 us manual exposure
    writes_before_rebind = len(calls)
    if writes_before_rebind != 2:
        raise AssertionError(f"Expected 2 writes before re-bind, got {calls}")

    ctrl.bind_camera(_face_on_spec(fps_hz=100.0))
    if len(calls) != writes_before_rebind:
        raise AssertionError("Re-binding must not itself emit hardware writes")

    # After a changed-spec re-bind the cache must not claim a hardware state
    # it never wrote: the next commit always reaches the driver.
    ctrl.set_auto_exposure("face_on", True)
    if len(calls) != writes_before_rebind + 1:
        raise AssertionError(f"Re-bind must invalidate the dedup cache, got {calls}")


def test_commit_does_not_cache_a_failed_hardware_write() -> None:
    attempts: list[tuple[str, bool, float, float]] = []

    def flaky_apply(cam: str, auto: bool, exp_us: float, gain_db: float) -> None:
        attempts.append((cam, auto, exp_us, gain_db))
        if len(attempts) == 1:
            raise RuntimeError("driver offline")

    ctrl = BindCachedExposureController(apply_fn=flaky_apply)
    ctrl.bind_camera(_face_on_spec())
    with pytest.raises(RuntimeError, match="driver offline"):
        ctrl.set_auto_exposure("face_on", False)

    state = ctrl.state("face_on")
    if state.auto_exposure is not True:
        raise AssertionError(
            "A failed hardware write must not advance the reported state"
        )
    ctrl.set_auto_exposure("face_on", False)
    if len(attempts) != 2:
        raise AssertionError(
            f"Retry after a failed write must re-emit, got {len(attempts)} attempts"
        )


def test_catalog_loader_wraps_malformed_json_in_contract_error(
    tmp_path: Path,
) -> None:
    malformed = tmp_path / "malformed_labels.json"
    malformed.write_text('{"schema_version": "1.0.0", "labels": {', encoding="utf-8")
    with pytest.raises(ExposureContractError, match="valid JSON"):
        load_advanced_label_catalog(malformed)


def test_catalog_loader_rejects_non_string_fields(tmp_path: Path) -> None:
    payload = _valid_catalog_payload()
    labels = payload["labels"]
    if not isinstance(labels, dict):
        raise AssertionError(f"Expected label dict, got {type(labels).__name__}")
    entry = labels["mode"]
    if not isinstance(entry, dict):
        raise AssertionError(f"Expected label entry dict, got {type(entry).__name__}")
    entry["plain_label"] = 123456
    numeric = tmp_path / "numeric_label.json"
    numeric.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ExposureContractError, match="string"):
        load_advanced_label_catalog(numeric)


def test_format_exposure_units_underflow_and_long_exposure_edges() -> None:
    with pytest.raises(ExposureContractError, match="underflow"):
        format_exposure_units(5e-324, 0.0)

    long_readout = format_exposure_units(2_500_000.0, 0.0)
    if "~1/0" in long_readout.display_text:
        raise AssertionError(
            f"Exposure >= 2 s must not render a 1/0 shutter: {long_readout.display_text!r}"
        )
    if "~2.5 s" not in long_readout.display_text:
        raise AssertionError(
            f"Exposure >= 1 s must render seconds directly: {long_readout.display_text!r}"
        )
    if long_readout.shutter_denominator != 0:
        raise AssertionError(
            f"Expected shutter_denominator 0 for >= 1 s, got {long_readout.shutter_denominator}"
        )

    one_sec = format_exposure_units(1_000_000.0, 0.0)
    if "~1.0 s" not in one_sec.display_text or "~1/1" in one_sec.display_text:
        raise AssertionError(
            f"Exactly 1 s must render seconds directly: {one_sec.display_text!r}"
        )
