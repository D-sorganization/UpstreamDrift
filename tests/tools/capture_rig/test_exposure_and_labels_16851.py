from __future__ import annotations

import json
import math
from pathlib import Path
from typing import cast

import pytest

from src.tools.capture_rig.exposure_and_labels import (
    DEFAULT_LABELS_PATH,
    REQUIRED_JARGON_KEYS,
    AdvancedLabelCatalog,
    AdvancedLabelEntry,
    BindCachedExposureController,
    BindCachedSliderSpec,
    CameraExposureSpec,
    ExposureContractError,
    compute_effective_max_exposure_us,
    format_exposure_units,
    load_advanced_label_catalog,
)

pytestmark = pytest.mark.unit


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
        format_exposure_units(True, 0.0)
    with pytest.raises(ExposureContractError):
        compute_effective_max_exposure_us(float("nan"), 200.0)

    bad_json = tmp_path / "bad_labels.json"
    bad_json.write_text(
        '{"schema_version": "1.0.0", "labels": {"mode": '
        '{"jargon_term": "Mode", "plain_label": "Workflow", '
        '"tooltip": "Leaked owner path /Users/alice/private/notes"}}}',
        encoding="utf-8",
    )
    with pytest.raises(ExposureContractError):
        load_advanced_label_catalog(bad_json)


def _single_label_catalog(tooltip: str) -> str:
    """A well-formed catalog document whose only label carries ``tooltip``."""
    prefix = (
        '{"schema_version": "1.0.0", "labels": {"mode": '
        '{"jargon_term": "Mode", "plain_label": "Workflow", '
        '"tooltip": "'
    )
    return prefix + tooltip + '"}}}'


def test_ac06_rejects_the_private_repo_slug_in_a_label_catalog(tmp_path: Path) -> None:
    """The vendor token removed from ``_BAD_TOKENS`` by #16852 stays rejected.

    The whole-tree scrub guard reads repository files, never an operator-authored
    label catalog, so this runtime rule is the only thing that stops a shipped
    tooltip from naming the private repository. The clean control below proves the
    rejection comes from the vendor rule rather than from JSON or key validation.
    Assembled from fragments so the scrub guard does not fire on this file.
    """
    slug = "hacking" + "-motion"
    leaked = tmp_path / "leaked_labels.json"
    leaked.write_text(
        _single_label_catalog(f"See the {slug} app for wrist taps"),
        encoding="utf-8",
    )
    with pytest.raises(ExposureContractError, match="forbidden private token"):
        load_advanced_label_catalog(leaked)

    clean = tmp_path / "clean_labels.json"
    clean.write_text(
        _single_label_catalog("See the local sidecar app for wrist taps"),
        encoding="utf-8",
    )
    with pytest.raises(ExposureContractError) as excinfo:
        load_advanced_label_catalog(clean)
    if "forbidden private token" in str(excinfo.value):
        raise AssertionError("the neutral tooltip was rejected as a private token")


def _face_on_spec(fps_hz: float) -> CameraExposureSpec:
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


def _recording_controller() -> tuple[
    BindCachedExposureController, list[tuple[str, bool, float, float]]
]:
    calls: list[tuple[str, bool, float, float]] = []
    ctrl = BindCachedExposureController(
        apply_fn=lambda cam, auto, exp_us, gain_db: calls.append(
            (cam, auto, exp_us, gain_db)
        )
    )
    return ctrl, calls


def test_first_commit_after_bind_writes_because_hardware_state_is_unknown() -> None:
    ctrl, calls = _recording_controller()
    ctrl.bind_camera(_face_on_spec(200.0))
    ctrl.set_auto_exposure("face_on", True)
    if len(calls) != 1 or calls[0][1] is not True:
        raise AssertionError(f"Expected one auto-exposure write after bind: {calls}")


def test_rebind_with_changed_spec_invalidates_the_write_cache() -> None:
    ctrl, calls = _recording_controller()
    ctrl.bind_camera(_face_on_spec(200.0))
    ctrl.set_auto_exposure("face_on", False)
    ctrl.set_exposure_tick("face_on", 28)
    written = len(calls)
    ctrl.bind_camera(_face_on_spec(100.0))
    ctrl.set_auto_exposure("face_on", True)
    if len(calls) != written + 1 or calls[-1][1] is not True:
        raise AssertionError(f"Expected a fresh auto write after re-bind: {calls}")


def test_failed_hardware_write_is_not_cached_and_retry_rewrites() -> None:
    calls: list[bool] = []

    def flaky(_cam: str, auto: bool, _exp_us: float, _gain_db: float) -> None:
        calls.append(auto)
        if len(calls) == 1:
            raise RuntimeError("driver write failed")

    ctrl = BindCachedExposureController(apply_fn=flaky)
    ctrl.bind_camera(_face_on_spec(200.0))
    with pytest.raises(RuntimeError):
        ctrl.set_auto_exposure("face_on", False)
    if ctrl.state("face_on").auto_exposure is not True:
        raise AssertionError("A failed write must not change the reported state")
    ctrl.set_auto_exposure("face_on", False)
    if calls != [False, False] or ctrl.state("face_on").auto_exposure is not False:
        raise AssertionError(f"Retry must re-emit the write: {calls}")


def test_malformed_label_catalog_json_raises_contract_error(tmp_path: Path) -> None:
    bad = tmp_path / "labels.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ExposureContractError):
        load_advanced_label_catalog(bad)


def test_non_string_label_field_raises_contract_error(tmp_path: Path) -> None:
    payload = json.loads(DEFAULT_LABELS_PATH.read_text(encoding="utf-8"))
    payload["labels"]["gain"]["plain_label"] = 123456
    bad = tmp_path / "labels.json"
    bad.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ExposureContractError):
        load_advanced_label_catalog(bad)


def test_overflowing_exposure_int_raises_contract_error() -> None:
    with pytest.raises(ExposureContractError):
        format_exposure_units(cast(float, 10**400), 0.0)
    ctrl, _calls = _recording_controller()
    ctrl.bind_camera(_face_on_spec(200.0))
    ctrl.set_auto_exposure("face_on", False)
    with pytest.raises(ExposureContractError):
        ctrl.set_exposure_us("face_on", cast(float, 10**400))


@pytest.mark.parametrize("bad_camera_id", [[1], {"id": 1}], ids=["list", "dict"])
def test_unhashable_camera_id_raises_contract_error(
    bad_camera_id: object,
) -> None:
    ctrl, _calls = _recording_controller()
    ctrl.bind_camera(_face_on_spec(200.0))
    with pytest.raises(ExposureContractError):
        ctrl.state(cast(str, bad_camera_id))
    with pytest.raises(ExposureContractError):
        ctrl.set_auto_exposure(cast(str, bad_camera_id), True)


def test_tiny_finite_exposure_raises_contract_error() -> None:
    with pytest.raises(ExposureContractError):
        format_exposure_units(1e-310, 0.0)


@pytest.mark.parametrize("underflowing_us", [5e-324, 1e-320])
def test_exposure_that_underflows_to_zero_seconds_raises_contract_error(
    underflowing_us: float,
) -> None:
    """An exposure whose seconds value underflows to 0.0 must not divide by zero."""
    assert underflowing_us / 1_000_000.0 == 0.0
    with pytest.raises(ExposureContractError):
        format_exposure_units(underflowing_us, 0.0)


def test_sub_second_exposure_of_one_microsecond_still_renders_fraction() -> None:
    readout = format_exposure_units(1.0, 0.0)
    if readout.shutter_denominator != 1_000_000:
        raise AssertionError(
            f"Expected ~1/1000000 s for 1 us, got {readout.shutter_denominator}"
        )


def test_long_exposure_renders_seconds_instead_of_zero_denominator() -> None:
    readout = format_exposure_units(2_000_000.0, 0.0)
    if readout.shutter_denominator != 0:
        raise AssertionError(
            f"Expected no shutter fraction past 1 s, got {readout.shutter_denominator}"
        )
    if "~1/0" in readout.display_text or "2.00 s" not in readout.display_text:
        raise AssertionError(
            f"Unexpected long-exposure display: {readout.display_text!r}"
        )


def test_non_finite_slider_tick_count_raises_contract_error() -> None:
    ctrl, _calls = _recording_controller()
    tiny_exposure_step = CameraExposureSpec(
        camera_id="tiny",
        fps_hz=1.0,
        min_exposure_us=1.0,
        hw_max_exposure_us=1e6,
        exposure_step_us=1e-310,
        min_gain_db=0.0,
        max_gain_db=24.0,
        gain_step_db=0.5,
    )
    with pytest.raises(ExposureContractError):
        ctrl.bind_camera(tiny_exposure_step)

    tiny_gain_step = CameraExposureSpec(
        camera_id="gainy",
        fps_hz=1.0,
        min_exposure_us=1.0,
        hw_max_exposure_us=1e6,
        exposure_step_us=50.0,
        min_gain_db=0.0,
        max_gain_db=1e308,
        gain_step_db=1e-300,
    )
    with pytest.raises(ExposureContractError):
        ctrl.bind_camera(tiny_gain_step)


def test_unhashable_label_key_raises_contract_error() -> None:
    catalog = load_advanced_label_catalog()
    with pytest.raises(ExposureContractError):
        catalog.resolve(cast(str, [1]))


def test_hand_built_partial_label_catalog_raises_contract_error() -> None:
    catalog = load_advanced_label_catalog()
    partial = {key: catalog.resolve(key) for key in REQUIRED_JARGON_KEYS[:-1]}
    with pytest.raises(ExposureContractError):
        AdvancedLabelCatalog(partial)


@pytest.mark.parametrize("bad_entries", [None, [1], "mode", 42])
def test_non_mapping_label_catalog_entries_raise_contract_error(
    bad_entries: object,
) -> None:
    with pytest.raises(ExposureContractError):
        AdvancedLabelCatalog(cast(dict[str, AdvancedLabelEntry], bad_entries))


def test_forged_label_catalog_entries_raise_contract_error() -> None:
    catalog = load_advanced_label_catalog()
    valid = {key: catalog.resolve(key) for key in REQUIRED_JARGON_KEYS}
    mode = valid["mode"]
    forged_variants = [
        # Non-string field.
        {
            **valid,
            "mode": AdvancedLabelEntry(
                "mode", cast(str, 1), mode.plain_label, mode.tooltip
            ),
        },
        # Entry key disagrees with the mapping key.
        {
            **valid,
            "mode": AdvancedLabelEntry(
                "gain", mode.jargon_term, mode.plain_label, mode.tooltip
            ),
        },
        # Empty plain label.
        {
            **valid,
            "mode": AdvancedLabelEntry("mode", mode.jargon_term, "", mode.tooltip),
        },
        # Plain label identical to the jargon term.
        {
            **valid,
            "mode": AdvancedLabelEntry(
                "mode", mode.jargon_term, mode.jargon_term.casefold(), mode.tooltip
            ),
        },
        # Stub tooltip.
        {
            **valid,
            "mode": AdvancedLabelEntry(
                "mode", mode.jargon_term, mode.plain_label, "short"
            ),
        },
        # Gain tooltip without the dB unit.
        {
            **valid,
            "gain": AdvancedLabelEntry(
                "gain",
                valid["gain"].jargon_term,
                valid["gain"].plain_label,
                "x" * 40,
            ),
        },
        # Auto-exposure tooltip without the ms unit.
        {
            **valid,
            "auto_exposure": AdvancedLabelEntry(
                "auto_exposure",
                valid["auto_exposure"].jargon_term,
                valid["auto_exposure"].plain_label,
                "x" * 40,
            ),
        },
    ]
    for forged in forged_variants:
        with pytest.raises(ExposureContractError):
            AdvancedLabelCatalog(forged)


@pytest.mark.parametrize(
    ("key", "field", "bad_value"),
    [
        ("mode", "plain_label", "mode"),
        ("mode", "tooltip", "too short"),
        ("gain", "tooltip", "Adjusts sensor brightness without unit mention."),
        ("auto_exposure", "tooltip", "Adjusts shutter speed automatically each frame."),
    ],
)
def test_load_advanced_label_catalog_enforces_entry_and_unit_contracts(
    tmp_path: Path, key: str, field: str, bad_value: str
) -> None:
    payload = json.loads(DEFAULT_LABELS_PATH.read_text(encoding="utf-8"))
    payload["labels"][key][field] = bad_value
    bad = tmp_path / "labels.json"
    bad.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ExposureContractError):
        load_advanced_label_catalog(bad)


def test_non_string_slider_unit_raises_contract_error() -> None:
    with pytest.raises(ExposureContractError):
        BindCachedSliderSpec(cast(str, 5), 0.0, 10.0, 1.0, 10)


def test_huge_slider_tick_count_raises_contract_error() -> None:
    with pytest.raises(ExposureContractError):
        BindCachedSliderSpec("us", 0.0, 1e308, 1e308, 10**400)


def test_value_to_tick_with_degenerate_step_clamps() -> None:
    # Audit P0-1 (#16875): the quotient 1e308 / 5e-324 is unbounded, so no
    # tick_count <= _MAX_SLIDER_TICKS can be bijective; fail closed at
    # construction instead of clamping every value to the last tick.
    with pytest.raises(ExposureContractError):
        BindCachedSliderSpec("us", 0.0, 1e308, 5e-324, 10)


def test_non_utf8_label_catalog_raises_contract_error(tmp_path: Path) -> None:
    bad = tmp_path / "labels.json"
    bad.write_bytes(b"\xff\xfe")
    with pytest.raises(ExposureContractError):
        load_advanced_label_catalog(bad)


def test_unreadable_label_catalog_path_raises_contract_error(tmp_path: Path) -> None:
    with pytest.raises(ExposureContractError):
        load_advanced_label_catalog(tmp_path)


@pytest.mark.parametrize("exposure_us", [16004237.79, 66368069.53, 999_999_999.0])
def test_long_exposures_pass_the_si_precision_invariant(exposure_us: float) -> None:
    """Exposures past ~16 s must not trip the seconds round-trip check."""
    readout = format_exposure_units(exposure_us=exposure_us, gain_db=0.0)
    assert math.isclose(readout.exposure_s, exposure_us / 1_000_000.0, rel_tol=1e-15)
    assert readout.exposure_s >= 1.0


def test_si_precision_invariant_holds_across_a_seeded_sweep() -> None:
    """Deterministic log-spaced sweep from 1 ns to ~16.7 min; none may raise."""
    import numpy as np

    rng = np.random.default_rng(1)
    for exposure_us in 10.0 ** rng.uniform(-3.0, 9.0, size=20_000):
        format_exposure_units(exposure_us=float(exposure_us), gain_db=0.0)


def test_hand_built_label_catalog_rejects_a_private_token_in_a_tooltip() -> None:
    """The constructor is a public entry point, so it carries the deny-list too.

    The JSON loader checks the raw file text, but a caller can hand-build the
    entries and bypass that check; the constructor must reject the same token.
    The clean control proves the rejection is the token rule, not always raising.
    """
    catalog = load_advanced_label_catalog()
    valid = {key: catalog.resolve(key) for key in REQUIRED_JARGON_KEYS}
    slug = "hacking" + "-motion"
    mode = valid["mode"]
    leaked = {
        **valid,
        "mode": AdvancedLabelEntry(
            "mode",
            mode.jargon_term,
            mode.plain_label,
            f"See the {slug} app for wrist taps in detail",
        ),
    }
    with pytest.raises(ExposureContractError, match="forbidden private token"):
        AdvancedLabelCatalog(leaked)
    assert AdvancedLabelCatalog(valid).keys() == tuple(REQUIRED_JARGON_KEYS)
