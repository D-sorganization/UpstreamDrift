"""Failing-first tests for the 2026-12-19 audit of PR #16879 (#16852 clock sync).

Each test pins one finding from ``audits/upstreamdrift_pr16879.md`` against the
head it names. Private helpers are imported on purpose: the audit findings are
about contract budgets inside the fit, not only about public call results.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.motion_capture import hackmotion_clock_sync as hcs

pytestmark = pytest.mark.unit
_G = 1_000_000_000
_SID = "550e8400-e29b-41d4-a716-446655440000"
_SW1 = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
_SW2 = "6ba7b811-9dad-11d1-80b4-00c04fd430c8"


def _tap(i: int, kind: str, rx: int, sensor: int) -> hcs.WristTapAnchorV1:
    return hcs.WristTapAnchorV1(i, kind, rx, sensor)  # type: ignore[arg-type]


def _swing(swing_id: str, mark: int) -> hcs.BundleSwingEntryV1:
    return hcs.BundleSwingEntryV1(swing_id, mark, None, "swings/s.json", 64, "a" * 64)


def _epoch_taps() -> tuple[hcs.WristTapAnchorV1, hcs.WristTapAnchorV1]:
    # Host timestamps at Unix-epoch scale, sensor timestamps zero-based.
    base = 1_700_000_000 * _G
    return (
        _tap(0, "start_tap", base + 1 * _G, 1 * _G),
        _tap(1, "end_tap", base + 101 * _G, 101 * _G),
    )


def test_mapping_tolerance_is_not_scaled_by_the_epoch_offset() -> None:
    """P1-1: an epoch-sized offset must not widen the closure budget to ~17 ms."""
    tol = hcs._closure_budget(1.7e9, 1.7e9, time_base=100.0)
    assert tol < 1e-4, f"closure budget {tol!r} hides millisecond mapping bugs"
    assert tol >= 1e-11 * 100.0


def test_epoch_shifted_two_tap_fit_still_closes_and_seals() -> None:
    model = hcs.fit_wrist_tap_clock_sync(_epoch_taps())
    assert model.sync_label == "anchored_2tap"
    assert model.offset_at_ref_s == pytest.approx(1.7e9 - 0.0, rel=1e-12)
    manifest = hcs.build_clock_sync_bundle_manifest(
        session_id=_SID,
        bundle_created_rx_host_ns=1_700_000_200 * _G,
        clock_sync=model,
        swings=(),
    )
    assert hcs.verify_bundle_manifest_digest(manifest) is True


def _one_tap_model() -> hcs.ClockSyncModelV1:
    return hcs.fit_wrist_tap_clock_sync(
        (_tap(0, "start_tap", 10 * _G, 2 * _G),), session_span_s=np.float64(60.0)
    )


def test_swing_mark_after_the_bundle_seal_is_rejected() -> None:
    """P1-2: a swing stamped after ``bundle_created_rx_host_ns`` cannot be causal."""
    model = _one_tap_model()
    with pytest.raises(hcs.ClockSyncContractError):
        hcs.build_clock_sync_bundle_manifest(
            session_id=_SID,
            bundle_created_rx_host_ns=30 * _G,
            clock_sync=model,
            swings=(_swing(_SW1, 90 * _G),),
        )


def test_swing_marks_must_be_in_increasing_time_order() -> None:
    """P1-2: out-of-order swing marks break the manifest's causal reading."""
    model = _one_tap_model()
    with pytest.raises(hcs.ClockSyncContractError):
        hcs.build_clock_sync_bundle_manifest(
            session_id=_SID,
            bundle_created_rx_host_ns=30 * _G,
            clock_sync=model,
            swings=(_swing(_SW1, 20 * _G), _swing(_SW2, 15 * _G)),
        )


def test_swings_inside_the_seal_window_still_build() -> None:
    model = _one_tap_model()
    manifest = hcs.build_clock_sync_bundle_manifest(
        session_id=_SID,
        bundle_created_rx_host_ns=30 * _G,
        clock_sync=model,
        swings=(_swing(_SW1, 20 * _G), _swing(_SW2, 25 * _G)),
    )
    assert hcs.verify_bundle_manifest_digest(manifest) is True


def test_inverted_prompt_kind_and_tap_index_are_rejected() -> None:
    """P1-3: list order must agree with ``tap_index`` and the tap boundaries."""
    inverted_kind = (
        _tap(1, "end_tap", 10 * _G, 2 * _G),
        _tap(0, "start_tap", 20 * _G, 12 * _G),
    )
    inverted_index = (
        _tap(5, "start_tap", 10 * _G, 2 * _G),
        _tap(2, "end_tap", 110 * _G, 102 * _G),
    )
    for taps in (inverted_kind, inverted_index):
        with pytest.raises(hcs.ClockSyncContractError):
            hcs.fit_wrist_tap_clock_sync(taps)


def test_map_rejects_out_of_bounds_drift_on_a_forged_model() -> None:
    """P2-1: a hand-built model may not map with ``drift_ppm`` beyond the fit bound."""
    good = hcs.fit_wrist_tap_clock_sync(_epoch_taps())
    forged = hcs.ClockSyncModelV1(
        sync_label="anchored_2tap",
        anchor_count=2,
        ref_rx_host_ns=good.ref_rx_host_ns,
        ref_sensor_ns=good.ref_sensor_ns,
        offset_at_ref_s=good.offset_at_ref_s,
        drift_ppm=1e6,
        residuals_s=good.residuals_s,
        rms_residual_s=good.rms_residual_s,
        max_abs_residual_s=good.max_abs_residual_s,
        uncertainty_s=good.uncertainty_s,
        meets_15ms_threshold=True,
        adr0041_timing_authority="host_perf_counter_ns",
    )
    with pytest.raises(hcs.ClockSyncContractError):
        forged.map_sensor_ns_to_host_offset_s(3 * _G)


def test_one_tap_fit_needs_a_positive_session_span() -> None:
    """P2-2: the default span must not silently drop the drift-growth term."""
    taps = (_tap(0, "start_tap", 20 * _G, 4 * _G),)
    with pytest.raises(hcs.ClockSyncContractError):
        hcs.fit_wrist_tap_clock_sync(taps)
    with pytest.raises(hcs.ClockSyncContractError):
        hcs.fit_wrist_tap_clock_sync(taps, session_span_s=np.float64(0.0))
    model = hcs.fit_wrist_tap_clock_sync(taps, session_span_s=np.float64(200.0))
    assert model.meets_15ms_threshold is False


def _seal(model: hcs.ClockSyncModelV1) -> hcs.HackMotionBundleManifestV1:
    return hcs.build_clock_sync_bundle_manifest(
        session_id=_SID,
        bundle_created_rx_host_ns=200 * _G,
        clock_sync=model,
        swings=(),
    )


def test_meets_flag_is_bound_to_the_sealed_threshold() -> None:
    """P0-1: flipping ``meets_15ms_threshold`` either way must not seal."""
    good = hcs.fit_wrist_tap_clock_sync(_epoch_taps())
    assert good.meets_15ms_threshold is True
    assert good.uncertainty_s is not None and good.uncertainty_s <= 0.015
    forged = dataclasses.replace(good, meets_15ms_threshold=False)
    with pytest.raises(hcs.ClockSyncContractError):
        _seal(forged)
    sealed = _seal(good)
    assert (
        hcs.verify_bundle_manifest_digest(
            dataclasses.replace(sealed, clock_sync=forged)
        )
        is False
    )


@pytest.mark.parametrize(
    "bad_threshold",
    [None, True, math.nan, math.inf, -math.inf, 0.0, -0.001, 0.016, "0.015"],
)
def test_sealed_threshold_must_be_a_finite_non_widening_number(
    bad_threshold: object,
) -> None:
    """P0-1: the sealed gate is a finite non-bool number in (0, 0.015]."""
    good = hcs.fit_wrist_tap_clock_sync(_epoch_taps())
    forged = dataclasses.replace(
        good,
        uncertainty_threshold_s=bad_threshold,  # type: ignore[arg-type]
    )
    with pytest.raises(hcs.ClockSyncContractError):
        _seal(forged)


def test_stricter_configured_threshold_still_seals() -> None:
    """A fit gated below 15 ms keeps its False flag and seals/verifies."""
    cfg = hcs.ClockSyncConfigV1(max_uncertainty_threshold_s=0.004)
    strict = hcs.fit_wrist_tap_clock_sync(_epoch_taps(), config=cfg)
    assert strict.meets_15ms_threshold is False
    assert hcs.verify_bundle_manifest_digest(_seal(strict)) is True
    forged = dataclasses.replace(strict, meets_15ms_threshold=True)
    with pytest.raises(hcs.ClockSyncContractError):
        _seal(forged)


def test_multi_tap_interior_anchor_forgery_is_rejected() -> None:
    """Review 6429414671: interior anchors must be sealed and OLS recomputed."""
    taps = (
        _tap(0, "start_tap", 10 * _G, 1 * _G),
        _tap(1, "mid_tap", 60 * _G + 40_000_000, 51 * _G),
        _tap(2, "end_tap", 110 * _G, 101 * _G),
    )
    m = hcs.fit_wrist_tap_clock_sync(taps)
    assert m.meets_15ms_threshold is False
    assert m.rms_residual_s is not None and m.rms_residual_s > 0.018
    assert hcs.verify_bundle_manifest_digest(_seal(m)) is True

    # Forge a straight line through the two endpoints with zero residuals.
    rs, rx = taps[0].tap_sensor_ns, taps[0].tap_rx_host_ns
    es, erx = taps[-1].tap_sensor_ns, taps[-1].tap_rx_host_ns
    off = (rx - rs) * 1e-9
    end_off = (erx - es) * 1e-9
    dr = ((end_off - off) / ((es - rs) * 1e-9)) * 1e6
    pj = m.prompt_jitter_s or 0.0
    sj = m.sensor_peak_jitter_s or 0.0
    forged = dataclasses.replace(
        m,
        offset_at_ref_s=off,
        drift_ppm=dr,
        residuals_s=(0.0, 0.0, 0.0),
        rms_residual_s=0.0,
        max_abs_residual_s=0.0,
        uncertainty_s=math.hypot(0.0, pj, sj),
        meets_15ms_threshold=True,
    )
    with pytest.raises(hcs.ClockSyncContractError):
        _seal(forged)
    sealed = _seal(m)
    assert (
        hcs.verify_bundle_manifest_digest(
            dataclasses.replace(sealed, clock_sync=forged)
        )
        is False
    )


def test_deeply_nested_metadata_fails_closed_without_recursion_error() -> None:
    """Review 6429414671 NB-1: deep metadata raises ManifestSanitizationError, not RecursionError."""
    node: dict[str, object] = {"leaf": "ok"}
    for _ in range(3000):
        node = {"nested": node}
    with pytest.raises(hcs.ManifestSanitizationError):
        hcs.sanitize_manifest_mapping(node)
    model = hcs.fit_wrist_tap_clock_sync(_epoch_taps())
    with pytest.raises(hcs.ManifestSanitizationError):
        hcs.build_clock_sync_bundle_manifest(
            session_id=_SID,
            bundle_created_rx_host_ns=1_700_000_200 * _G,
            clock_sync=model,
            swings=(),
            metadata=node,
        )
    sealed = hcs.build_clock_sync_bundle_manifest(
        session_id=_SID,
        bundle_created_rx_host_ns=1_700_000_200 * _G,
        clock_sync=model,
        swings=(),
    )
    assert (
        hcs.verify_bundle_manifest_digest(dataclasses.replace(sealed, metadata=node))
        is False
    )


@pytest.mark.parametrize(
    "value",
    [
        "$HOME/capture",
        "${HOME}/capture",
        "%APPDATA%\\hm\\x",
        "fe80::1ff:fe23:4567:890a",
        "host=laptop-01.local",
        "contact=alice@example.com",
    ],
)
def test_sanitizer_rejects_env_paths_eui64_hostnames_and_emails(value: str) -> None:
    """Review 6429414671 NB-2: block env-var paths, link-local IPv6, hostnames, emails."""
    with pytest.raises(hcs.ManifestSanitizationError):
        hcs.sanitize_manifest_mapping({"note": value})


@pytest.mark.parametrize("bad_pairs", [0, False, "", []])
def test_unanchored_anchor_pairs_must_be_empty_tuple(bad_pairs: object) -> None:
    """Unanchored models seal exactly ``()``, not any other falsy wrong type."""
    model = hcs.fit_wrist_tap_clock_sync(())
    forged = dataclasses.replace(model, anchor_pairs_ns=bad_pairs)  # type: ignore[arg-type]
    with pytest.raises(hcs.ClockSyncContractError):
        _seal(forged)


def test_zero_jitter_terms_are_rejected_at_fit_and_seal() -> None:
    """Review 6429414671 NB-3: zero jitter must not manufacture zero uncertainty."""
    taps = (
        _tap(0, "start_tap", 10 * _G, 1 * _G),
        _tap(1, "end_tap", 110 * _G, 101 * _G),
    )
    with pytest.raises(hcs.ClockSyncContractError):
        hcs.fit_wrist_tap_clock_sync(
            taps,
            config=hcs.ClockSyncConfigV1(prompt_jitter_s=0.0, sensor_peak_jitter_s=0.0),
        )
    good = hcs.fit_wrist_tap_clock_sync(taps)
    assert good.rms_residual_s is not None
    forged = dataclasses.replace(
        good,
        prompt_jitter_s=0.0,
        sensor_peak_jitter_s=0.0,
        uncertainty_s=math.hypot(good.rms_residual_s, 0.0, 0.0),
        meets_15ms_threshold=True,
    )
    with pytest.raises(hcs.ClockSyncContractError):
        _seal(forged)


@pytest.mark.parametrize(
    "kind",
    [
        ["start_tap"],
        {"start_tap": 1},
        bytearray(b"start_tap"),
        {"start_tap"},
        (1, 2),
        1,
        None,
        b"start_tap",
        1.0,
    ],
    ids=lambda v: type(v).__name__ if not isinstance(v, str) else v,
)
def test_fit_rejects_any_non_string_prompt_kind_with_a_contract_error(
    kind: Any,
) -> None:
    """``prompt_kind`` must never leak a TypeError out of the fitting entry point.

    ``_KINDS`` is a frozenset, so ``x in _KINDS`` raises TypeError for an
    unhashable value instead of reporting the contract violation the module
    promises for every other wrong-typed input.
    """
    with pytest.raises(hcs.ClockSyncContractError):
        hcs.fit_wrist_tap_clock_sync(
            (_tap(0, kind, 10 * _G, 1 * _G), _tap(1, "end_tap", 110 * _G, 101 * _G))
        )


def test_unhashable_prompt_kind_also_fails_closed_through_the_manifest() -> None:
    """The same wrong type must not seal a bundle manifest either."""
    bad_kind: Any = ["start_tap"]
    with pytest.raises(hcs.ClockSyncContractError):
        hcs.fit_wrist_tap_clock_sync(
            (_tap(0, bad_kind, 10 * _G, 1 * _G),), session_span_s=10.0
        )


def test_monolith_register_rows_descend_by_loc_and_match_this_modules_size() -> None:
    """The generated register must stay sorted and must not report a stale size.

    ``scripts/gen_monolith_register.py --check`` compares only the file *set*, so
    a row can keep a stale LOC (and sit out of order) while CI stays green.
    Other rows carry pre-existing drift from ``main``; only the row this change
    owns is asserted here.
    """
    root = Path(__file__).resolve().parents[3]
    text = (root / "docs/development/monolith_refactor_register.md").read_text(
        encoding="utf-8"
    )
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("|") and "`" in line:
            rows.append((int(line.split("|")[1].strip()), line.split("`")[1]))
    assert rows, "register table must list the oversized files"
    ups = [
        (rows[i - 1], rows[i])
        for i in range(1, len(rows))
        if rows[i][0] > rows[i - 1][0]
    ]
    assert not ups, (
        "monolith register is not sorted by descending LOC, so it no longer matches "
        f"a `gen_monolith_register.py --write` render: {ups}"
    )
    rel = "src/motion_capture/hackmotion_clock_sync.py"
    listed = [loc for loc, path in rows if path == rel]
    live = sum(1 for _ in (root / rel).open(encoding="utf-8"))
    assert listed == [live], (
        f"register row {listed} does not match the live {live} LOC; move the row to "
        "its descending position with the current count"
    )
