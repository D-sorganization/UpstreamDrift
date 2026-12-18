from __future__ import annotations

import ast
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.motion_capture import hackmotion_clock_sync as hcs

pytestmark = pytest.mark.unit
_G = 1_000_000_000
_SID = "550e8400-e29b-41d4-a716-446655440000"
_SWID = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
_Tap = hcs.WristTapAnchorV1
_Cfg = hcs.ClockSyncConfigV1
_Sw = hcs.BundleSwingEntryV1
_fit = hcs.fit_wrist_tap_clock_sync
_bld = hcs.build_clock_sync_bundle_manifest
_ap = pytest.approx
_f = np.float64


def _t(i: int, k: str, rx: int, s: int) -> hcs.WristTapAnchorV1:
    return _Tap(i, k, rx, s)  # type: ignore[arg-type]


def _c(pj: float = 0.003, sj: float = 0.004, **kw: object) -> hcs.ClockSyncConfigV1:
    return _Cfg(prompt_jitter_s=_f(pj), sensor_peak_jitter_s=_f(sj), **kw)  # type: ignore[arg-type]


def test_tv01_2tap_exact_linear_fit_meets_15ms_threshold() -> None:
    taps = (
        _t(0, "start_tap", 10 * _G, 2 * _G),
        _t(1, "end_tap", 110 * _G + 2_000_000, 102 * _G),
    )
    m = _fit(taps, config=_c(0.003, 0.004))
    assert m.sync_label == "anchored_2tap"
    assert m.offset_at_ref_s == _ap(8.0, abs=1e-12)
    assert m.drift_ppm == _ap(20.0, abs=1e-9)
    assert m.max_abs_residual_s == _ap(0.0, abs=1e-12)
    assert m.uncertainty_s == _ap(0.005, abs=1e-12)
    assert m.meets_15ms_threshold is True
    assert m.adr0041_timing_authority == "host_perf_counter_ns"


def test_tv02_3tap_residuals_exceeding_15ms_flags_false() -> None:
    t1 = _t(1, "mid_tap", 55 * _G + 24_000_000, 51 * _G)
    taps = (_t(0, "start_tap", 5 * _G, _G), t1, _t(2, "end_tap", 105 * _G, 101 * _G))
    m1 = _fit(taps, config=_c(0.004, 0.003))
    assert m1.residuals_s == _ap((-0.008, 0.016, -0.008), abs=1e-12)
    assert m1.rms_residual_s == _ap(math.sqrt(384e-6 / 3.0), abs=1e-12)
    assert m1.uncertainty_s == _ap(math.sqrt(128e-6 + 25e-6), abs=1e-12)
    assert m1.meets_15ms_threshold is True
    m2 = _fit(taps, config=_c(0.012, 0.003))
    assert m2.uncertainty_s == _ap(math.sqrt(128e-6 + 153e-6), abs=1e-12)
    assert m2.meets_15ms_threshold is False


def test_tv03_1tap_offset_only_and_0tap_unanchored_modes() -> None:
    tap = (_t(0, "start_tap", 20 * _G, 4 * _G),)
    cfg = _c(0.003, 0.004, assumed_unanchored_drift_ppm=_f(100.0))
    m60 = _fit(tap, session_span_s=_f(60.0), config=cfg)
    assert m60.sync_label == "anchored_1tap_offset_only" and m60.drift_ppm == 0.0
    assert m60.residuals_s == (0.0,) and m60.meets_15ms_threshold is True
    assert m60.uncertainty_s == _ap(math.sqrt(25e-6 + 36e-6), abs=1e-12)
    m200 = _fit(tap, session_span_s=_f(200.0), config=cfg)
    assert m200.uncertainty_s == _ap(math.sqrt(25e-6 + 400e-6), abs=1e-12)
    assert m200.meets_15ms_threshold is False
    m0 = _fit((), config=cfg)
    assert m0.sync_label == "unanchored" and m0.offset_at_ref_s is None
    assert m0.drift_ppm is None and m0.uncertainty_s is None
    assert m0.meets_15ms_threshold is False


def test_tv04_rejects_bool_float_ns_non_monotonic_and_runaway_drift() -> None:
    t0 = _t(0, "start_tap", 10 * _G, _G)
    ts = _t(1, "end_tap", 11 * _G, 2 * _G)
    td = _t(1, "end_tap", 20 * _G + 8_000_000, 11 * _G)
    bad = [
        ((_t(0, "start_tap", True, _G),), _Cfg()),
        ((_t(0, "start_tap", 1e10, _G),), _Cfg()),  # type: ignore[arg-type]
        ((_t(0, "start_tap", 10 * _G, 0),), _Cfg()),
        ((), _Cfg(prompt_jitter_s=np.bool_(False))),  # type: ignore[arg-type]
        ((), _Cfg(prompt_jitter_s=np.nan)),
        ((), _Cfg(max_uncertainty_threshold_s=0.020)),
        ((t0, ts), _Cfg()),
        ((t0, td), _Cfg()),
    ]
    for taps, cfg in bad:
        with pytest.raises(hcs.ClockSyncContractError):
            _fit(taps, config=cfg)


def test_tv05_bundle_manifest_sanitizes_mac_serial_bytes_and_paths() -> None:
    t0 = _t(0, "start_tap", 10 * _G, 2 * _G)
    t1 = _t(1, "end_tap", 110 * _G + 2_000_000, 102 * _G)
    m = _fit((t0, t1))

    def _b(
        sws: tuple[_Sw, ...], meta: dict[str, object] | None = None
    ) -> hcs.HackMotionBundleManifestV1:
        return _bld(
            session_id=_SID,
            bundle_created_rx_host_ns=120 * _G,
            clock_sync=m,
            swings=sws,
            metadata=meta,
        )

    off = m.map_sensor_ns_to_host_offset_s(15 * _G)
    sw = _Sw(_SWID, 25 * _G, off, "swings/s.json", 512, "a" * 64)
    mf = _b((sw,), {"rig": "rig_a"})
    assert mf.schema_id == hcs.SCHEMA_ID and len(mf.manifest_sha256) == 64
    assert hcs.verify_bundle_manifest_digest(mf) is True
    assert mf.clock_sync.adr0041_timing_authority == "host_perf_counter_ns"
    assert mf.contains_raw_capture is False
    bad_m = (
        {"note": "AA:BB:CC:DD:EE:FF"},
        {"device_serial": "HM12"},
        {"blob": b"\x89PNG"},
        {"path": "/Users/dev/cap.c3d"},
    )
    for bm in bad_m:
        with pytest.raises(hcs.ManifestSanitizationError):
            _b((sw,), bm)
    for sz, sh in ((0, "a" * 64), (512, hcs.EMPTY_SHA256)):
        with pytest.raises(hcs.ClockSyncContractError):
            _b((_Sw(_SWID, 25 * _G, 8.0, "swings/s.json", sz, sh),))


def test_tv06_ast_zero_hacking_motion_imports_and_no_p1_coupling() -> None:
    src = (
        Path(__file__).resolve().parents[3]
        / "src/motion_capture/hackmotion_clock_sync.py"
    )
    for node in ast.walk(ast.parse(src.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for a in node.names:
                assert (
                    "hacking_motion" not in a.name
                    and "hackmotion_p1_sync" not in a.name
                )
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert (
                "hacking_motion" not in node.module
                and "hackmotion_p1_sync" not in node.module
            )


def _m2() -> hcs.ClockSyncModelV1:
    t1 = _t(1, "end_tap", 110 * _G + 2_000_000, 102 * _G)
    return _fit((_t(0, "start_tap", 10 * _G, 2 * _G), t1))


def _bm(
    cs: hcs.ClockSyncModelV1, meta: object = None
) -> hcs.HackMotionBundleManifestV1:
    sw = _Sw(_SWID, 25 * _G, 8.0, "swings/s.json", 512, "a" * 64)
    kw: dict[str, object] = {"clock_sync": cs, "swings": (sw,), "metadata": meta}
    return _bld(session_id=_SID, bundle_created_rx_host_ns=120 * _G, **kw)  # type: ignore[arg-type]


def test_tv07_sanitizer_is_case_separator_and_pattern_insensitive() -> None:
    bad_m = (
        {"deviceSerial": "HM12"},
        {"SerialNumber": "HM12"},
        {"device-serial": "HM12"},
        {"rawCapture": "x"},
        {"BLE.MAC": "x"},
        {"note": "AA.BB.CC.DD.EE.FF"},
        {"note": "aabb.ccdd.eeff"},
        {"note": "~/capture/session1"},
        {"nested": [{"Bd_Addr": "x"}]},
    )
    for bm in bad_m:
        with pytest.raises(hcs.ManifestSanitizationError):
            _bm(_m2(), bm)
    assert hcs.verify_bundle_manifest_digest(_bm(_m2(), {"machine": "rig_a"}))


def test_tv08_builder_rejects_forged_clock_sync_models() -> None:
    m = _m2()
    forged = (
        replace(m, uncertainty_s=9.9),
        replace(m, anchor_count=5),
        replace(m, sync_label="unanchored"),
        replace(m, rms_residual_s=float("nan")),
        replace(m, max_abs_residual_s=0.5),
        replace(m, adr0041_timing_authority="sensor"),  # type: ignore[arg-type]
    )
    for fm in forged:
        with pytest.raises(hcs.ClockSyncContractError):
            _bm(fm)
    assert hcs.verify_bundle_manifest_digest(_bm(_fit(())))


def test_tv09_sealed_metadata_is_deep_frozen_and_verifier_fails_closed() -> None:
    meta: dict[str, object] = {"rig": {"name": "a", "tags": ["x"]}}
    mf = _bm(_m2(), meta)
    meta["rig"]["name"] = "b"  # type: ignore[index]
    meta["rig"]["tags"].append("y")  # type: ignore[index]
    assert mf.metadata["rig"]["name"] == "a"  # type: ignore[index]
    assert hcs.verify_bundle_manifest_digest(mf) is True
    with pytest.raises(TypeError):
        mf.metadata["rig"]["name"] = "c"  # type: ignore[index]
    nan_cs = replace(mf.clock_sync, uncertainty_s=float("nan"))
    assert hcs.verify_bundle_manifest_digest(replace(mf, clock_sync=nan_cs)) is False


def test_tv10_fitter_rejects_duplicate_tap_index_and_prompt_kind() -> None:
    t0 = _t(0, "start_tap", 10 * _G, 2 * _G)
    for t1 in (
        _t(0, "end_tap", 110 * _G, 102 * _G),
        _t(1, "start_tap", 110 * _G, 102 * _G),
    ):
        with pytest.raises(hcs.ClockSyncContractError):
            _fit((t0, t1))
