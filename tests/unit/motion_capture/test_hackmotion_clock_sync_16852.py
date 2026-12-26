from __future__ import annotations

import ast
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
_SWID = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
_Tap = hcs.WristTapAnchorV1
_Cfg = hcs.ClockSyncConfigV1
_Sw = hcs.BundleSwingEntryV1
_fit = hcs.fit_wrist_tap_clock_sync
_bld = hcs.build_clock_sync_bundle_manifest
_ap = pytest.approx
_f = np.float64


def _t(i: int, k: Any, rx: int, s: int) -> hcs.WristTapAnchorV1:
    return _Tap(i, k, rx, s)


def _c(pj: float = 0.003, sj: float = 0.004, **kw: Any) -> hcs.ClockSyncConfigV1:
    return _Cfg(prompt_jitter_s=_f(pj), sensor_peak_jitter_s=_f(sj), **kw)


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
    bad_m: tuple[dict[str, object], ...] = (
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


def _two_tap_model() -> hcs.ClockSyncModelV1:
    return _fit(
        (_t(0, "start_tap", 10 * _G, 2 * _G), _t(1, "end_tap", 110 * _G, 102 * _G))
    )


def _seal(model: hcs.ClockSyncModelV1, meta: dict[str, object] | None = None) -> Any:
    return _bld(
        session_id=_SID,
        bundle_created_rx_host_ns=120 * _G,
        clock_sync=model,
        swings=(),
        metadata=meta,
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"deviceSerial": "HM12"},
        {"SerialNumber": "HM12"},
        {"device-serial": "HM12"},
        {"rawCapture": "x"},
        {"mac": "x"},
        {"BLE_MAC": "x"},
        {"note": "AA.BB.CC.DD.EE.FF"},
        {"note": "aabb.ccdd.eeff"},
        {"note": "AABBCCDDEEFF"},
        {"path": "~/capture/session1"},
        {"path": "/var/data/cap"},
        {"nested": {"inner": [{"deviceSerial": "HM12"}]}},
        {"blob": {1, 2}},
        {"Bad Key": "x"},
        {"note": "AA BB CC DD EE FF"},
        {"bluetooth_address": "AA:BB:CC:DD:EE:FF"},
        {"eui64": "00:11:22:33:44:55:66:77"},
        {"imei": "352099001234567"},
        {"note": "AA;BB;CC;DD;EE;FF"},
        {"note": "AA|BB|CC|DD|EE|FF"},
        {"note": "AA\tBB\tCC\tDD\tEE\tFF"},
        {"note": "AA~BB~CC~DD~EE~FF"},
        {"path": "C:secret.json"},
    ],
)
def test_sanitizer_fails_closed_on_variants(payload: dict[str, object]) -> None:
    with pytest.raises(hcs.ManifestSanitizationError):
        hcs.sanitize_manifest_mapping(payload)


def test_sanitizer_accepts_plain_metadata_and_uuid_values() -> None:
    hcs.sanitize_manifest_mapping({"rig": "rig_a", "n": 3, "ok": True, "id": _SID})


def test_builder_rejects_forged_clock_sync_model() -> None:
    good = _two_tap_model()
    _other_authority: dict[str, Any] = {"adr0041_timing_authority": "other"}
    forged = (
        dataclasses.replace(good, uncertainty_s=9.9, meets_15ms_threshold=True),
        dataclasses.replace(good, anchor_count=1),
        dataclasses.replace(good, **_other_authority),
        dataclasses.replace(good, residuals_s=(0.0,)),
        dataclasses.replace(good, drift_ppm=float("nan")),
        dataclasses.replace(good, sync_label="unanchored"),
    )
    for model in forged:
        with pytest.raises(hcs.ClockSyncContractError):
            _seal(model)
    assert hcs.verify_bundle_manifest_digest(_seal(good)) is True


def test_sealed_manifest_does_not_alias_caller_metadata() -> None:
    meta: dict[str, Any] = {"k": {"n": 1}, "xs": [1, 2]}
    mf = _seal(_two_tap_model(), meta)
    meta["k"]["n"] = 2
    meta["xs"].append(3)
    assert mf.metadata["k"]["n"] == 1
    assert list(mf.metadata["xs"]) == [1, 2]
    assert hcs.verify_bundle_manifest_digest(mf) is True
    with pytest.raises(TypeError):
        mf.metadata["k"]["n"] = 5


def test_builder_rejects_residual_forgery_and_inconsistent_flags() -> None:
    good = _two_tap_model()
    forged = (
        dataclasses.replace(good, max_abs_residual_s=0.5),
        dataclasses.replace(good, rms_residual_s=0.5, max_abs_residual_s=0.5),
        dataclasses.replace(good, residuals_s=(0.5, 0.0)),
        dataclasses.replace(good, uncertainty_s=True),
        dataclasses.replace(good, drift_ppm=float("inf")),
        dataclasses.replace(good, rms_residual_s=-0.1),
    )
    for model in forged:
        with pytest.raises(hcs.ClockSyncContractError):
            _seal(model)
    assert hcs.verify_bundle_manifest_digest(_seal(good)) is True


def test_verify_fails_closed_false_on_tampered_manifest() -> None:
    good = _two_tap_model()
    mf = _seal(good)
    tampered_nan = dataclasses.replace(
        mf, clock_sync=dataclasses.replace(good, uncertainty_s=float("nan"))
    )
    tampered_forged = dataclasses.replace(
        mf, clock_sync=dataclasses.replace(good, max_abs_residual_s=0.5)
    )
    assert hcs.verify_bundle_manifest_digest(tampered_nan) is False
    assert hcs.verify_bundle_manifest_digest(tampered_forged) is False


def test_fit_rejects_duplicate_taps() -> None:
    dup_index = (
        _t(0, "start_tap", 10 * _G, 2 * _G),
        _t(0, "end_tap", 110 * _G, 102 * _G),
    )
    dup_start = (
        _t(0, "start_tap", 10 * _G, 2 * _G),
        _t(1, "start_tap", 110 * _G, 102 * _G),
    )
    dup_end = (
        _t(0, "end_tap", 10 * _G, 2 * _G),
        _t(1, "end_tap", 110 * _G, 102 * _G),
    )
    for taps in (dup_index, dup_start, dup_end):
        with pytest.raises(hcs.ClockSyncContractError):
            _fit(taps)


def test_sanitizer_accepts_benign_mac_prefix_keys() -> None:
    hcs.sanitize_manifest_mapping({"machine": "rig_a", "macro_note": "ok"})


def test_huge_integer_is_a_contract_error_not_overflow() -> None:
    good = _two_tap_model()
    with pytest.raises(hcs.ClockSyncContractError):
        _fit((), session_span_s=10**400)
    with pytest.raises(hcs.ClockSyncContractError):
        _fit((_t(0, "start_tap", 10**400, _G),))
    with pytest.raises(hcs.ClockSyncContractError):
        good.map_sensor_ns_to_host_offset_s(10**400)


def test_fit_and_seal_handle_high_uptime_and_non_integer_timestamps() -> None:
    base = 10**16 + 137
    taps_hi = (
        _t(0, "start_tap", base, 2 * _G + 71),
        _t(1, "end_tap", base + 100 * _G + 2_000_123, 102 * _G + 71),
    )
    m_hi = _fit(taps_hi)
    assert hcs.verify_bundle_manifest_digest(_seal(m_hi)) is True
    for k in range(1, 8):
        taps = (
            _t(0, "start_tap", 10 * _G + k * 137, 2 * _G + k * 71),
            _t(1, "end_tap", 110 * _G + k * 1_000_003, 102 * _G + k * 999_983),
        )
        m = _fit(taps)
        assert hcs.verify_bundle_manifest_digest(_seal(m)) is True


def test_verify_rejects_forged_header_digest_metadata_and_swings() -> None:
    good = _two_tap_model()
    mf = _seal(good)
    tampered: tuple[Any, ...] = (
        dataclasses.replace(mf, schema_id="evil/v99"),
        dataclasses.replace(mf, contains_raw_capture=True),
        dataclasses.replace(mf, manifest_sha256=None),
        "not_a_manifest",
    )
    for item in tampered:
        assert hcs.verify_bundle_manifest_digest(item) is False
    bad_sw = (_Sw(_SWID, 25 * _G, 8.0, "../escape.json", 0, hcs.EMPTY_SHA256),)
    _, forged_dig = hcs._digest(_SID, 120 * _G, good, bad_sw, {"deviceSerial": "HM12"})
    forged_mf = hcs.HackMotionBundleManifestV1(
        hcs.SCHEMA_ID,
        _SID,
        120 * _G,
        False,
        good,
        bad_sw,
        {"deviceSerial": "HM12"},
        forged_dig,
    )
    assert hcs.verify_bundle_manifest_digest(forged_mf) is False


def test_builder_and_inputs_reject_bool_wrong_types_and_raw_smuggling() -> None:
    m1 = _fit((_t(0, "start_tap", 20 * _G, 4 * _G),), session_span_s=_f(60.0))
    m0 = _fit(())
    forged = (
        dataclasses.replace(m1, anchor_count=True),
        dataclasses.replace(m1, drift_ppm=25.0),
        dataclasses.replace(m0, meets_15ms_threshold=0),  # type: ignore[arg-type]
    )
    for model in forged:
        with pytest.raises(hcs.ClockSyncContractError):
            _seal(model)
    with pytest.raises(hcs.ClockSyncContractError):
        _fit((), config="bad")  # type: ignore[arg-type]
    with pytest.raises(hcs.ClockSyncContractError):
        _bld(
            session_id=_SID,
            bundle_created_rx_host_ns=120 * _G,
            clock_sync=m1,
            swings=("bad",),  # type: ignore[arg-type]
        )
    for bad_meta in (
        {"contains_raw_capture": True},
        {"imu_raw_samples": [1]},
        {"path": "C:/Users/dev/cap.json"},
        {"path": r"..\secret.txt"},
        {"path": r"sub\..\secret.txt"},
    ):
        with pytest.raises(hcs.ManifestSanitizationError):
            hcs.sanitize_manifest_mapping(bad_meta)


def test_rejects_complex_and_non_json_numpy_scalars() -> None:
    good = _two_tap_model()
    with pytest.raises(hcs.ClockSyncContractError):
        _fit((), session_span_s=np.complex128(1.0 + 2.0j))  # type: ignore[arg-type]
    for bad_val in (np.int64(8), np.float32(8.0), np.complex128(8.0 + 1.0j)):
        forged = dataclasses.replace(good, offset_at_ref_s=bad_val)  # type: ignore[arg-type]
        with pytest.raises(hcs.ClockSyncContractError):
            _seal(forged)
        forged_sw = (_Sw(_SWID, 25 * _G, bad_val, "swings/s.json", 512, "a" * 64),)  # type: ignore[arg-type]
        with pytest.raises(hcs.ClockSyncContractError):
            _bld(
                session_id=_SID,
                bundle_created_rx_host_ns=120 * _G,
                clock_sync=good,
                swings=forged_sw,
            )


def test_scaled_rms_rejects_overflow_and_underflow_forgeries() -> None:
    good = _two_tap_model()
    mf = _seal(good)
    forged_overflow = dataclasses.replace(
        good,
        residuals_s=(1e200, -1e200),
        rms_residual_s=0.0,
        max_abs_residual_s=1e200,
        uncertainty_s=0.005,
        meets_15ms_threshold=True,
    )
    forged_underflow = dataclasses.replace(
        good,
        residuals_s=(1e-200, -1e-200),
        rms_residual_s=0.0,
        max_abs_residual_s=1e-200,
        uncertainty_s=0.005,
        meets_15ms_threshold=True,
    )
    for model in (forged_overflow, forged_underflow):
        with pytest.raises(hcs.ClockSyncContractError):
            _seal(model)
        assert (
            hcs.verify_bundle_manifest_digest(dataclasses.replace(mf, clock_sync=model))
            is False
        )
    extreme = dataclasses.replace(
        good,
        residuals_s=(1e308, -1e308),
        rms_residual_s=1e308,
        max_abs_residual_s=1e308,
        uncertainty_s=1e308,
        meets_15ms_threshold=False,
    )
    assert (
        hcs.verify_bundle_manifest_digest(dataclasses.replace(mf, clock_sync=extreme))
        is False
    )
    # Scaled RMS accepts +/-1e308 without OverflowError; the anchor binding
    # (#16879 review 6424892334) then rejects it, because the reference tap's
    # own residual is 0 in the real fit.
    with pytest.raises(hcs.ClockSyncContractError, match="anchor"):
        _seal(extreme)
    for bad_map_model in (
        dataclasses.replace(good, offset_at_ref_s=True),
        dataclasses.replace(good, drift_ppm=float("nan")),
        dataclasses.replace(good, ref_sensor_ns=True),
    ):
        with pytest.raises(hcs.ClockSyncContractError):
            bad_map_model.map_sensor_ns_to_host_offset_s(15 * _G)


def test_sealed_offset_is_bound_to_its_own_anchor() -> None:
    m1 = _fit((_t(0, "start_tap", 20 * _G, 4 * _G),), session_span_s=_f(60.0))
    m2 = _two_tap_model()
    flip = -(m2.drift_ppm or 0.0)
    forged = (
        dataclasses.replace(m1, offset_at_ref_s=999.0),
        dataclasses.replace(m1, ref_sensor_ns=m1.ref_sensor_ns + 10**15),  # type: ignore[operator]
        dataclasses.replace(m2, offset_at_ref_s=(m2.offset_at_ref_s or 0.0) + 50.0),
        dataclasses.replace(
            m2, offset_at_ref_s=(m2.offset_at_ref_s or 0.0) + 50.0, drift_ppm=flip
        ),
        dataclasses.replace(m2, ref_sensor_ns=m2.ref_sensor_ns + 10**15),  # type: ignore[operator]
        dataclasses.replace(m2, ref_rx_host_ns=m2.ref_rx_host_ns + _G),  # type: ignore[operator]
    )
    for model in forged:
        with pytest.raises(hcs.ClockSyncContractError, match="anchor"):
            _seal(model)
        good_mf = _seal(m1 if model.anchor_count == 1 else m2)
        tampered = dataclasses.replace(good_mf, clock_sync=model)
        assert hcs.verify_bundle_manifest_digest(tampered) is False
    assert hcs.verify_bundle_manifest_digest(_seal(m1)) is True
    assert hcs.verify_bundle_manifest_digest(_seal(m2)) is True


@pytest.mark.parametrize(
    "value",
    [
        "notes from /home/alice/capture/s1",
        "saved to ~/hm/x",
        "dir ../up",
        "see ~alice/capture",
        "cfg=/etc/hm.json",
        "dir ..\\up",
    ],
)
def test_sanitizer_rejects_embedded_machine_local_paths(value: str) -> None:
    with pytest.raises(hcs.ManifestSanitizationError):
        hcs.sanitize_manifest_mapping({"note": value})
    with pytest.raises(hcs.ManifestSanitizationError):
        _seal(_two_tap_model(), {"note": value})


def test_sanitizer_keeps_benign_slash_text() -> None:
    for value in ("and/or", "3 / 4 swings", "v1.2..3", "rig_a"):
        hcs.sanitize_manifest_mapping({"note": value})


@pytest.mark.parametrize(
    "payload",
    [
        {"mac_id": "x"},
        {"hw_addr": "x"},
        {"ble_address": "x"},
        {"payload_rawbytes": "x"},
        {"eth_address": "x"},
        {"hardware_address": "x"},
        {"physical_address": "x"},
        {"nic_address": "x"},
        {"adapter_address": "x"},
        {"hw_id": "x"},
        {"device_id": "x"},
        {"bt_address": "x"},
        {"bluetooth_addr": "x"},
        {"wifi_address": "x"},
        {"wireless_address": "x"},
        {"ethernet_address": "x"},
        {"ethernet_addr": "x"},
        {"lan_address": "x"},
        {"wlan_address": "x"},
        {"adapter_id": "x"},
        {"nic_id": "x"},
        {"peripheral_id": "x"},
        {"device_uid": "x"},
        {"hardware_uid": "x"},
        {"usb_id": "x"},
        {"device_uuid": "x"},
        {"hardware_uuid": "x"},
        {"bt_uuid": "x"},
        {"usb_uuid": "x"},
        {"hw_uuid": "x"},
        {"hwuuid": "x"},
        {"deviceuuid": "x"},
        {"factory_uuid": "x"},
        {"ieee_uuid": "x"},
        {"nic_uuid": "x"},
        {"mac_uuid": "x"},
        {"device_sn": "x"},
        {"hw_sn": "x"},
        {"unit_sn": "x"},
        {"model_sn": "x"},
        {"ser_no": "x"},
        {"sn": "x"},
        {"android_id": "x"},
        {"advertising_id": "x"},
        {"idfa": "x"},
        {"subscriber_imsi": "x"},
        {"iccid": "x"},
        {"meid": "x"},
        {"msn": "x"},
        {"esn": "x"},
    ],
)
def test_sanitizer_rejects_identifier_key_synonyms(payload: dict[str, str]) -> None:
    with pytest.raises(hcs.ManifestSanitizationError):
        hcs.sanitize_manifest_mapping(payload)


def test_builder_rejects_understated_uncertainty() -> None:
    good = _two_tap_model()
    assert good.uncertainty_s is not None and good.uncertainty_s > 1e-3
    forged = dataclasses.replace(good, uncertainty_s=1e-12, meets_15ms_threshold=True)
    with pytest.raises(hcs.ClockSyncContractError, match="uncertainty"):
        _seal(forged)
    sealed = _seal(good)
    assert (
        hcs.verify_bundle_manifest_digest(
            dataclasses.replace(sealed, clock_sync=forged)
        )
        is False
    )


def test_builder_rejects_forged_jitter_terms() -> None:
    good = _two_tap_model()
    forged = dataclasses.replace(good, prompt_jitter_s=0.0, sensor_peak_jitter_s=0.0)
    with pytest.raises(hcs.ClockSyncContractError, match="uncertainty"):
        _seal(forged)


@pytest.mark.parametrize(
    "value",
    [
        "path=[/home/alice/x]",
        "path={/home/alice/x}",
        "a|/home/alice/x",
        "x>/home/alice",
        "note:../up",
        "dir [../up]",
        "AA_BB_CC_DD_EE_FF",
        "AA/BB/CC/DD/EE/FF",
        "AA,BB,CC,DD,EE,FF",
    ],
)
def test_sanitizer_rejects_embedded_paths_and_mac_separator_variants(
    value: str,
) -> None:
    with pytest.raises(hcs.ManifestSanitizationError):
        hcs.sanitize_manifest_mapping({"note": value})


def test_builder_rejects_forged_drift_not_bound_to_end_anchor() -> None:
    good = _fit(
        (
            _t(0, "start_tap", 10 * _G, 2 * _G),
            _t(1, "end_tap", 110 * _G + 2_000_000, 102 * _G),
        ),
        config=_c(0.003, 0.004),
    )
    assert good.drift_ppm is not None
    forged = (
        dataclasses.replace(good, drift_ppm=-good.drift_ppm),
        dataclasses.replace(good, drift_ppm=good.drift_ppm * 10.0),
        dataclasses.replace(good, drift_ppm=0.0),
        dataclasses.replace(good, drift_ppm=float("inf")),
        dataclasses.replace(good, end_sensor_ns=None),
        dataclasses.replace(
            good,
            end_sensor_ns=(good.end_sensor_ns or 0) + 1_000_000,
        ),
    )
    for model in forged:
        with pytest.raises(hcs.ClockSyncContractError):
            _seal(model)
    sealed = _seal(good)
    assert (
        hcs.verify_bundle_manifest_digest(
            dataclasses.replace(sealed, clock_sync=forged[0])
        )
        is False
    )


def _one_tap_model(span_s: float) -> hcs.ClockSyncModelV1:
    return _fit(
        (_t(0, "start_tap", 20 * _G, 4 * _G),),
        session_span_s=span_s,
        config=_c(0.003, 0.004, assumed_unanchored_drift_ppm=_f(100.0)),
    )


def test_builder_rejects_forged_zero_drift_growth_on_one_tap_seal() -> None:
    # A 1-tap fit has no second anchor, so its uncertainty must keep carrying
    # the uncompensated drift-growth term; dropping it manufactures a 15 ms
    # pass out of a session that honestly fails the gate.
    honest = _one_tap_model(200.0)
    assert honest.drift_growth_s == _ap(0.02, rel=1e-12)
    assert honest.uncertainty_s == _ap(math.hypot(0.003, 0.004, 0.02), rel=1e-12)
    assert honest.meets_15ms_threshold is False
    forged = dataclasses.replace(
        honest,
        drift_growth_s=0.0,
        uncertainty_s=math.hypot(0.003, 0.004, 0.0),
        meets_15ms_threshold=True,
    )
    with pytest.raises(hcs.ClockSyncContractError, match="drift_growth_s"):
        _seal(forged)
    sealed = _seal(honest)
    assert (
        hcs.verify_bundle_manifest_digest(
            dataclasses.replace(sealed, clock_sync=forged)
        )
        is False
    )
    assert _seal(_one_tap_model(60.0)).clock_sync.drift_growth_s > 0.0


@pytest.mark.parametrize(
    "value",
    [
        0.0,
        -0.0,
        -1.0,
        float("nan"),
        float("inf"),
        True,
        np.bool_(True),
        "0.0",
        np.float64(0.0),
    ],
)
def test_builder_rejects_non_positive_sealed_drift_growth(value: Any) -> None:
    honest = _one_tap_model(60.0)
    dg = honest.drift_growth_s
    assert honest.meets_15ms_threshold is True
    assert dg is not None and dg > 0.0
    forged = dataclasses.replace(honest, drift_growth_s=value)
    with pytest.raises(hcs.ClockSyncContractError):
        _seal(forged)
    sealed = _seal(honest)
    assert (
        hcs.verify_bundle_manifest_digest(
            dataclasses.replace(sealed, clock_sync=forged)
        )
        is False
    )


def test_fit_rejects_non_positive_assumed_unanchored_drift() -> None:
    bad_ud = (0.0, -1.0, float("nan"), float("inf"), True, np.bool_(True), "100.0")
    for value in bad_ud:
        with pytest.raises(hcs.ClockSyncContractError):
            _fit(
                (_t(0, "start_tap", 20 * _G, 4 * _G),),
                session_span_s=60.0,
                config=_c(0.003, 0.004, assumed_unanchored_drift_ppm=value),
            )
