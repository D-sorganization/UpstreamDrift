from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from src.shared.python.contracts import ContractViolationError
from src.shared.python.motion_matching.bilateral_ztcf_zvcf_render_adapter import (
    MAX_ARROW_GLYPH_LENGTH_M,
    BilateralAnchorWrenchSeries,
    BilateralRenderContractError,
    BilateralRenderHygieneError,
    BilateralTipToTailRenderPayloadV1,
    BilateralWrenchClosureError,
    GlyphLengthOverflowError,
    HandWrenchSplit,
    build_bilateral_tip_to_tail_payload,
    serialize_bilateral_payload_receipt_json,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
_ADAPTER = "src.shared.python.motion_matching.bilateral_ztcf_zvcf_render_adapter"
# Exits 1 if any PyQt6 module is loaded, 2 if a contract guard is skipped; it
# never relies on `assert`, so it stays meaningful in the `-O` child below.
_QT_PROBE = (
    "import sys\n"
    f"import {_ADAPTER} as ad\n"
    "if any(m == 'PyQt6' or m.startswith('PyQt6.') for m in sys.modules):\n"
    "    sys.exit(1)\n"
    "try:\n"
    "    ad._req_f64_scalar(True, 'probe')\n"
    "except ad.BilateralRenderHygieneError:\n"
    "    sys.exit(0)\n"
    "sys.exit(2)\n"
)


def _run_qt_probe(preamble: str = "") -> int:
    """Run the probe in a `python -O` child pinned to the repo root."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(REPO_ROOT), env.get("PYTHONPATH", "")) if p
    )
    proc = subprocess.run(
        [sys.executable, "-O", "-c", preamble + _QT_PROBE],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO_ROOT,
        env=env,
    )
    return proc.returncode


def _a(rows: list[list[float]] | list[float]) -> np.ndarray:
    return np.array(rows, dtype=np.float64)


def _sp(
    o: np.ndarray, fz: np.ndarray, fv: np.ndarray, mz: np.ndarray, mv: np.ndarray
) -> HandWrenchSplit:
    return HandWrenchSplit(o, fz, fv, fz + fv, mz, mv, mz + mv)


def _chk(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _build(
    s: BilateralAnchorWrenchSeries, sf: float = 0.01, sm: float = 0.05
) -> BilateralTipToTailRenderPayloadV1:
    return build_bilateral_tip_to_tail_payload(
        s, force_scale_m_per_n=sf, moment_scale_m_per_nm=sm
    )


def _make_valid_series() -> BilateralAnchorWrenchSeries:
    lo = _a([[-0.05, 0.0, 0.90], [-0.04, 0.02, 0.85]])
    to = _a([[0.05, 0.0, 0.90], [0.04, -0.02, 0.85]])
    co = _a([[0.0, 0.0, 0.90], [0.0, 0.0, 0.85]])
    flz = _a([[10.0, -4.0, 20.0], [12.0, -2.0, 18.0]])
    flv = _a([[0.0, 0.0, 0.0], [30.0, 10.0, 25.0]])
    mlz = _a([[0.5, -0.2, 0.1], [0.6, -0.1, 0.2]])
    mlv = _a([[0.0, 0.0, 0.0], [1.2, 0.8, -0.4]])
    frz = _a([[8.0, 4.0, 15.0], [14.0, 2.0, 16.0]])
    frv = _a([[0.0, 0.0, 0.0], [28.0, -6.0, 22.0]])
    mrz = _a([[-0.3, 0.4, -0.1], [-0.2, 0.3, 0.1]])
    mrv = _a([[0.0, 0.0, 0.0], [1.0, -0.5, 0.6]])
    rl, rr = lo - co, to - co
    mcz = mlz + mrz + np.cross(rl, flz) + np.cross(rr, frz)
    mcv = mlv + mrv + np.cross(rl, flv) + np.cross(rr, frv)
    return BilateralAnchorWrenchSeries(
        timestamps_s=_a([0.0, 0.01]),
        lead=_sp(lo, flz, flv, mlz, mlv),
        trail=_sp(to, frz, frv, mrz, mrv),
        club=_sp(co, flz + frz, flv + frv, mcz, mcv),
        zero_torque_mask=np.array([True, False], dtype=np.bool_),
        regularisation_grip=1.0e-4,
        shaft_source="response",
    )


def test_ac01_ac03_bilateral_closure_and_tip_to_tail_geometry() -> None:
    series = _make_valid_series()
    snap = series.lead.f_total_n.copy()
    p = _build(series)
    _chk(p.schema_version == "bilateral-ztcf-zvcf-render/1", "schema_version")
    for a in (p.lead_arrows, p.trail_arrows, p.club_arrows):
        pairs = (
            (a.f_zvcf_tail_m, a.f_ztcf_tip_m),
            (a.f_zvcf_tip_m, a.f_total_tip_m),
            (a.m_zvcf_tail_m, a.m_ztcf_tip_m),
            (a.m_zvcf_tip_m, a.m_total_tip_m),
        )
        for tail, tip in pairs:
            _chk(bool(np.allclose(tail, tip, atol=1e-12)), "tip-to-tail > 1e-12")
    _chk(0.0 < p.max_glyph_length_m <= 3.0, "max_glyph_length_m")
    _chk(bool(np.array_equal(series.lead.f_total_n, snap)), "mutated")


def test_ac04_adr0054_internal_grip_nullspace_invariance() -> None:
    base = _make_valid_series()
    axis = base.trail.anchor_pos_m - base.lead.anchor_pos_m
    sqv = _a([[0.0], [-25.0]]) * (axis / np.linalg.norm(axis, axis=1, keepdims=True))
    ld = replace(
        base.lead,
        f_zvcf_n=base.lead.f_zvcf_n + sqv,
        f_total_n=base.lead.f_total_n + sqv,
    )
    tr = replace(
        base.trail,
        f_zvcf_n=base.trail.f_zvcf_n - sqv,
        f_total_n=base.trail.f_total_n - sqv,
    )
    pb, ps = (
        _build(base, 0.005, 0.02),
        _build(replace(base, lead=ld, trail=tr), 0.005, 0.02),
    )
    same = np.allclose(
        pb.club_arrows.f_total_tip_m, ps.club_arrows.f_total_tip_m, atol=1e-12
    )
    _chk(bool(same), "Club glyph shifted")
    _chk(
        ps.internal_grip_squeeze_max_n > pb.internal_grip_squeeze_max_n + 24.0,
        "squeeze",
    )
    _chk(ps.replay_mode == "feedback_tracked_dynamics", "replay_mode")
    _chk("ADR-0054" in ps.null_space_note, "ADR-0054")


def test_ac02_ac03_fail_closed_loop_mismatch_and_glyph_overflow() -> None:
    base = _make_valid_series()
    bad_f = base.club.f_total_n.copy()
    bad_f[1, 2] += 1.0e-4
    broken = replace(base, club=replace(base.club, f_total_n=bad_f))
    with pytest.raises(BilateralWrenchClosureError):
        _build(broken)
    with pytest.raises(GlyphLengthOverflowError):
        _build(base, sf=0.05)


def test_ac05_pre_coercion_hygiene_and_zero_torque_leak() -> None:
    base = _make_valid_series()
    with pytest.raises(BilateralRenderHygieneError):
        _build(base, sf=cast(Any, True))
    bad_split = replace(base.lead, anchor_pos_m=np.ones((2, 3), dtype=np.bool_))
    with pytest.raises(BilateralRenderHygieneError):
        _build(replace(base, lead=bad_split))


def test_ac05_ragged_and_oversized_inputs_fail_closed() -> None:
    base = _make_valid_series()
    ragged = cast(Any, [[1.0, 2.0, 3.0], [4.0]])
    with pytest.raises(BilateralRenderHygieneError):
        _build(replace(base, lead=replace(base.lead, f_ztcf_n=ragged)))
    with pytest.raises(BilateralRenderHygieneError):
        _build(replace(base, timestamps_s=ragged))
    huge = cast(Any, [10**400, 0.01])
    with pytest.raises(BilateralRenderHygieneError):
        _build(replace(base, timestamps_s=huge))


def test_ac05_canonical_sha256_receipt_and_headless_qt_free() -> None:
    p = _build(_make_valid_series())
    parsed = json.loads(serialize_bilateral_payload_receipt_json(p))
    body = {k: v for k, v in parsed.items() if k != "receipt_sha256"}
    raw = json.dumps(
        body, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    _chk(p.receipt_sha256 == hashlib.sha256(raw).hexdigest(), "SHA-256 mismatch")
    _chk(len(p.receipt_sha256) == 64, "SHA-256 len")
    _chk(_run_qt_probe() == 0, "PyQt6 imported or contract skipped under -O")
    fake_qt = "import sys, types\nsys.modules['PyQt6'] = types.ModuleType('PyQt6')\n"
    _chk(_run_qt_probe(fake_qt) == 1, "Qt probe must fail when PyQt6 is loaded")


def _bump(sp: HandWrenchSplit, ch: str, row: int, delta: float) -> HandWrenchSplit:
    """Add ``delta`` to the ZVCF and total ``ch`` wrench at ``row`` (superposition holds)."""
    zv, tot = (
        f"{ch}_zvcf_{'n' if ch == 'f' else 'nm'}",
        f"{ch}_total_{'n' if ch == 'f' else 'nm'}",
    )
    a, b = getattr(sp, zv).copy(), getattr(sp, tot).copy()
    a[row, 0] += delta
    b[row, 0] += delta
    return replace(sp, **{zv: a, tot: b})


@pytest.mark.parametrize("ch", ["f", "m"])
def test_ac02_loop_break_isolated_per_force_and_moment_leg(ch: str) -> None:
    base = _make_valid_series()
    with pytest.raises(BilateralWrenchClosureError, match="loop"):
        _build(replace(base, club=_bump(base.club, ch, 1, 1.0e-4)))


@pytest.mark.parametrize("ch", ["f", "m"])
def test_ac02_superposition_break_isolated_from_club_loop(ch: str) -> None:
    base = _make_valid_series()
    if ch == "f":
        delta = 1.0e-3 * (base.lead.anchor_pos_m[1] - base.trail.anchor_pos_m[1])
        lf, tf = base.lead.f_total_n.copy(), base.trail.f_total_n.copy()
        lf[1] += delta
        tf[1] -= delta
        ld = replace(base.lead, f_total_n=lf)
        tr = replace(base.trail, f_total_n=tf)
    else:
        lm, tm = base.lead.m_total_nm.copy(), base.trail.m_total_nm.copy()
        lm[1, 0] += 1.0e-4
        tm[1, 0] -= 1.0e-4
        ld = replace(base.lead, m_total_nm=lm)
        tr = replace(base.trail, m_total_nm=tm)
    with pytest.raises(BilateralWrenchClosureError, match="super"):
        _build(replace(base, lead=ld, trail=tr))


@pytest.mark.parametrize("ch", ["f", "m"])
def test_ac03_zvcf_on_zero_torque_frame_is_a_leak(ch: str) -> None:
    base = _make_valid_series()
    with pytest.raises(BilateralWrenchClosureError, match="zt leak"):
        _build(replace(base, lead=_bump(base.lead, ch, 0, 1.0e-6)))


def _hygiene_cases() -> list[tuple[str, BilateralAnchorWrenchSeries, dict[str, Any]]]:
    b = _make_valid_series()
    nan = b.lead.f_ztcf_n.copy()
    nan[1, 1] = np.nan
    return [
        ("non-finite", replace(b, lead=replace(b.lead, f_ztcf_n=nan)), {}),
        ("shape", replace(b, lead=replace(b.lead, anchor_pos_m=np.zeros((2, 2)))), {}),
        ("not increasing", replace(b, timestamps_s=_a([0.01, 0.0])), {}),
        ("frame_id", replace(b, frame_id="y_up_rh"), {}),
        ("units", replace(b, units="mm"), {}),
        ("shaft_source", replace(b, shaft_source="bogus"), {}),
        ("mask dtype", replace(b, zero_torque_mask=np.array([1, 0])), {}),
        ("mask shape", replace(b, zero_torque_mask=np.ones(3, dtype=np.bool_)), {}),
        ("regularisation", replace(b, regularisation_grip=-1.0), {}),
        ("zero scale", b, {"sf": 0.0}),
        ("negative scale", b, {"sm": -0.05}),
        ("vector scale", b, {"sf": cast(Any, np.array([0.01]))}),
    ]


@pytest.mark.parametrize(
    ("label", "series", "kw"), _hygiene_cases(), ids=[c[0] for c in _hygiene_cases()]
)
def test_ac05_each_hygiene_guard_fails_closed(
    label: str, series: BilateralAnchorWrenchSeries, kw: dict[str, Any]
) -> None:
    with pytest.raises(BilateralRenderHygieneError) as exc:
        _build(series, **kw)
    _chk(
        isinstance(exc.value, ContractViolationError), f"{label}: not a contract error"
    )


def test_ac03_payload_arrays_are_read_only() -> None:
    p = _build(_make_valid_series())
    for arr in (p.lead_arrows.origin_m, p.club_arrows.m_total_tip_m):
        with pytest.raises(ValueError):
            arr[0, 0] = 1.0


def test_glyph_ceiling_cannot_be_widened_and_applied_limit_is_bound() -> None:
    series = _make_valid_series()
    with pytest.raises(BilateralRenderContractError, match="widen"):
        build_bilateral_tip_to_tail_payload(
            series,
            force_scale_m_per_n=0.01,
            moment_scale_m_per_nm=0.05,
            max_glyph_length_m=MAX_ARROW_GLYPH_LENGTH_M + 1.0e-9,
        )
    p = _build(series)
    _chk(p.glyph_length_limit_m == MAX_ARROW_GLYPH_LENGTH_M, "default limit bound")
    tight = build_bilateral_tip_to_tail_payload(
        series,
        force_scale_m_per_n=0.01,
        moment_scale_m_per_nm=0.05,
        max_glyph_length_m=2.0,
    )
    _chk(tight.glyph_length_limit_m == 2.0, "applied limit bound")
    _chk(tight.max_glyph_length_m <= 2.0, "observed peak within applied limit")
    _chk(tight.receipt_sha256 != p.receipt_sha256, "limit must change the receipt")
    body = json.loads(serialize_bilateral_payload_receipt_json(tight))
    _chk(body["glyph_length_limit_m"] == 2.0, "limit serialised")
