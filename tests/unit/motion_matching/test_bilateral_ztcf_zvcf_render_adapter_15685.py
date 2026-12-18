from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.motion_matching.bilateral_ztcf_zvcf_render_adapter import (
    BilateralAnchorWrenchSeries,
    BilateralRenderHygieneError,
    BilateralTipToTailRenderPayloadV1,
    BilateralWrenchClosureError,
    GlyphLengthOverflowError,
    HandWrenchSplit,
    build_bilateral_tip_to_tail_payload,
    serialize_bilateral_payload_receipt_json,
)

pytestmark = pytest.mark.unit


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
        _build(base, sf=True)  # type: ignore[arg-type]
    bad_split = replace(base.lead, anchor_pos_m=np.ones((2, 3), dtype=np.bool_))
    with pytest.raises(BilateralRenderHygieneError):
        _build(replace(base, lead=bad_split))


def test_ac05_canonical_sha256_receipt_and_headless_qt_free() -> None:
    p = _build(_make_valid_series())
    parsed = json.loads(serialize_bilateral_payload_receipt_json(p))
    body = {k: v for k, v in parsed.items() if k != "receipt_sha256"}
    raw = json.dumps(
        body, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    _chk(p.receipt_sha256 == hashlib.sha256(raw).hexdigest(), "SHA-256 mismatch")
    _chk(len(p.receipt_sha256) == 64, "SHA-256 len")
    cmd = "import sys, src.shared.python.motion_matching.bilateral_ztcf_zvcf_render_adapter; assert not any(m == 'PyQt6' or m.startswith('PyQt6.') for m in sys.modules)"
    proc = subprocess.run(
        [sys.executable, "-O", "-c", cmd], capture_output=True, text=True, check=False
    )
    _chk(proc.returncode == 0, f"PyQt6 imported: {proc.stderr}")
