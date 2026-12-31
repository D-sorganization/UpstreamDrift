from __future__ import annotations

import ast
import pathlib
import re
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching.measured_grf_injection import (
    ForcePlateCalibration,
    GRFExtrapolationError,
    GRFInjectionError,
    GRFInjectionRequest,
    GRFInjectionResult,
    GRFPayloadError,
    GRFSource,
    GRFSourceConflictError,
    MeasuredForcePlateStream,
    inject_grf_wrench,
    transform_plate_wrench_to_world,
    verify_grf_provenance,
)

pytestmark = pytest.mark.unit
_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC_PATH = _ROOT / "src/shared/python/motion_matching/measured_grf_injection.py"
_RZ90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def _chk(cls: type[GRFInjectionError], code: str, **kw: Any) -> None:
    with pytest.raises(cls) as exc:
        inject_grf_wrench(GRFInjectionRequest(**kw))
    assert exc.value.code == code


def _mchk(cls: type[GRFInjectionError], code: str, *ps: Any, t: Any = 0.5) -> None:
    _chk(cls, code, grf_source=GRFSource.MEASURED, query_time_s=t, measured_plates=ps)


def _plate(
    pid: str = "plate_lead",
    role: Any = "lead",
    r: np.ndarray | None = None,
    t: np.ndarray | None = None,
    ts: np.ndarray | None = None,
    meta: dict[str, Any] | None = None,
) -> MeasuredForcePlateStream:
    t0 = np.array([1.0, 2.0, 0.0]) if t is None else t
    cal = ForcePlateCalibration(pid, role, _RZ90 if r is None else r, t0)
    f = np.array([[10.0, 0.0, 400.0], [20.0, 0.0, 600.0], [30.0, 0.0, 800.0]])
    m = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 4.0], [0.0, 0.0, 6.0]])
    c = np.array([[0.1, 0.0, 0.0], [0.2, 0.0, 0.0], [0.3, 0.0, 0.0]])
    ta = np.array([0.0, 0.5, 1.0]) if ts is None else ts
    return MeasuredForcePlateStream(cal, ta, f, m, c, {} if meta is None else meta)


def test_default_hunt_crossley_legacy_parity() -> None:
    hc = np.array([15.0, -5.0, 750.0, 1.2, -0.8, 3.5])
    req = GRFInjectionRequest(query_time_s=0.25, hunt_crossley_wrench_6d=hc)
    res = inject_grf_wrench(req)
    assert res.grf_source is GRFSource.HUNT_CROSSLEY
    assert res.suppress_hunt_crossley is False
    np.testing.assert_allclose(res.kkt_rhs_wrench_6d, hc, atol=0.0, rtol=0.0)
    assert res.kkt_rhs_wrench_6d.flags.writeable is False
    assert re.fullmatch(r"[0-9a-f]{64}", res.provenance_sha256)
    assert res.metadata["grf_source"] == "hunt_crossley"
    assert verify_grf_provenance(res) is True


def test_se3_wrench_transform_and_dual_plate_injection() -> None:
    lead = _plate("fp_1", "lead")
    trail = _plate("fp_2", "trail", r=np.eye(3), t=np.array([0.0, -0.5, 0.0]))
    p_ref = np.array([0.5, 0.5, 0.0])
    w_l = transform_plate_wrench_to_world(
        np.array([15.0, 0.0, 500.0]),
        np.array([0.0, 0.0, 3.0]),
        np.array([0.15, 0.0, 0.0]),
        lead.calibration,
        p_ref,
    )
    f_e = np.array([0.0, 15.0, 500.0])
    m_e = np.array([0.0, 0.0, 3.0]) + np.cross(np.array([1.0, 2.15, 0.0]) - p_ref, f_e)
    np.testing.assert_allclose(w_l[:3], f_e, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(w_l[3:], m_e, rtol=1e-12, atol=1e-12)
    req = GRFInjectionRequest(GRFSource.MEASURED, 0.25, p_ref, (lead, trail))
    res = inject_grf_wrench(req)
    assert res.suppress_hunt_crossley is True
    assert set(res.per_foot_wrenches_6d) == {"lead", "trail"}
    w_sum = res.per_foot_wrenches_6d["lead"] + res.per_foot_wrenches_6d["trail"]
    np.testing.assert_allclose(res.kkt_rhs_wrench_6d, w_sum, rtol=1e-12, atol=1e-12)
    assert res.metadata["provenance_sha256"] == res.provenance_sha256
    assert verify_grf_provenance(res) is True
    forged = GRFInjectionResult(
        res.grf_source,
        True,
        res.kkt_rhs_wrench_6d + 1.0,
        res.per_foot_wrenches_6d,
        res.provenance_sha256,
        res.metadata,
    )
    assert verify_grf_provenance(forged) is False
    lead_only = {"lead": res.per_foot_wrenches_6d["lead"]}
    assert verify_grf_provenance(replace(res, per_foot_wrenches_6d=lead_only)) is False
    scaled = {k: v * 1.001 for k, v in res.per_foot_wrenches_6d.items()}
    assert verify_grf_provenance(replace(res, per_foot_wrenches_6d=scaled)) is False


def test_exclusive_enum_mixed_sources_and_zero_fallback() -> None:
    p, m, z6, o6 = _plate(), GRFSource.MEASURED, np.zeros(6), np.ones(6)
    c, code = GRFSourceConflictError, "CONFLICTING_GRF_SOURCES"
    _chk(c, code, grf_source=m, measured_plates=(p,), hunt_crossley_wrench_6d=z6)
    _chk(c, code, grf_source=m, measured_plates=(p,), estimated_wrench_6d=o6)
    with pytest.raises(GRFInjectionError):
        inject_grf_wrench(GRFInjectionRequest(m, 0.5))
    r_e = inject_grf_wrench(
        GRFInjectionRequest(GRFSource.ESTIMATED, estimated_wrench_6d=o6)
    )
    assert r_e.suppress_hunt_crossley is True
    np.testing.assert_allclose(r_e.kkt_rhs_wrench_6d, o6, atol=0.0)
    r_n = inject_grf_wrench(GRFInjectionRequest(GRFSource.NONE))
    assert r_n.suppress_hunt_crossley is True
    np.testing.assert_allclose(r_n.kkt_rhs_wrench_6d, z6, atol=0.0)


def test_out_of_window_extrapolation_and_validation_edges() -> None:
    p, pe = _plate(), GRFPayloadError
    for t in (-1e-6, 1.0 + 1e-6):
        _mchk(GRFExtrapolationError, "OUT_OF_WINDOW_EXTRAPOLATION", p, t=t)
    cyc: dict[str, Any] = {}
    cyc["self"] = cyc
    deep: dict[str, Any] = {}
    cur = deep
    for _ in range(18):
        cur["n"] = {}
        cur = cur["n"]
    bf = np.ones((3, 3), dtype=bool)
    bp = MeasuredForcePlateStream(
        p.calibration, p.timestamps_s, bf, p.moments_plate_nm, p.cop_plate_m
    )
    _mchk(pe, "BOOL_NOT_NUMERIC", p, t=True)
    _mchk(pe, "BOOL_NOT_NUMERIC", bp)
    _chk(
        pe,
        "NON_FINITE_VALUE",
        query_time_s=10**400,
        hunt_crossley_wrench_6d=np.zeros(6),
    )
    _mchk(pe, "INVALID_PLATE_ROTATION", _plate(r=np.diag([-1.0, 1.0, 1.0])))
    _mchk(pe, "NON_MONOTONIC_TIMESTAMPS", _plate(ts=np.array([0.0, 0.5, 0.5])))
    _mchk(
        pe,
        "DUPLICATE_FOOT_OR_PLATE_ASSIGNMENT",
        _plate("a", "lead"),
        _plate("b", "lead"),
    )
    _mchk(pe, "CYCLIC_OR_DEEP_PAYLOAD", _plate(meta=cyc))
    _mchk(pe, "CYCLIC_OR_DEEP_PAYLOAD", _plate(meta=deep))
    _chk(GRFSourceConflictError, "UNKNOWN_GRF_SOURCE", grf_source="bogus")


def test_ast_no_bare_assert_or_print_in_src() -> None:
    tree = ast.parse(SRC_PATH.read_text(encoding="utf-8"))
    assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []
    prints = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "print"
    ]
    assert prints == []
