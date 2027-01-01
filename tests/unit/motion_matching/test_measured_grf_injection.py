from __future__ import annotations

import re
from dataclasses import replace
from enum import Enum
from types import SimpleNamespace
from typing import Any, cast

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
    _digest,
    inject_grf_wrench,
    transform_plate_wrench_to_world,
    verify_grf_provenance,
)

pytestmark = pytest.mark.unit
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


def _dual(t: float = 0.1) -> GRFInjectionResult:
    trail = _plate("fp_2", "trail", r=np.eye(3), t=np.array([0.0, -0.5, 0.0]))
    p_ref = np.array([0.5, 0.5, 0.0])
    plates = (_plate("fp_1", "lead"), trail)
    return inject_grf_wrench(GRFInjectionRequest(GRFSource.MEASURED, t, p_ref, plates))


# Hand-derived: M = R m + (R c + t - p_ref) x (R f) per frame, then linear in time.
@pytest.mark.parametrize(
    ("t", "lead", "trail"),
    [
        (0.0, [0, 10, 400, 640, -200, 7], [10, 0, 400, -400, 160, 12]),
        (0.1, [0, 12, 440, 716, -220, 8.4], [12, 0, 440, -440, 164, 14.4]),
        (0.5, [0, 20, 600, 1020, -300, 14], [20, 0, 600, -600, 180, 24]),
        (0.9, [0, 28, 760, 1356, -380, 19.6], [28, 0, 760, -760, 164, 33.6]),
        (1.0, [0, 30, 800, 1440, -400, 21], [30, 0, 800, -800, 160, 36]),
    ],
)
def test_dual_plate_injection_matches_analytic_wrenches(
    t: float, lead: list[float], trail: list[float]
) -> None:
    res = _dual(t)
    feet = res.per_foot_wrenches_6d
    np.testing.assert_allclose(feet["lead"], lead, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(feet["trail"], trail, rtol=1e-12, atol=1e-10)
    total = np.add(lead, trail)
    np.testing.assert_allclose(res.kkt_rhs_wrench_6d, total, rtol=1e-12, atol=1e-10)
    assert verify_grf_provenance(res) is True


def _two_frame(ts: Any, f: Any, c: Any, role: Any = "lead") -> MeasuredForcePlateStream:
    cal = ForcePlateCalibration(f"fp_{role}", role, np.eye(3), np.zeros(3))
    return MeasuredForcePlateStream(cal, ts, f, np.zeros((2, 3)), c)


@pytest.mark.parametrize("t", [0.25, 0.5])
def test_heel_strike_resampling_is_linear_in_the_wrench(t: float) -> None:
    plate = _two_frame(
        [0.0, 1.0], [[0, 0, 0], [0, 0, 800.0]], [[0, 0, 0], [0.25, 0, 0]]
    )
    res = inject_grf_wrench(
        GRFInjectionRequest(GRFSource.MEASURED, t, measured_plates=(plate,))
    )
    expected = t * np.array([0.0, 0.0, 800.0, 0.0, -200.0, 0.0])
    np.testing.assert_allclose(res.kkt_rhs_wrench_6d, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    ("bad", "code"),
    [
        (["1", "2", "3", "4", "5", "6"], "INVALID_NUMERIC_VALUE"),
        (np.array(["1", "2", "3", "4", "5", "6"]), "INVALID_NUMERIC_VALUE"),
        (np.array(["1"] * 6, dtype=object), "INVALID_NUMERIC_VALUE"),
        (np.array([1 + 2j, 0, 0, 0, 0, 0]), "INVALID_NUMERIC_VALUE"),
        ([1 + 2j, 0, 0, 0, 0, 0], "INVALID_NUMERIC_VALUE"),
        ([np.array(1 + 2j), 0, 0, 0, 0, 0], "INVALID_NUMERIC_VALUE"),
        ([np.array(True), 0, 0, 0, 0, 0], "BOOL_NOT_NUMERIC"),
        (np.array([True, 0, 0, 0, 0, 0], dtype=object), "BOOL_NOT_NUMERIC"),
        ([np.nan, 0, 0, 0, 0, 0], "NON_FINITE_VALUE"),
        ([0, 0, np.inf, 0, 0, 0], "NON_FINITE_VALUE"),
    ],
)
def test_wrong_type_and_non_finite_wrenches_are_rejected(bad: Any, code: str) -> None:
    _chk(GRFPayloadError, code, hunt_crossley_wrench_6d=bad)


def test_string_reference_point_and_query_time_are_rejected() -> None:
    hc, code = np.zeros(6), "INVALID_NUMERIC_VALUE"
    _chk(
        GRFPayloadError, code, p_ref_world_m=["1", "2", "3"], hunt_crossley_wrench_6d=hc
    )
    _chk(
        GRFPayloadError,
        code,
        query_time_s=np.array("0.5"),
        hunt_crossley_wrench_6d=hc,
    )


def test_overflow_raises_typed_errors() -> None:
    zeros, big = np.zeros((2, 3)), np.full((2, 3), 1e308)
    pair = [_two_frame([0.0, 1.0], big, zeros, role) for role in ("lead", "trail")]
    _mchk(GRFPayloadError, "NON_FINITE_VALUE", *pair)
    wide = _two_frame([-1e308, 1e308], zeros, zeros)
    _mchk(GRFPayloadError, "NON_FINITE_VALUE", wide, t=0.0)
    skew = np.array([[1e200, 1e200, 0.0], [1e200, -1e200, 0.0], [0.0, 0.0, 1.0]])
    _mchk(GRFPayloadError, "INVALID_PLATE_ROTATION", _plate(r=skew))


def test_hunt_crossley_with_plates_conflicts() -> None:
    code = "CONFLICTING_GRF_SOURCES"
    _chk(GRFSourceConflictError, code, measured_plates=(_plate(),))
    _chk(
        GRFSourceConflictError,
        code,
        measured_plates=(_plate(),),
        hunt_crossley_wrench_6d=np.zeros(6),
    )


def _forge(res: GRFInjectionResult, **kw: Any) -> GRFInjectionResult:
    """Tamper with a result and re-sign it, so only the invariants can object."""
    meta = {**res.metadata, **kw.pop("meta", {})}
    out = replace(res, **kw)
    assign = meta["foot_assignments"]
    sha = _digest(
        GRFSource(out.grf_source),
        meta["frame_id"],
        meta["units"],
        meta["query_time_s"],
        [[k, assign[k]] for k in sorted(assign)],
        out.kkt_rhs_wrench_6d,
        out.per_foot_wrenches_6d,
    )
    meta["provenance_sha256"] = sha
    return replace(out, provenance_sha256=sha, metadata=meta)


def test_verifier_digest_covers_per_foot_wrenches() -> None:
    res = _dual()
    lead, trail = (res.per_foot_wrenches_6d[k] for k in ("lead", "trail"))
    for feet in (
        {"lead": trail, "trail": lead},
        {"lead": lead + 8.0, "trail": trail - 8.0},
    ):
        assert verify_grf_provenance(replace(res, per_foot_wrenches_6d=feet)) is False


def test_verifier_rejects_re_signed_invariant_violations() -> None:
    res = _dual()
    hc = inject_grf_wrench(GRFInjectionRequest(hunt_crossley_wrench_6d=np.ones(6)))
    none = inject_grf_wrench(GRFInjectionRequest(GRFSource.NONE))
    # The re-signing helper itself must yield accepted results when untampered.
    for ok in (res, hc, none):
        assert verify_grf_provenance(_forge(ok)) is True
    feet, lead = res.per_foot_wrenches_6d, res.per_foot_wrenches_6d["lead"]
    plates = {k: res.metadata[k] for k in ("foot_assignments", "plate_ids")}
    small = np.array([0.0, 0.0, 1e-11, 0.0, 0.0, 0.0])
    solo = {"foot_assignments": {"a": "lead"}, "plate_ids": ("a",)}
    dup = {"foot_assignments": {"a": "lead", "b": "lead"}, "plate_ids": ("a", "b")}
    empty: dict[str, Any] = {"foot_assignments": {}, "plate_ids": ()}
    forgeries = {
        "measured_without_plates": _forge(res, per_foot_wrenches_6d={}, meta=empty),
        "none_with_wrench": _forge(none, kkt_rhs_wrench_6d=np.ones(6)),
        "hunt_crossley_with_plates": _forge(
            hc,
            kkt_rhs_wrench_6d=res.kkt_rhs_wrench_6d,
            per_foot_wrenches_6d=feet,
            meta=plates,
        ),
        "duplicate_roles": _forge(
            res, kkt_rhs_wrench_6d=lead, per_foot_wrenches_6d={"lead": lead}, meta=dup
        ),
        "frame": _forge(res, meta={"frame_id": "y_up_lh"}),
        "units": _forge(res, meta={"units": "imperial"}),
        "plate_ids": _forge(res, meta={"plate_ids": ("fp_1", "other")}),
        "raw_string_source": _forge(res, grf_source="measured"),
        "small_wrench_scaled": _forge(
            res,
            kkt_rhs_wrench_6d=small,
            per_foot_wrenches_6d={"lead": 50.0 * small},
            meta=solo,
        ),
    }
    accepted = [name for name, bad in forgeries.items() if verify_grf_provenance(bad)]
    assert accepted == []


def test_verifier_rejects_foreign_result_objects() -> None:
    res = _dual()
    names = GRFInjectionResult.__dataclass_fields__
    lookalike = SimpleNamespace(**{name: getattr(res, name) for name in names})
    assert verify_grf_provenance(cast(GRFInjectionResult, lookalike)) is False
    assert verify_grf_provenance(cast(GRFInjectionResult, None)) is False


def _masked(data: Any, *, dtype: Any = np.float64) -> np.ma.MaskedArray:
    """Mask the last entry; the value hidden under the mask stays finite."""
    out = np.ma.array(data, dtype=dtype)
    out[np.unravel_index(out.size - 1, out.shape)] = np.ma.masked
    return out


_FZ = [[0.0, 0.0, 0.0], [0.0, 0.0, -9999.0]]
_W6 = [0.0, 0.0, 800.0, 0.0, 0.0, -9999.0]


@pytest.mark.parametrize(
    "bad",
    [
        _masked(_W6),
        _masked(_W6, dtype=object),
        [*_W6[:5], _masked([-9999.0])[0]],
        [*_W6[:5], np.ma.array(-9999.0, mask=True)],
        [_masked(_W6)],
        np.array([*_W6[:5], np.ma.masked], dtype=object),
    ],
    ids=["array", "object_array", "masked_item", "zero_d", "nested", "in_object"],
)
def test_masked_wrench_entries_are_rejected(bad: Any) -> None:
    _chk(GRFPayloadError, "MASKED_NUMERIC_VALUE", hunt_crossley_wrench_6d=bad)


@pytest.mark.parametrize("wrap", [False, True], ids=["array", "nested_rows"])
def test_masked_plate_samples_never_become_forces(wrap: bool) -> None:
    forces: Any = _masked(_FZ)
    if wrap:
        forces = [forces[0], forces[1]]
    plate = _two_frame([0.0, 1.0], forces, np.zeros((2, 3)))
    _mchk(GRFPayloadError, "MASKED_NUMERIC_VALUE", plate)


def test_masked_array_without_masked_entries_is_accepted() -> None:
    wrench = np.ma.array(np.arange(6.0), mask=False)
    res = inject_grf_wrench(GRFInjectionRequest(hunt_crossley_wrench_6d=wrench))
    np.testing.assert_array_equal(res.kkt_rhs_wrench_6d, np.arange(6.0))


@pytest.mark.parametrize(
    "bad",
    [
        np.timedelta64(1, "ms"),
        np.datetime64(1, "ms"),
        np.complex128(0.5),
        np.str_("0.5"),
    ],
    ids=["timedelta", "datetime", "complex", "str"],
)
def test_non_real_numpy_scalars_are_rejected(bad: Any) -> None:
    code, hc = "INVALID_NUMERIC_VALUE", np.zeros(6)
    _chk(GRFPayloadError, code, query_time_s=bad, hunt_crossley_wrench_6d=hc)
    _chk(GRFPayloadError, code, hunt_crossley_wrench_6d=[bad, 0, 0, 0, 0, 0])


@pytest.mark.parametrize(
    "t", [np.float64(0.5), np.float32(0.5), np.int64(1), np.uint8(1)]
)
def test_real_numpy_scalar_query_times_are_accepted(t: Any) -> None:
    res = inject_grf_wrench(
        GRFInjectionRequest(GRFSource.MEASURED, t, measured_plates=(_plate(),))
    )
    assert res.metadata["query_time_s"] == float(t)
    assert verify_grf_provenance(res) is True


_BAD_STRINGS: list[Any] = [
    [],
    {},
    None,
    1,
    b"SI",
    np.array(["SI", "SI"]),
    np.array(["lead"]),
]


@pytest.mark.parametrize("bad", _BAD_STRINGS)
def test_malformed_foot_role_raises_payload_error(bad: Any) -> None:
    _mchk(GRFPayloadError, "INVALID_CALIBRATION", _plate(role=bad))


@pytest.mark.parametrize("field_name", ["frame_id", "units"])
@pytest.mark.parametrize(
    "bad", [*_BAD_STRINGS, np.array(["z_up_rh"]), np.array(["SI"])]
)
def test_malformed_frame_or_units_raise_payload_error(
    field_name: str, bad: Any
) -> None:
    _chk(
        GRFPayloadError,
        "UNSUPPORTED_FRAME_OR_UNITS",
        hunt_crossley_wrench_6d=np.zeros(6),
        **{field_name: bad},
    )


class _Role(str, Enum):
    """Equals "lead" but prints as "_Role.LEAD"."""

    LEAD = "lead"


class _Tag(str, Enum):
    PLATE = "plate_lead"
    FRAME = "z_up_rh"
    UNITS = "SI"


@pytest.mark.parametrize("role", [_Role.LEAD, np.str_("lead")], ids=["enum", "np"])
def test_non_plain_foot_role_is_rejected_for_a_single_plate(role: Any) -> None:
    _mchk(GRFPayloadError, "INVALID_CALIBRATION", _plate(role=role))


@pytest.mark.parametrize("enum_first", [False, True])
def test_non_plain_role_cannot_sum_two_lead_plates(enum_first: bool) -> None:
    plain, enum = _plate("a", "lead"), _plate("b", _Role.LEAD)
    plates = (enum, plain) if enum_first else (plain, enum)
    _mchk(GRFPayloadError, "INVALID_CALIBRATION", *plates)


@pytest.mark.parametrize("pid", [_Tag.PLATE, np.str_("plate_lead")], ids=["enum", "np"])
def test_non_plain_plate_id_is_rejected(pid: Any) -> None:
    _mchk(GRFPayloadError, "INVALID_CALIBRATION", _plate(pid))


@pytest.mark.parametrize(
    "tags", [{"frame_id": _Tag.FRAME}, {"units": _Tag.UNITS}], ids=["frame", "units"]
)
def test_non_plain_frame_or_units_are_rejected(tags: dict[str, Any]) -> None:
    code = "UNSUPPORTED_FRAME_OR_UNITS"
    _chk(GRFPayloadError, code, hunt_crossley_wrench_6d=np.zeros(6), **tags)


def _single() -> GRFInjectionResult:
    req = GRFInjectionRequest(GRFSource.MEASURED, 0.5, measured_plates=(_plate(),))
    res = inject_grf_wrench(req)
    assert verify_grf_provenance(res) is True
    return res


@pytest.mark.parametrize(
    "pid",
    ["", "  ", None, 13, _Tag.PLATE, np.str_("plate_lead")],
    ids=["empty", "blank", "none", "number", "enum", "np"],
)
def test_verifier_rejects_re_signed_invalid_plate_ids(pid: Any) -> None:
    meta = {"plate_ids": (pid,), "foot_assignments": {pid: "lead"}}
    assert verify_grf_provenance(_forge(_single(), meta=meta)) is False


def _array_variants(value: Any) -> list[Any]:
    """NumPy and masked stand-ins that compare equal, unequal or masked."""
    return [
        np.array([value]),
        np.array([value, value]),
        np.ma.array([value], mask=[False]),
        np.ma.array([value], mask=[True]),
    ]


@pytest.mark.parametrize(
    "key",
    [
        "plate_ids",
        "grf_source",
        "frame_id",
        "units",
        "query_time_s",
        "suppress_hunt_crossley",
        "foot_assignments",
        "provenance_sha256",
    ],
)
def test_verifier_returns_plain_false_for_array_metadata(key: str) -> None:
    res = _single()
    original = res.metadata[key]
    if key == "plate_ids":
        original = original[0]
    elif key == "foot_assignments":
        original = "lead"
    for bad in _array_variants(original):
        for value in (bad, {"plate_lead": bad}, (bad,)):
            meta = {**res.metadata, key: value}
            assert verify_grf_provenance(replace(res, metadata=meta)) is False


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("plate_ids", ["plate_lead"]),
        ("query_time_s", np.float64(0.5)),
        ("query_time_s", np.array(0.5)),
        ("grf_source", GRFSource.MEASURED),
        ("frame_id", _Tag.FRAME),
        ("units", np.str_("SI")),
        ("foot_assignments", {"plate_lead": _Role.LEAD}),
        ("foot_assignments", [("plate_lead", "lead")]),
    ],
)
def test_verifier_requires_exact_metadata_types(key: str, value: Any) -> None:
    res = _single()
    meta = {**res.metadata, key: value}
    assert verify_grf_provenance(replace(res, metadata=meta)) is False


def test_verifier_rejects_non_plain_keys_and_containers() -> None:
    res = _single()
    feet = cast(Any, {_Role.LEAD: res.per_foot_wrenches_6d["lead"]})
    assert verify_grf_provenance(replace(res, per_foot_wrenches_6d=feet)) is False
    assert verify_grf_provenance(replace(res, metadata=cast(Any, None))) is False
    sha = cast(Any, np.str_(res.provenance_sha256))
    assert verify_grf_provenance(replace(res, provenance_sha256=sha)) is False
