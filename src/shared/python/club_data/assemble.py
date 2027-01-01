"""Pure SI club assembly: trimmed shaft profiles, swingweight, and butt-pivot MOI."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NoReturn, Protocol, runtime_checkable

import numpy as np

from src.shared.python.club_data.address import Address, MountedHead, solve_address

logger = logging.getLogger(__name__)

SW_FULCRUM_M: float = 0.3556
OZ_IN_TO_KG_M: float = 0.028349523125 * 0.0254
SW_A0_KG_M: float = 157.5 * OZ_IN_TO_KG_M
SW_POINT_STEP_KG_M: float = 1.75 * OZ_IN_TO_KG_M
MAX_METADATA_DEPTH: int = 16
MAX_VERIFY_RTOL: float = 1e-2
MAX_VERIFY_ATOL: float = 1e-3
_KNOT_MERGE_RTOL: float = 1e-12
_SW_LETTERS: str = "ABCDEFG"
_SW_MAX_INDEX: int = 69
_SCALAR_FIELDS = (
    "trimmed_length_m",
    "shaft_mass_kg",
    "total_mass_kg",
    "balance_point_m",
    "moment_14in_kg_m",
    "sw_points",
    "moi_butt_kg_m2",
    "moi_head_butt_kg_m2",
)
_ARRAY_FIELDS = ("s_m", "ei_nm2", "gj_nm2", "rho_lin_kg_m")


class ClubAssemblyError(ValueError):
    """Fail-closed error raised on invalid inputs or forged assembly records."""

    def __init__(self, message: str, *, code: str) -> None:
        """Store message and machine-readable error code."""
        super().__init__(message)
        self.code = code


@runtime_checkable
class ShaftProfileLike(Protocol):
    """Structural contract for raw butt-to-tip shaft profile inputs."""

    @property
    def raw_length_m(self) -> float:
        """Raw shaft length in metres."""

    @property
    def s_m(self) -> np.ndarray:
        """Butt-to-tip stations in metres."""

    @property
    def ei_nm2(self) -> np.ndarray:
        """Bending stiffness at each station in N*m^2."""

    @property
    def gj_nm2(self) -> np.ndarray:
        """Torsional stiffness at each station in N*m^2."""

    @property
    def rho_lin_kg_m(self) -> np.ndarray:
        """Linear density at each station in kg/m."""


@runtime_checkable
class GripSpecLike(Protocol):
    """Structural contract for uniform grip mass and length inputs."""

    mass_kg: float
    length_m: float


@runtime_checkable
class HeadSpecLike(Protocol):
    """Structural contract for rigid clubhead mass, CG offset, and CG MOI."""

    mass_kg: float

    @property
    def moi_cg_kg_m2(self) -> float:
        """Head moment of inertia about its CG in kg*m^2."""

    @property
    def cg_offset_along_shaft_m(self) -> float:
        """Head CG offset along the shaft axis in metres."""


@runtime_checkable
class HoselSpecLike(Protocol):
    """Structural contract for hosel insertion depth input."""

    insertion_depth_m: float


@runtime_checkable
class ClubBuildLike(Protocol):
    """Structural contract for a complete parametric club build specification."""

    @property
    def build_id(self) -> str:
        """Stable identifier of the build."""

    @property
    def shaft(self) -> ShaftProfileLike:
        """Shaft profile inputs."""

    @property
    def grip(self) -> GripSpecLike:
        """Grip mass and length inputs."""

    @property
    def head(self) -> HeadSpecLike:
        """Head mass and inertia inputs."""

    @property
    def hosel(self) -> HoselSpecLike:
        """Hosel insertion inputs."""

    butt_trim_m: float
    tip_trim_m: float

    @property
    def metadata(self) -> Mapping[str, Any]:
        """Acyclic descriptive metadata."""


@dataclass(frozen=True, slots=True, eq=False)
class AssembledClub:
    """Immutable, derived-on-demand SI properties for an assembled golf club."""

    build_id: str
    trimmed_length_m: float
    s_m: np.ndarray
    ei_nm2: np.ndarray
    gj_nm2: np.ndarray
    rho_lin_kg_m: np.ndarray
    shaft_mass_kg: float
    total_mass_kg: float
    balance_point_m: float
    moment_14in_kg_m: float
    sw_points: float
    swingweight_code: str
    moi_butt_kg_m2: float
    moi_head_butt_kg_m2: float
    address: Address | None = None
    mounted_head: MountedHead | None = None

    def __eq__(self, other: object) -> bool:
        """Compare scalar fields and read-only profile arrays element-wise."""
        if not isinstance(other, AssembledClub):
            return NotImplemented
        if (
            self.mounted_head != other.mounted_head
            or self.address != other.address
            or self.build_id != other.build_id
            or self.swingweight_code != other.swingweight_code
        ):
            return False
        return all(
            getattr(self, f) == getattr(other, f) for f in _SCALAR_FIELDS
        ) and all(
            np.array_equal(getattr(self, f), getattr(other, f)) for f in _ARRAY_FIELDS
        )


def _fail(message: str, code: str) -> NoReturn:
    raise ClubAssemblyError(message, code=code)


def _canon(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _freeze(values: np.ndarray) -> np.ndarray:
    arr = np.where(values == 0.0, 0.0, np.array(values, dtype=np.float64, copy=True))
    arr.flags.writeable = False
    return arr


def _attr(obj: Any, name: str, owner: str) -> Any:
    if obj is None or not hasattr(obj, name):
        _fail(f"{owner} missing attribute {name!r}", "INVALID_BUILD_STRUCTURE")
    return getattr(obj, name)


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        _fail(f"{name} must be a real numeric scalar", "INVALID_NUMERIC_TYPE")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ClubAssemblyError(
            f"{name} overflows float64", code="NON_FINITE_VALUE"
        ) from exc
    if not math.isfinite(fval):
        _fail(f"{name} must be finite", "NON_FINITE_VALUE")
    return _canon(fval)


def _float64_1d(values: Any, name: str) -> np.ndarray:
    if values is None or isinstance(values, (bool, np.bool_, str, bytes)):
        _fail(f"{name} must be a 1D numeric array", "INVALID_NUMERIC_TYPE")
    if isinstance(values, np.ndarray):
        if values.dtype == np.bool_ or (
            values.dtype != object and values.dtype.kind not in ("i", "u", "f")
        ):
            _fail(
                f"{name} has unsupported dtype {values.dtype}", "INVALID_NUMERIC_TYPE"
            )
        if values.ndim != 1:
            _fail(f"{name} must be 1D", "INVALID_PROFILE_SHAPE")
        arr = (
            np.array([_finite_float(x, name) for x in values], dtype=np.float64)
            if values.dtype == object
            else np.array(values, dtype=np.float64, copy=True)
        )
    else:
        try:
            arr = np.array([_finite_float(x, name) for x in values], dtype=np.float64)
        except TypeError as exc:
            raise ClubAssemblyError(
                f"{name} must be an iterable 1D sequence", code="INVALID_NUMERIC_TYPE"
            ) from exc
    if arr.ndim != 1 or arr.size < 2:
        _fail(f"{name} must be 1D with >= 2 knots", "INVALID_PROFILE_SHAPE")
    if not bool(np.all(np.isfinite(arr))):
        _fail(f"{name} contains non-finite values", "NON_FINITE_VALUE")
    return np.where(arr == 0.0, 0.0, arr)


def _validate_metadata(metadata: Any) -> None:
    if not isinstance(metadata, Mapping):
        _fail("metadata must be a mapping", "INVALID_BUILD_STRUCTURE")
    stack: list[tuple[Any, int, frozenset[int]]] = [(metadata, 0, frozenset())]
    while stack:
        current, depth, ancestors = stack.pop()
        if depth > MAX_METADATA_DEPTH:
            _fail("metadata exceeds max depth", "CYCLIC_OR_DEEP_PAYLOAD")
        if isinstance(current, (Mapping, list, tuple, set, frozenset)):
            obj_id = id(current)
            if obj_id in ancestors:
                _fail("metadata contains a cycle", "CYCLIC_OR_DEEP_PAYLOAD")
            next_anc = ancestors | {obj_id}
            children = (
                [x for kv in current.items() for x in kv]
                if isinstance(current, Mapping)
                else list(current)
            )
            stack.extend((child, depth + 1, next_anc) for child in children)


def _slice_stations(
    s_raw: np.ndarray,
    cut_start: float,
    cut_end: float,
    raw_len: float,
    trimmed_len: float,
) -> tuple[np.ndarray, np.ndarray]:
    eps = _KNOT_MERGE_RTOL * raw_len
    mask = (s_raw > cut_start + eps) & (s_raw < cut_end - eps)
    s_arr = _freeze(np.concatenate(([0.0], s_raw[mask] - cut_start, [trimmed_len])))
    if not bool(np.all(np.diff(s_arr) > 0.0)):
        _fail(
            "trimmed station grid must be strictly increasing",
            "INVALID_PROFILE_VALUE",
        )
    return mask, s_arr


def _slice_profile(
    s_raw: np.ndarray,
    values: np.ndarray,
    start: float,
    end: float,
    interior_mask: np.ndarray,
) -> np.ndarray:
    v_start, v_end = np.interp([start, end], s_raw, values)
    return _freeze(
        np.concatenate(([float(v_start)], values[interior_mask], [float(v_end)]))
    )


def _shaft_moments(s_m: np.ndarray, rho: np.ndarray) -> tuple[float, float, float]:
    s0, s1 = s_m[:-1], s_m[1:]
    r0, r1 = rho[:-1], rho[1:]
    ds = s1 - s0
    m0 = math.fsum(0.5 * ds * (r0 + r1))
    m1 = math.fsum((ds / 6.0) * (s0 * (2.0 * r0 + r1) + s1 * (r0 + 2.0 * r1)))
    m2 = math.fsum(
        (ds / 12.0)
        * (
            r0 * (3.0 * s0 * s0 + 2.0 * s0 * s1 + s1 * s1)
            + r1 * (s0 * s0 + 2.0 * s0 * s1 + 3.0 * s1 * s1)
        )
    )
    return _canon(m0), _canon(m1), _canon(m2)


def _format_sw(sw_points: float) -> str:
    idx = math.floor(sw_points + 0.5)
    if idx < 0:
        return "<A0"
    if idx > _SW_MAX_INDEX:
        return ">G9"
    return f"{_SW_LETTERS[idx // 10]}{idx % 10}"


def _trimmed_profiles(
    build: ClubBuildLike, shaft: object
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate the raw shaft profile and cut it to the trimmed length.

    Returns ``(trimmed_len, s_m, ei_nm2, gj_nm2, rho_lin_kg_m)``.
    """
    raw_len = _finite_float(_attr(shaft, "raw_length_m", "shaft"), "raw_length_m")
    butt_trim = _finite_float(_attr(build, "butt_trim_m", "ClubBuild"), "butt_trim_m")
    tip_trim = _finite_float(_attr(build, "tip_trim_m", "ClubBuild"), "tip_trim_m")
    if raw_len <= 0.0:
        _fail("raw_length_m must be > 0", "INVALID_PROFILE_VALUE")
    if butt_trim < 0.0 or tip_trim < 0.0:
        _fail("trim values must be >= 0", "NEGATIVE_TRIM")
    cut_start, cut_end = butt_trim, raw_len - tip_trim
    trimmed_len = _canon(cut_end - cut_start)
    if butt_trim + tip_trim >= raw_len or trimmed_len <= 0.0:
        _fail("butt_trim + tip_trim must be < raw_length_m", "TRIM_EXCEEDS_LENGTH")

    s_raw = _float64_1d(_attr(shaft, "s_m", "shaft"), "s_m")
    ei_raw = _float64_1d(_attr(shaft, "ei_nm2", "shaft"), "ei_nm2")
    gj_raw = _float64_1d(_attr(shaft, "gj_nm2", "shaft"), "gj_nm2")
    rho_raw = _float64_1d(_attr(shaft, "rho_lin_kg_m", "shaft"), "rho_lin_kg_m")
    if not (s_raw.size == ei_raw.size == gj_raw.size == rho_raw.size):
        _fail("shaft profile arrays must share knot counts", "INVALID_PROFILE_SHAPE")
    if (
        not bool(np.all(np.diff(s_raw) > 0.0))
        or s_raw[0] != 0.0
        or not math.isclose(float(s_raw[-1]), raw_len, rel_tol=1e-9, abs_tol=1e-12)
        or not bool(np.all(ei_raw > 0.0))
        or not bool(np.all(gj_raw > 0.0))
        or not bool(np.all(rho_raw >= 0.0))
    ):
        _fail("invalid shaft profile domain or positivity", "INVALID_PROFILE_VALUE")

    mask, s_arr = _slice_stations(s_raw, cut_start, cut_end, raw_len, trimmed_len)
    ei_arr = _slice_profile(s_raw, ei_raw, cut_start, cut_end, mask)
    gj_arr = _slice_profile(s_raw, gj_raw, cut_start, cut_end, mask)
    rho_arr = _slice_profile(s_raw, rho_raw, cut_start, cut_end, mask)
    return trimmed_len, s_arr, ei_arr, gj_arr, rho_arr


def assemble(build: ClubBuildLike) -> AssembledClub:
    """Assemble trimmed shaft profiles, mass, balance point, swingweight, and MOI."""
    build_id = _attr(build, "build_id", "ClubBuild")
    if not isinstance(build_id, str) or not build_id.strip():
        _fail("build_id must be a non-empty string", "INVALID_BUILD_STRUCTURE")
    _validate_metadata(_attr(build, "metadata", "ClubBuild"))
    shaft, grip = _attr(build, "shaft", "ClubBuild"), _attr(build, "grip", "ClubBuild")
    head, hosel = _attr(build, "head", "ClubBuild"), _attr(build, "hosel", "ClubBuild")

    # Older axial-only builds have no face or bore fixture.
    address = None
    mounted_head = None
    setup = getattr(build, "setup", None)
    if setup is not None:
        address = solve_address(
            convention=setup.address_convention,
            axis=hosel.hosel_axis,
            origin_m=hosel.hosel_origin_m,
            depth_m=hosel.insertion_depth_m,
            sole_z_m=head.sole_z_m,
            face_frame=setup.face_frame,
        )
        mounted_head = address.mount_head(head.mass_kg, head.cg_m, head.inertia_kg_m2)
        head = hosel

    trimmed_len, s_arr, ei_arr, gj_arr, rho_arr = _trimmed_profiles(build, shaft)

    m_grip = _finite_float(_attr(grip, "mass_kg", "grip"), "grip.mass_kg")
    l_grip = _finite_float(_attr(grip, "length_m", "grip"), "grip.length_m")
    centroid = _finite_float(getattr(grip, "centroid_m", l_grip / 2), "grip.centroid_m")
    if centroid != l_grip / 2:
        _fail("Assembly requires a uniform grip", "INVALID_PROFILE_VALUE")
    m_head = _finite_float(_attr(head, "mass_kg", "head"), "head.mass_kg")
    i_head_cg = _finite_float(_attr(head, "moi_cg_kg_m2", "head"), "head.moi_cg_kg_m2")
    dx_head = _finite_float(
        _attr(head, "cg_offset_along_shaft_m", "head"), "head.cg_offset_along_shaft_m"
    )
    d_hosel = _finite_float(
        _attr(hosel, "insertion_depth_m", "hosel"), "hosel.insertion_depth_m"
    )
    if m_grip < 0.0 or m_head < 0.0:
        _fail("grip and head masses must be >= 0", "NON_POSITIVE_MASS")
    x_head = _canon(trimmed_len - d_hosel + dx_head)
    if l_grip < 0.0 or i_head_cg < 0.0 or d_hosel < 0.0 or x_head <= 0.0:
        _fail("invalid grip, head, or hosel geometry", "INVALID_PROFILE_VALUE")

    m_shaft, m1_shaft, i_shaft = _shaft_moments(s_arr, rho_arr)
    m_total = _canon(m_grip + m_shaft + m_head)
    if m_total <= 0.0:
        _fail("total club mass must be > 0", "NON_POSITIVE_MASS")

    x_cg = _canon((m_grip * 0.5 * l_grip + m1_shaft + m_head * x_head) / m_total)
    m14 = _canon(m_total * (x_cg - SW_FULCRUM_M))
    sw_pts = _canon((m14 - SW_A0_KG_M) / SW_POINT_STEP_KG_M)
    sw_code = _format_sw(sw_pts)
    moi_head_butt = _canon(i_head_cg + m_head * x_head * x_head)
    moi_butt = _canon((1.0 / 3.0) * m_grip * l_grip * l_grip + i_shaft + moi_head_butt)

    if not all(
        map(
            math.isfinite,
            (trimmed_len, m_shaft, m_total, x_cg, m14, sw_pts, moi_butt, moi_head_butt),
        )
    ):
        _fail("non-finite derived club quantity", "NON_FINITE_VALUE")

    logger.debug(
        "Assembled %s: L=%.4fm M=%.4fkg SW=%s", build_id, trimmed_len, m_total, sw_code
    )
    return AssembledClub(
        build_id=build_id,
        address=address,
        mounted_head=mounted_head,
        trimmed_length_m=trimmed_len,
        s_m=s_arr,
        ei_nm2=ei_arr,
        gj_nm2=gj_arr,
        rho_lin_kg_m=rho_arr,
        shaft_mass_kg=m_shaft,
        total_mass_kg=m_total,
        balance_point_m=x_cg,
        moment_14in_kg_m=m14,
        sw_points=sw_pts,
        swingweight_code=sw_code,
        moi_butt_kg_m2=moi_butt,
        moi_head_butt_kg_m2=moi_head_butt,
    )


def verify_assembled_club(
    build: ClubBuildLike,
    candidate: AssembledClub,
    *,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> AssembledClub:
    """Recompute assembly from ``build`` and reject forged or mismatched records."""
    rel_tol = _finite_float(rtol, "rtol")
    abs_tol = _finite_float(atol, "atol")
    if (
        rel_tol < 0.0
        or rel_tol > MAX_VERIFY_RTOL
        or abs_tol < 0.0
        or abs_tol > MAX_VERIFY_ATOL
    ):
        _fail(
            f"rtol must be in [0, {MAX_VERIFY_RTOL}] and atol in [0, {MAX_VERIFY_ATOL}]",
            "INVALID_PROFILE_VALUE",
        )
    if not isinstance(candidate, AssembledClub):
        _fail("candidate must be AssembledClub", "FORGED_OR_MISMATCHED_RECORD")
    expected = assemble(build)
    if (
        candidate.mounted_head != expected.mounted_head
        or candidate.address != expected.address
        or candidate.build_id != expected.build_id
        or candidate.swingweight_code != expected.swingweight_code
    ):
        _fail("identity or swingweight mismatch", "FORGED_OR_MISMATCHED_RECORD")
    for field_name in _SCALAR_FIELDS:
        got = _finite_float(getattr(candidate, field_name), field_name)
        want = getattr(expected, field_name)
        if not math.isclose(got, want, rel_tol=rel_tol, abs_tol=abs_tol):
            _fail(f"forged scalar field {field_name}", "FORGED_OR_MISMATCHED_RECORD")
    for field_name in _ARRAY_FIELDS:
        got_arr = getattr(candidate, field_name)
        want_arr = getattr(expected, field_name)
        if (
            not isinstance(got_arr, np.ndarray)
            or got_arr.shape != want_arr.shape
            or not bool(np.allclose(got_arr, want_arr, rtol=rel_tol, atol=abs_tol))
        ):
            _fail(f"forged profile field {field_name}", "FORGED_OR_MISMATCHED_RECORD")
    return expected


__all__ = [
    "AssembledClub",
    "ClubAssemblyError",
    "ClubBuildLike",
    "GripSpecLike",
    "HeadSpecLike",
    "HoselSpecLike",
    "MAX_METADATA_DEPTH",
    "MAX_VERIFY_ATOL",
    "MAX_VERIFY_RTOL",
    "OZ_IN_TO_KG_M",
    "SW_A0_KG_M",
    "SW_FULCRUM_M",
    "SW_POINT_STEP_KG_M",
    "ShaftProfileLike",
    "assemble",
    "verify_assembled_club",
]
