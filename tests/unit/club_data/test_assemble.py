"""Failing-first TDD & DbC suite for WP2 pure assemble() (UpstreamDrift#18001)."""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.club_data.assemble import (
    SW_A0_KG_M,
    SW_FULCRUM_M,
    SW_POINT_STEP_KG_M,
    AssembledClub,
    ClubAssemblyError,
    assemble,
    verify_assembled_club,
)

try:
    from src.shared.python.club_data.parametric_schema import (
        ClubBuild,
        GripSpec,
        HeadSpec,
        HoselSpec,
        ShaftProfileSpec,
    )
except ImportError:

    @dataclass(frozen=True)
    class ShaftProfileSpec:  # type: ignore[no-redef]
        """WP1-compatible synthetic shaft profile input."""

        raw_length_m: float
        s_m: np.ndarray
        ei_nm2: np.ndarray
        gj_nm2: np.ndarray
        rho_lin_kg_m: np.ndarray

    @dataclass(frozen=True)
    class GripSpec:  # type: ignore[no-redef]
        """WP1-compatible synthetic grip input."""

        mass_kg: float
        length_m: float

    @dataclass(frozen=True)
    class HeadSpec:  # type: ignore[no-redef]
        """WP1-compatible synthetic clubhead input."""

        mass_kg: float
        moi_cg_kg_m2: float
        cg_offset_along_shaft_m: float

    @dataclass(frozen=True)
    class HoselSpec:  # type: ignore[no-redef]
        """WP1-compatible synthetic hosel input."""

        insertion_depth_m: float

    @dataclass(frozen=True)
    class ClubBuild:  # type: ignore[no-redef]
        """WP1-compatible synthetic club build input."""

        build_id: str
        shaft: ShaftProfileSpec
        grip: GripSpec
        head: HeadSpec
        hosel: HoselSpec
        butt_trim_m: float = 0.0
        tip_trim_m: float = 0.0
        metadata: dict[str, Any] = field(default_factory=dict)


ASSEMBLE_SRC = (
    Path(__file__).resolve().parents[3] / "src/shared/python/club_data/assemble.py"
)
pytestmark = pytest.mark.unit


def _make_uniform_build(
    *,
    raw_length_m: float = 1.20,
    butt_trim_m: float = 0.0,
    tip_trim_m: float = 0.0,
    rho_lin: float = 0.065,
    grip_mass_kg: float = 0.0,
    grip_length_m: float = 0.0,
    head_mass_kg: float = 0.0,
    head_moi_cg_kg_m2: float = 0.0,
    hosel_insertion_m: float = 0.0,
    head_cg_offset_m: float = 0.0,
    metadata: dict[str, Any] | None = None,
) -> ClubBuild:
    s = np.array([0.0, 0.5 * raw_length_m, raw_length_m], dtype=np.float64)
    return ClubBuild(
        build_id="test_uniform",
        shaft=ShaftProfileSpec(
            raw_length_m=raw_length_m,
            s_m=s,
            ei_nm2=np.full_like(s, 46.0),
            gj_nm2=np.full_like(s, 18.0),
            rho_lin_kg_m=np.full_like(s, rho_lin),
        ),
        grip=GripSpec(mass_kg=grip_mass_kg, length_m=grip_length_m),
        head=HeadSpec(
            mass_kg=head_mass_kg,
            moi_cg_kg_m2=head_moi_cg_kg_m2,
            cg_offset_along_shaft_m=head_cg_offset_m,
        ),
        hosel=HoselSpec(insertion_depth_m=hosel_insertion_m),
        butt_trim_m=butt_trim_m,
        tip_trim_m=tip_trim_m,
        metadata={} if metadata is None else metadata,
    )


def test_uniform_rod_exact_mass_balance_and_moi() -> None:
    """Uniform trimmed rod satisfies M = rho*L, x_cg = L/2, I_butt = (1/3)*M*L^2."""
    club = assemble(
        _make_uniform_build(
            raw_length_m=1.20, butt_trim_m=0.10, tip_trim_m=0.10, rho_lin=0.080
        )
    )
    length, expected_m = 1.00, 0.080
    assert isinstance(club, AssembledClub)
    assert club.trimmed_length_m == pytest.approx(length, rel=1e-12, abs=1e-12)
    assert club.s_m[0] == pytest.approx(0.0, abs=1e-15)
    assert club.s_m[-1] == pytest.approx(length, rel=1e-12, abs=1e-12)
    assert club.total_mass_kg == pytest.approx(expected_m, rel=1e-12, abs=1e-12)
    assert club.balance_point_m == pytest.approx(0.5 * length, rel=1e-12, abs=1e-12)
    assert club.moi_butt_kg_m2 == pytest.approx(
        (1.0 / 3.0) * expected_m * length**2, rel=1e-12, abs=1e-12
    )


def test_parallel_axis_theorem_head_mass_contribution() -> None:
    """Head mass at x_head adds exact I_head_cg + m_head * x_head^2 to I_butt."""
    bare = assemble(_make_uniform_build(raw_length_m=1.0, rho_lin=0.065))
    m_h, i_cg, x_h = 0.200, 0.00028, 1.0 - 0.03 + 0.01
    loaded = assemble(
        _make_uniform_build(
            raw_length_m=1.0,
            rho_lin=0.065,
            head_mass_kg=m_h,
            head_moi_cg_kg_m2=i_cg,
            hosel_insertion_m=0.03,
            head_cg_offset_m=0.01,
        )
    )
    expected = i_cg + m_h * (x_h**2)
    assert loaded.moi_head_butt_kg_m2 == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert loaded.moi_butt_kg_m2 - bare.moi_butt_kg_m2 == pytest.approx(
        expected, rel=1e-12, abs=1e-12
    )


def test_purity_immutability_and_determinism() -> None:
    """assemble() never mutates ClubBuild, is repeatable, and returns frozen DTO."""
    build = _make_uniform_build(
        raw_length_m=1.15,
        butt_trim_m=0.05,
        head_mass_kg=0.200,
        grip_mass_kg=0.050,
        grip_length_m=0.26,
    )
    snapshot = copy.deepcopy(build)
    first, second = assemble(build), assemble(build)
    assert first == second
    assert np.array_equal(build.shaft.s_m, snapshot.shaft.s_m)
    assert first.s_m.flags.writeable is False
    with pytest.raises(AttributeError):
        first.total_mass_kg = 999.0  # type: ignore[misc]


@pytest.mark.parametrize(
    ("butt_trim", "tip_trim", "expected_code"),
    [
        (0.60, 0.60, "TRIM_EXCEEDS_LENGTH"),
        (0.80, 0.50, "TRIM_EXCEEDS_LENGTH"),
        (-0.01, 0.0, "NEGATIVE_TRIM"),
        (0.0, -0.02, "NEGATIVE_TRIM"),
    ],
)
def test_trim_limit_and_negative_trim_refused(
    butt_trim: float, tip_trim: float, expected_code: str
) -> None:
    """Zero/negative trimmed lengths and negative trims fail closed with codes."""
    build = _make_uniform_build(
        raw_length_m=1.20, butt_trim_m=butt_trim, tip_trim_m=tip_trim, head_mass_kg=0.20
    )
    with pytest.raises(ClubAssemblyError) as exc_info:
        assemble(build)
    assert exc_info.value.code == expected_code


def test_swingweight_monotonicity_calibration_and_bounds() -> None:
    """Head mass increases M_14 and sw_points; out-of-range emits <A0 and >G9."""
    light = assemble(
        _make_uniform_build(
            raw_length_m=1.143,
            rho_lin=0.060,
            grip_mass_kg=0.050,
            grip_length_m=0.26,
            head_mass_kg=0.190,
        )
    )
    heavy = assemble(
        _make_uniform_build(
            raw_length_m=1.143,
            rho_lin=0.060,
            grip_mass_kg=0.050,
            grip_length_m=0.26,
            head_mass_kg=0.210,
        )
    )
    assert heavy.moment_14in_kg_m > light.moment_14in_kg_m
    assert heavy.sw_points > light.sw_points
    expected_m14 = heavy.total_mass_kg * (heavy.balance_point_m - SW_FULCRUM_M)
    assert heavy.moment_14in_kg_m == pytest.approx(expected_m14, rel=1e-12, abs=1e-12)
    assert heavy.sw_points == pytest.approx(
        (expected_m14 - SW_A0_KG_M) / SW_POINT_STEP_KG_M, rel=1e-12, abs=1e-12
    )
    assert (
        assemble(_make_uniform_build(raw_length_m=0.40, rho_lin=0.02)).swingweight_code
        == "<A0"
    )
    assert (
        assemble(
            _make_uniform_build(raw_length_m=1.30, rho_lin=0.10, head_mass_kg=0.45)
        ).swingweight_code
        == ">G9"
    )


def test_synthetic_tapered_bench_fixture_and_forged_verifier() -> None:
    """Synthetic tapered bench driver matches exact quadrature; forged records fail."""
    build = ClubBuild(
        build_id="synthetic_bench_driver_stiff",
        shaft=ShaftProfileSpec(
            raw_length_m=1.1684,
            s_m=np.array([0.0, 0.30, 0.70, 1.1684], dtype=np.float64),
            ei_nm2=np.array([72.0, 60.0, 42.0, 26.0], dtype=np.float64),
            gj_nm2=np.array([30.0, 25.0, 19.0, 14.0], dtype=np.float64),
            rho_lin_kg_m=np.array([0.070, 0.064, 0.054, 0.044], dtype=np.float64),
        ),
        grip=GripSpec(mass_kg=0.050, length_m=0.2667),
        head=HeadSpec(
            mass_kg=0.200, moi_cg_kg_m2=0.00045, cg_offset_along_shaft_m=0.015
        ),
        hosel=HoselSpec(insertion_depth_m=0.03175),
        butt_trim_m=0.0254,
        tip_trim_m=0.0,
        metadata={"provenance": "synthetic", "archetype": "bench_driver"},
    )
    club = assemble(build)
    assert club.trimmed_length_m == pytest.approx(1.143, rel=1e-12)
    assert club.s_m.tolist() == pytest.approx([0.0, 0.2746, 0.6746, 1.143], rel=1e-12)
    assert club.ei_nm2[1] == 60.0 and club.ei_nm2[2] == 42.0
    assert club.swingweight_code == "D2"
    assert club.total_mass_kg == pytest.approx(0.3148800516, rel=1e-12)
    assert club.balance_point_m == pytest.approx(0.845218022664306, rel=1e-12)
    assert club.moi_butt_kg_m2 == pytest.approx(0.280321836517058, rel=1e-12)
    assert verify_assembled_club(build, club) == club

    tampered_ei = club.ei_nm2.copy()
    tampered_ei[0] += 5.0
    tampered_ei.flags.writeable = False
    for forged in (
        replace(club, sw_points=club.sw_points + 2.5),
        replace(club, swingweight_code="G9"),
        replace(club, ei_nm2=tampered_ei),
    ):
        with pytest.raises(ClubAssemblyError) as exc:
            verify_assembled_club(build, forged)
        assert exc.value.code == "FORGED_OR_MISMATCHED_RECORD"


def test_edge_cases_bool_nan_overflow_negative_mass_and_cyclic_metadata() -> None:
    """Bool, NaN/inf/overflow, non-positive mass, bad profile, and cycles fail closed."""
    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    deep: dict[str, Any] = {}
    cur = deep
    for _ in range(18):
        cur["c"] = {}
        cur = cur["c"]
    base = _make_uniform_build()
    cases: list[tuple[ClubBuild, str]] = [
        (_make_uniform_build(butt_trim_m=True), "INVALID_NUMERIC_TYPE"),  # type: ignore[arg-type]
        (_make_uniform_build(head_mass_kg=np.bool_(True)), "INVALID_NUMERIC_TYPE"),  # type: ignore[arg-type]
        (
            replace(
                base, shaft=replace(base.shaft, ei_nm2=np.array([True, True, True]))
            ),
            "INVALID_NUMERIC_TYPE",
        ),
        (_make_uniform_build(head_mass_kg=float("nan")), "NON_FINITE_VALUE"),
        (_make_uniform_build(head_mass_kg=float("inf")), "NON_FINITE_VALUE"),
        (_make_uniform_build(head_mass_kg=10**400), "NON_FINITE_VALUE"),  # type: ignore[arg-type]
        (_make_uniform_build(head_mass_kg=-0.05), "NON_POSITIVE_MASS"),
        (_make_uniform_build(rho_lin=0.0), "NON_POSITIVE_MASS"),
        (
            replace(
                base, shaft=replace(base.shaft, ei_nm2=np.array([40.0, 0.0, 30.0]))
            ),
            "INVALID_PROFILE_VALUE",
        ),
        (
            _make_uniform_build(head_mass_kg=0.20, metadata=cyclic),
            "CYCLIC_OR_DEEP_PAYLOAD",
        ),
        (
            _make_uniform_build(head_mass_kg=0.20, metadata=deep),
            "CYCLIC_OR_DEEP_PAYLOAD",
        ),
    ]
    for probe, expected_code in cases:
        with pytest.raises(ClubAssemblyError) as exc:
            assemble(probe)
        assert exc.value.code == expected_code

    club = assemble(_make_uniform_build(butt_trim_m=-0.0, head_mass_kg=-0.0))
    assert not np.signbit(club.s_m[0]) and not np.signbit(club.moi_head_butt_kg_m2)


def test_knot_aligned_trims_preserve_strictly_increasing_station_grid() -> None:
    """Knot-aligned tip or butt trims never emit duplicate or non-increasing stations."""
    knots = np.array([0.0, 0.3, 0.6, 1.0414], dtype=np.float64)
    shaft = ShaftProfileSpec(
        raw_length_m=1.0414,
        s_m=knots,
        ei_nm2=np.array([72.0, 60.0, 42.0, 26.0], dtype=np.float64),
        gj_nm2=np.array([30.0, 25.0, 19.0, 14.0], dtype=np.float64),
        rho_lin_kg_m=np.array([0.070, 0.064, 0.054, 0.044], dtype=np.float64),
    )
    build = ClubBuild(
        build_id="knot_aligned_repro",
        shaft=shaft,
        grip=GripSpec(mass_kg=0.050, length_m=0.2667),
        head=HeadSpec(
            mass_kg=0.200, moi_cg_kg_m2=0.00045, cg_offset_along_shaft_m=0.015
        ),
        hosel=HoselSpec(insertion_depth_m=0.03175),
        butt_trim_m=0.09525,
        tip_trim_m=0.4414,
    )
    club = assemble(build)
    assert bool(np.all(np.diff(club.s_m) > 0.0))
    assert club.s_m[0] == 0.0
    assert club.s_m[-1] == club.trimmed_length_m
    assert club.s_m.tolist() == pytest.approx([0.0, 0.20475, 0.50475], rel=1e-12)

    quarter_in = 0.00635
    for knot in (0.3, 0.6):
        tip_at_knot = 1.0414 - knot
        for step in range(1, 35):
            butt = step * quarter_in
            if butt + tip_at_knot >= 1.0414 - 0.05:
                continue
            swept = assemble(replace(build, butt_trim_m=butt, tip_trim_m=tip_at_knot))
            assert bool(np.all(np.diff(swept.s_m) > 0.0))
            assert swept.s_m.size == swept.ei_nm2.size == swept.gj_nm2.size
        for step in range(1, 35):
            tip = step * quarter_in
            if knot + tip >= 1.0414 - 0.05:
                continue
            swept = assemble(replace(build, butt_trim_m=knot, tip_trim_m=tip))
            assert bool(np.all(np.diff(swept.s_m) > 0.0))
            assert swept.s_m.size == swept.rho_lin_kg_m.size


def test_verify_assembled_club_rejects_excessive_tolerances() -> None:
    """verify_assembled_club fails closed when caller passes permissive tolerances."""
    build = _make_uniform_build(raw_length_m=1.10, head_mass_kg=0.20)
    club = assemble(build)
    doubled = replace(club, moi_butt_kg_m2=2.0 * club.moi_butt_kg_m2)
    for kwargs in (
        {"rtol": 10.0},
        {"rtol": 0.5},
        {"atol": 1.0},
        {"rtol": -1e-6},
        {"atol": -1e-6},
        {"rtol": float("nan")},
        {"atol": float("inf")},
    ):
        with pytest.raises(ClubAssemblyError) as exc:
            verify_assembled_club(build, doubled, **kwargs)
        assert exc.value.code in ("INVALID_PROFILE_VALUE", "NON_FINITE_VALUE")
    with pytest.raises(ClubAssemblyError) as exc:
        verify_assembled_club(build, club, rtol=True)  # type: ignore[arg-type]
    assert exc.value.code == "INVALID_NUMERIC_TYPE"


def test_no_bare_assert_or_print_in_assemble_source() -> None:
    """AST hygiene gate: assemble.py has zero assert or print()."""
    tree = ast.parse(ASSEMBLE_SRC.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        assert not isinstance(node, ast.Assert), "Bare assert forbidden in src/"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "print", "print() forbidden in src/; use logging"
