"""Failing-first Band 2 TDD & DbC suite for WP3 N-link shaft discretizer (#18002)."""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.club_data.shaft_discretizer import (
    CANTILEVER_BETA1,
    MAX_LINKS,
    DiscretizedShaft,
    ShaftDiscretizationError,
    discretize_shaft,
    evaluate_convergence_gate as gate,
)

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[3]
SRC_PATH = _ROOT / "src/shared/python/club_data/shaft_discretizer.py"
FORBIDDEN = {"parametric_schema", "club_fitting", "simulation_backends"}
FORBIDDEN |= {"ui", "gui_pkg"}


@dataclass(frozen=True)
class _Club:
    build_id: str
    trimmed_length_m: float
    s_m: np.ndarray
    ei_nm2: np.ndarray
    gj_nm2: np.ndarray
    rho_lin_kg_m: np.ndarray
    shaft_mass_kg: float
    moi_butt_kg_m2: float
    moi_head_butt_kg_m2: float


def _make_club(
    *, ei_butt: float = 48.0, ei_tip: float = 48.0, rho_tip: float = 0.060
) -> _Club:
    L, rho_butt = 1.10, 0.060
    s = np.linspace(0.0, L, 21, dtype=np.float64)
    ei = ei_butt + (ei_tip - ei_butt) * s / L
    rho = rho_butt + (rho_tip - rho_butt) * s / L
    mass = 0.5 * L * (rho_butt + rho_tip)
    i_shaft = (L**3 / 12.0) * (rho_butt + 3.0 * rho_tip)
    i_head = 0.200 * L**2
    return _Club("bench", L, s, ei, 0.75 * ei, rho, mass, i_shaft + i_head, i_head)


def _metrics(d: DiscretizedShaft, force_n: float = 10.0) -> tuple[float, float]:
    a = np.array([lk.s_start_m + 0.5 * lk.length_m for lk in d.links])
    xcg = np.array([lk.x_cg_m for lk in d.links])
    m = np.array([lk.mass_kg for lk in d.links])
    icg = np.array([lk.i_cg_kg_m2 for lk in d.links])
    kb = np.array([lk.k_bend_nm_rad for lk in d.links])
    delta_tip = float(force_n * np.sum(((d.length_m - a) ** 2) / kb))
    jy = np.tril(xcg[:, None] - a[None, :])
    jphi = np.tril(np.ones((d.n_links, d.n_links)))
    m_mat = jy.T @ (m[:, None] * jy) + jphi.T @ (icg[:, None] * jphi)
    inv_sqrt_k = 1.0 / np.sqrt(kb)
    a_mat = (inv_sqrt_k[:, None] * m_mat) * inv_sqrt_k[None, :]
    return delta_tip, 1.0 / math.sqrt(float(np.linalg.eigvalsh(a_mat)[-1]))


@pytest.mark.parametrize("tapered", [False, True])
@pytest.mark.parametrize("n_links", [1, 2, 4, 8, 12])
def test_exact_mass_com_and_inertia_conservation(tapered: bool, n_links: int) -> None:
    club = _make_club(ei_tip=22.0, rho_tip=0.045) if tapered else _make_club()
    disc = discretize_shaft(club, n_links)
    m_sum = sum(lk.mass_kg for lk in disc.links)
    x_cg = sum(lk.mass_kg * lk.x_cg_m for lk in disc.links) / m_sum
    i_butt = sum(lk.i_cg_kg_m2 + lk.mass_kg * lk.x_cg_m**2 for lk in disc.links)
    r0, r1 = club.rho_lin_kg_m[0], club.rho_lin_kg_m[-1]
    expected_cg = (club.trimmed_length_m / 3.0) * ((r0 + 2.0 * r1) / (r0 + r1))
    assert len(disc.links) == n_links
    assert math.isclose(m_sum, club.shaft_mass_kg, rel_tol=1e-12)
    assert math.isclose(x_cg, expected_cg, rel_tol=1e-12)
    butt_moi = club.moi_butt_kg_m2 - club.moi_head_butt_kg_m2
    assert math.isclose(i_butt, butt_moi, rel_tol=1e-12)
    assert all(lk.i_cg_kg_m2 > 0.0 and lk.k_bend_nm_rad > 0.0 for lk in disc.links)
    total_c = sum(1.0 / lk.k_bend_nm_rad for lk in disc.links)
    e0, e1 = float(club.ei_nm2[0]), float(club.ei_nm2[-1])
    exact_c = club.trimmed_length_m / e0
    if e0 != e1:
        exact_c = club.trimmed_length_m * math.log(e1 / e0) / (e1 - e0)
    assert math.isclose(total_c, exact_c, rel_tol=1e-9)


def test_cantilever_static_and_modal_convergence() -> None:
    ei, rho, length_m, force_n = 48.0, 0.060, 1.10, 10.0
    club = _make_club()
    delta_exact = force_n * length_m**3 / (3.0 * ei)
    omega_exact = (CANTILEVER_BETA1**2) * math.sqrt(ei / (rho * length_m**4))
    d4, w4 = _metrics(discretize_shaft(club, 4), force_n)
    d12, w12 = _metrics(discretize_shaft(club, 12), force_n)
    err_d4, err_d12 = [abs(v - delta_exact) / delta_exact for v in (d4, d12)]
    err_w4, err_w12 = [abs(v - omega_exact) / omega_exact for v in (w4, w12)]
    assert err_d4 <= 0.05 and err_d12 <= 0.005 and err_d12 < err_d4
    assert err_w4 <= 0.05 and err_w12 <= 0.005 and err_w12 < err_w4
    length, cells = club.trimmed_length_m, 200_000
    x = (np.arange(cells) + 0.5) * length / cells
    tapered = _make_club(ei_butt=72.0, ei_tip=26.0)
    ei_x = np.interp(x, tapered.s_m, tapered.ei_nm2)
    exact = 10.0 * float(np.sum((length - x) ** 2 / ei_x)) * length / cells
    d_tip = lambda k: _metrics(discretize_shaft(tapered, k))[0]  # noqa: E731
    err = [abs(d_tip(k) / exact - 1.0) for k in (4, 12, 24)]
    assert err[0] <= 0.05 and err[1] <= 0.005
    assert err[1] / err[2] == pytest.approx(4.0, rel=0.1)


def test_i_cg_moi_domain_and_grip_residual_contracts() -> None:
    disc = discretize_shaft(_make_club(rho_tip=0.060), MAX_LINKS)
    for lk in disc.links:
        seg_moi = lk.mass_kg * lk.length_m**2 / 12.0
        assert math.isclose(lk.i_cg_kg_m2, seg_moi, rel_tol=1e-12)
    base = _make_club()
    gripped = replace(base, moi_butt_kg_m2=base.moi_butt_kg_m2 + 0.05 * 0.26**2 / 3.0)
    assert discretize_shaft(gripped, 4) == discretize_shaft(base, 4)
    for bad in (
        replace(base, shaft_mass_kg=base.shaft_mass_kg * 1.001),
        replace(base, moi_butt_kg_m2=base.moi_butt_kg_m2 * 0.999),
        replace(base, moi_butt_kg_m2=base.moi_head_butt_kg_m2),
        replace(base, moi_butt_kg_m2=0.5 * base.moi_head_butt_kg_m2),
        replace(base, moi_butt_kg_m2=50.0),
    ):
        with pytest.raises(ShaftDiscretizationError) as exc:
            discretize_shaft(bad, 4)
        assert exc.value.code == "CONSERVATION_MISMATCH"


def test_gate_is_scale_free_and_flags_rank_flip() -> None:
    drift = gate({"A": 2e-15}, {"A": 1e-15})
    assert not drift.passed and drift.observed_max_rel_diff == pytest.approx(1.0)
    assert gate({"A": 2e-200, "B": 1e-200}, {"A": 1e-200, "B": 2e-200}).rank_flipped
    assert gate({"A": 0.0}, {"A": 0.0}).passed and not gate({"A": 1.0}, {"A": 0}).passed
    n4 = {"A": 100.0, "B": 98.0, "C": 90.0}
    ok = gate(n4, {"A": 101.0, "B": 99.0, "C": 91.0})
    assert ok.passed is True and ok.rank_flipped is False and ok.flipped_pairs == ()
    flipped = gate(n4, {"A": 97.5, "B": 99.0, "C": 90.5})
    assert flipped.passed is False and flipped.rank_flipped is True
    assert ("A", "B") in flipped.flipped_pairs


@pytest.mark.parametrize("bad", [True, math.nan, math.inf, 10**400, "1.1", None, 1e120])
def test_non_numeric_values_refused(bad: object) -> None:
    codes = {"BOOL_AS_NUMERIC", "NON_FINITE_PROPERTY", "INVALID_GATE_INPUT"}
    for call in (
        lambda: discretize_shaft(replace(_make_club(), trimmed_length_m=bad), 4),  # type: ignore[arg-type]
        lambda: discretize_shaft(replace(_make_club(), s_m=[0.0, bad]), 4),  # type: ignore[arg-type]
        lambda: gate({"A": bad}, {"A": 1.0}),  # type: ignore[dict-item]
        lambda: gate({"A": 1.0}, {"A": 1.0}, max_rel_diff=bad),  # type: ignore[arg-type]
    ):
        with pytest.raises(ShaftDiscretizationError) as exc:
            call()
        assert exc.value.code in codes


@pytest.mark.parametrize(
    ("bad_n", "expected_code"),
    [
        (True, "BOOL_AS_NUMERIC"),
        (np.bool_(True), "BOOL_AS_NUMERIC"),
        (0, "INVALID_LINK_COUNT"),
        (MAX_LINKS + 1, "INVALID_LINK_COUNT"),
    ],
)
def test_invalid_n_links_refused(bad_n: object, expected_code: str) -> None:
    with pytest.raises(ShaftDiscretizationError) as exc:
        discretize_shaft(_make_club(), bad_n)  # type: ignore[arg-type]
    assert exc.value.code == expected_code


@pytest.mark.parametrize("bad_id", ["", "   ", None, 123])
def test_build_id_must_be_non_empty_str(bad_id: object) -> None:
    with pytest.raises(ShaftDiscretizationError) as exc:
        discretize_shaft(replace(_make_club(), build_id=bad_id), 4)  # type: ignore[arg-type]
    assert exc.value.code == "INVALID_BUILD_ID"


def test_invalid_physics_and_payload_guards() -> None:
    base = _make_club()
    nan_ei = base.ei_nm2.copy()
    nan_ei[3] = math.nan
    with pytest.raises(ShaftDiscretizationError) as exc_nan:
        discretize_shaft(replace(base, ei_nm2=nan_ei), 4)
    assert exc_nan.value.code == "NON_FINITE_PROPERTY"
    neg_rho = base.rho_lin_kg_m.copy()
    neg_rho[2] = -0.01
    with pytest.raises(ShaftDiscretizationError) as exc_neg:
        discretize_shaft(replace(base, rho_lin_kg_m=neg_rho), 4)
    assert exc_neg.value.code == "NON_POSITIVE_PHYSICS"
    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic
    with pytest.raises(ShaftDiscretizationError) as exc_cyc:
        gate(cyclic, cyclic)  # type: ignore[arg-type]
    assert exc_cyc.value.code == "CYCLIC_OR_DEEP_PAYLOAD"
    shared: dict[str, float] = {"v": 1.0}
    with pytest.raises(ShaftDiscretizationError) as exc_dag:
        gate({"x": shared, "y": shared}, {"x": 1.0, "y": 2.0})  # type: ignore[dict-item]
    assert exc_dag.value.code == "INVALID_GATE_INPUT"


def test_ast_downward_only_imports_and_no_assert_or_print() -> None:
    tree = ast.parse(SRC_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        assert not isinstance(node, ast.Assert), "bare assert forbidden under python -O"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "print", "print() forbidden; use logging"
        if isinstance(node, ast.ImportFrom):
            assert not (FORBIDDEN & set((node.module or "").split(".")))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not (FORBIDDEN & set(alias.name.split(".")))
