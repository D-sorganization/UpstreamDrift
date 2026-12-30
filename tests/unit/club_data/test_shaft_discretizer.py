"""Failing-first Band 2 TDD & DbC suite for WP3 N-link shaft discretizer (#18002)."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.club_data.assemble import AssembledClub
from src.shared.python.club_data.shaft_discretizer import CANTILEVER_BETA1, MAX_LINKS
from src.shared.python.club_data.shaft_discretizer import (
    DiscretizedShaft,
    ShaftDiscretizationError,
)
from src.shared.python.club_data.shaft_discretizer import discretize_shaft
from src.shared.python.club_data.shaft_discretizer import (
    evaluate_convergence_gate as gate,
)

_ROOT = Path(__file__).resolve().parents[3]
SRC_PATH = _ROOT / "src/shared/python/club_data/shaft_discretizer.py"
FORBIDDEN = {
    "parametric_schema",
    "club_fitting",
    "simulation_backends",
    "ui",
    "gui_pkg",
}


def _make_club(
    *,
    length_m: float = 1.10,
    ei_butt: float = 48.0,
    ei_tip: float = 48.0,
    gj_butt: float = 36.0,
    gj_tip: float = 36.0,
    rho_butt: float = 0.060,
    rho_tip: float = 0.060,
    n_stations: int = 21,
) -> AssembledClub:
    s = np.linspace(0.0, length_m, n_stations, dtype=np.float64)
    u = s / length_m
    ei = ei_butt + (ei_tip - ei_butt) * u
    gj = gj_butt + (gj_tip - gj_butt) * u
    rho = rho_butt + (rho_tip - rho_butt) * u
    mass = 0.5 * length_m * (rho_butt + rho_tip)
    m1 = (length_m**2 / 6.0) * (rho_butt + 2.0 * rho_tip)
    moi_shaft = (length_m**3 / 12.0) * (rho_butt + 3.0 * rho_tip)
    head_mass = 0.200
    moi_head = head_mass * length_m**2
    balance = (m1 + head_mass * length_m) / (mass + head_mass)
    return AssembledClub(
        "wp3-bench",
        length_m,
        s,
        ei,
        gj,
        rho,
        mass,
        mass + head_mass,
        balance,
        moi_shaft + moi_head,
        moi_head,
    )


def _metrics(d: DiscretizedShaft, force_n: float = 10.0) -> tuple[float, float]:
    n = d.n_links
    a = np.array([lk.s_start_m for lk in d.links], dtype=np.float64)
    xcg = np.array([lk.x_cg_m for lk in d.links], dtype=np.float64)
    m = np.array([lk.mass_kg for lk in d.links], dtype=np.float64)
    icg = np.array([lk.i_cg_kg_m2 for lk in d.links], dtype=np.float64)
    kb = np.array([lk.k_bend_nm_rad for lk in d.links], dtype=np.float64)
    delta_tip = float(force_n * np.sum(((d.length_m - a) ** 2) / kb))
    jy = np.tril(xcg[:, None] - a[None, :])
    jphi = np.tril(np.ones((n, n), dtype=np.float64))
    m_mat = jy.T @ (m[:, None] * jy) + jphi.T @ (icg[:, None] * jphi)
    inv_sqrt_k = 1.0 / np.sqrt(kb)
    a_mat = (inv_sqrt_k[:, None] * m_mat) * inv_sqrt_k[None, :]
    omega_1 = 1.0 / math.sqrt(float(np.linalg.eigvalsh(a_mat)[-1]))
    return delta_tip, omega_1


@pytest.mark.parametrize("tapered", [False, True])
@pytest.mark.parametrize("n_links", [1, 2, 4, 8, 12])
def test_exact_mass_com_and_inertia_conservation(tapered: bool, n_links: int) -> None:
    club = _make_club(
        ei_butt=55.0,
        ei_tip=22.0 if tapered else 55.0,
        rho_butt=0.075,
        rho_tip=0.045 if tapered else 0.075,
    )
    disc = discretize_shaft(club, n_links)
    assert len(disc.links) == n_links
    m_sum = sum(lk.mass_kg for lk in disc.links)
    x_cg = sum(lk.mass_kg * lk.x_cg_m for lk in disc.links) / m_sum
    i_butt = sum(lk.i_cg_kg_m2 + lk.mass_kg * lk.x_cg_m**2 for lk in disc.links)
    r0, r1 = club.rho_lin_kg_m[0], club.rho_lin_kg_m[-1]
    expected_cg = (club.trimmed_length_m / 3.0) * ((r0 + 2.0 * r1) / (r0 + r1))
    expected_i_butt = club.moi_butt_kg_m2 - club.moi_head_butt_kg_m2
    assert math.isclose(m_sum, club.shaft_mass_kg, rel_tol=1e-12)
    assert math.isclose(x_cg, expected_cg, rel_tol=1e-12)
    assert math.isclose(i_butt, expected_i_butt, rel_tol=1e-12)
    assert all(lk.i_cg_kg_m2 > 0.0 and lk.k_bend_nm_rad > 0.0 for lk in disc.links)


def test_cantilever_static_deflection_and_modal_convergence() -> None:
    ei, rho, length_m, force_n = 48.0, 0.060, 1.10, 10.0
    club = _make_club(
        length_m=length_m, ei_butt=ei, ei_tip=ei, rho_butt=rho, rho_tip=rho
    )
    delta_exact = force_n * length_m**3 / (3.0 * ei)
    omega_exact = (CANTILEVER_BETA1**2) * math.sqrt(ei / (rho * length_m**4))
    d4, w4 = _metrics(discretize_shaft(club, 4), force_n)
    d12, w12 = _metrics(discretize_shaft(club, 12), force_n)
    err_d4, err_d12 = [abs(v - delta_exact) / delta_exact for v in (d4, d12)]
    err_w4, err_w12 = [abs(v - omega_exact) / omega_exact for v in (w4, w12)]
    assert err_d4 <= 0.05 and err_d12 <= 0.005 and err_d12 < err_d4
    assert err_w4 <= 0.05 and err_w12 <= 0.005 and err_w12 < err_w4


def test_convergence_gate_passes_and_flags_rank_flip() -> None:
    ok = gate(
        {"A": 100.0, "B": 95.0, "C": 90.0},
        {"A": 101.0, "B": 96.0, "C": 91.0},
        max_rel_diff=0.05,
    )
    assert ok.passed is True and ok.rank_flipped is False and ok.flipped_pairs == ()
    flipped = gate(
        {"A": 100.0, "B": 98.0, "C": 90.0},
        {"A": 97.5, "B": 99.0, "C": 90.5},
        max_rel_diff=0.05,
    )
    assert flipped.passed is False and flipped.rank_flipped is True
    assert ("A", "B") in flipped.flipped_pairs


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


def test_invalid_physics_and_cyclic_payload_guards() -> None:
    base = _make_club()
    nan_ei = base.ei_nm2.copy()
    nan_ei[3] = math.nan
    with pytest.raises(ShaftDiscretizationError) as exc_nan:
        discretize_shaft(AssembledClub(**{**base.__dict__, "ei_nm2": nan_ei}), 4)
    assert exc_nan.value.code == "NON_FINITE_PROPERTY"
    neg_rho = base.rho_lin_kg_m.copy()
    neg_rho[2] = -0.01
    with pytest.raises(ShaftDiscretizationError) as exc_neg:
        discretize_shaft(AssembledClub(**{**base.__dict__, "rho_lin_kg_m": neg_rho}), 4)
    assert exc_neg.value.code == "NON_POSITIVE_PHYSICS"
    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic
    with pytest.raises(ShaftDiscretizationError) as exc_cyc:
        gate(cyclic, cyclic)  # type: ignore[arg-type]
    assert exc_cyc.value.code == "CYCLIC_OR_DEEP_PAYLOAD"


def test_ast_downward_only_imports_and_no_assert_or_print() -> None:
    tree = ast.parse(SRC_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        assert not isinstance(node, ast.Assert), "bare assert forbidden under python -O"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "print", "print() forbidden; use logging"
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not (FORBIDDEN & set(alias.name.split(".")))
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not (FORBIDDEN & set(node.module.split(".")))
