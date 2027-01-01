"""Equations-of-motion report and mutation tests (issue #18302, E1).

The mutation tests inject a changed mass, a flipped Coriolis sign, a genuinely
workless (zero-power) quadratic velocity error and hidden damping. The velocity
mutations are applied consistently to every branch, including Euler-Lagrange,
so cross-formalism agreement alone stays silent: the physical invariants
(power balance, velocity homogeneity, energy rate) reject the sign flip and
damping, and the Christoffel vector recomputed from the mass matrix rejects
every velocity-term mutation, including the zero-power error the invariants
cannot see.
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
import sympy as sp

from src.shared.python.eom_report import (
    LATEX_FILE,
    PDF_FILE,
    SYNTHETIC_PARAMETERS,
    SYNTHETIC_STATE,
    TEXT_FILE,
    EquationSet,
    OutputKind,
    PdfToolchainError,
    build_equations,
    build_report,
    compile_pdf,
    evaluate_expressions,
    latex_expression,
    mutation_gate,
    verify_equations,
    with_added_damping,
    with_flipped_coriolis,
    with_mass_typo,
    with_workless_error,
    write_report,
)
from src.shared.python.eom_report.report import (
    KANE_NAMES,
    LAGRANGE_NAMES,
    NEWTON_EULER_NAMES,
    TREE_NAMES,
    main,
)
from src.shared.python.eom_report.verify import _with_velocity_term

pytestmark = pytest.mark.unit
PRINTED_NAMES = (*TREE_NAMES, *LAGRANGE_NAMES, *NEWTON_EULER_NAMES, *KANE_NAMES)
_TINY_SCALE = sp.Rational(1, 10**12)
_CROSS_FORMALISM_FAILURES = {
    "lagrange_euler_identity",
    "newton_euler_matches_lagrange",
    "kane_matches_lagrange",
}


def _scaled(eqs: EquationSet, factor: sp.Rational) -> EquationSet:
    """Scale every expression in the set, keeping it internally consistent."""
    lag = eqs.lagrange
    lagrange = replace(
        lag,
        kinetic=factor * lag.kinetic,
        potential=factor * lag.potential,
        mass_matrix=factor * lag.mass_matrix,
        coriolis=factor * lag.coriolis,
        gravity=factor * lag.gravity,
        residual=factor * lag.residual,
        euler_lagrange=factor * lag.euler_lagrange,
    )
    newton_euler = replace(
        eqs.newton_euler,
        elbow_force=factor * eqs.newton_euler.elbow_force,
        joint_torque=factor * eqs.newton_euler.joint_torque,
        residual=factor * eqs.newton_euler.residual,
    )
    kane = replace(
        eqs.kane,
        active=factor * eqs.kane.active,
        inertia=factor * eqs.kane.inertia,
        residual=factor * eqs.kane.residual,
    )
    return replace(eqs, lagrange=lagrange, newton_euler=newton_euler, kane=kane)


@pytest.fixture(scope="module")
def eqs() -> EquationSet:
    return build_equations()


@pytest.fixture(scope="module")
def bundle(eqs: EquationSet):
    return build_report(eqs)


def test_three_formalisms_agree_symbolically(eqs: EquationSet) -> None:
    report = verify_equations(eqs)
    assert report.passed, report.failed()
    assert len(report.checks) == 8


def test_mass_matrix_and_coriolis_match_closed_form(eqs: EquationSet) -> None:
    s, lag = eqs.tree.symbols, eqs.lagrange
    expected_m11 = (
        s.i1
        + s.i2
        + s.m2 * s.l1**2
        + 2 * s.m2 * s.l1 * s.lc2 * sp.cos(s.q2)
        + s.m1 * s.lc1**2
        + s.m2 * s.lc2**2
    )
    expected_m12 = s.i2 + s.m2 * s.lc2**2 + s.m2 * s.l1 * s.lc2 * sp.cos(s.q2)
    expected_c1 = -s.m2 * s.l1 * s.lc2 * s.qd2 * (2 * s.qd1 + s.qd2) * sp.sin(s.q2)
    assert sp.simplify(lag.mass_matrix[0, 0] - expected_m11) == 0
    assert sp.simplify(lag.mass_matrix[0, 1] - expected_m12) == 0
    assert sp.simplify(lag.coriolis[0] - expected_c1) == 0
    assert (
        sp.simplify(lag.coriolis[1] - s.m2 * s.l1 * s.lc2 * s.qd1**2 * sp.sin(s.q2))
        == 0
    )


def test_every_printed_equation_is_the_evaluated_one(bundle, eqs: EquationSet) -> None:
    evaluated = eqs.evaluated()
    assert list(evaluated) == list(PRINTED_NAMES) == list(bundle.values)
    for name, expr in evaluated.items():
        assert f"{name} = {expr}" in bundle.text
        assert latex_expression(expr, eqs.tree.symbols) in bundle.latex


def test_printed_text_reparses_to_evaluated_expression_and_value(
    bundle, eqs: EquationSet
) -> None:
    symbols = eqs.tree.symbols
    point = {**SYNTHETIC_PARAMETERS, **SYNTHETIC_STATE}
    arguments = [point[symbol.name] for symbol in symbols.arg_order]
    for name, expr in eqs.evaluated().items():
        prefix = f"{name} = "
        line = next(row for row in bundle.text.splitlines() if row.startswith(prefix))
        parsed = sp.sympify(line[len(prefix) :], locals=symbols.by_name)
        assert sp.simplify(parsed - expr) == 0
        value = float(sp.lambdify(symbols.arg_order, parsed, "numpy")(*arguments))
        assert value == pytest.approx(bundle.values[name], rel=1e-12, abs=1e-12)


def test_numeric_agreement_at_synthetic_point(bundle) -> None:
    values = bundle.values
    for index in (1, 2):
        tau = SYNTHETIC_STATE[f"tau{index}"]
        assert values[f"E_L{index}"] == pytest.approx(
            values[f"tau_NE{index}"] - tau, abs=1e-10
        )
        assert values[f"E_L{index}"] == pytest.approx(-values[f"K{index}"], abs=1e-10)
        assert values[f"F{index}"] + values[f"Fstar{index}"] == pytest.approx(
            values[f"K{index}"], abs=1e-10
        )


def test_sections_are_labelled_derivation_algorithm_or_restatement(bundle) -> None:
    kinds = {kind.value for kind in OutputKind}
    assert kinds == {"derivation", "algorithm", "restatement"}
    text_headings = re.findall(r"^## (.+) \[(\w+)\]$", bundle.text, flags=re.MULTILINE)
    latex_headings = re.findall(r"\\section\*\{([^}]+) \((\w+)\)\}", bundle.latex)
    assert len(text_headings) == len(latex_headings) >= 6
    assert {kind for _, kind in text_headings} == kinds
    assert [(title, kind.lower()) for title, kind in latex_headings] == text_headings


def test_scope_labels_and_claim_limit(bundle) -> None:
    for phrase in (
        "Flexible shaft: not covered.",
        "Contact: not covered.",
        "Muscle actuation: not covered.",
    ):
        assert phrase in bundle.text and phrase in bundle.latex
    for phrase in (
        "shows consistent algebra only",
        "does not show that the parameters represent a golfer",
    ):
        assert phrase in bundle.text and phrase in bundle.latex
    assert "synthetic" in bundle.text.lower()


def test_clean_harness_passes_and_every_mutation_is_rejected(bundle) -> None:
    assert bundle.verification.passed
    assert all(
        outcome.rejected and outcome.failed_checks for outcome in bundle.mutations
    )


def test_changed_mass_is_rejected(eqs: EquationSet) -> None:
    mutated = with_mass_typo(eqs)
    assert mutated.newton_euler.joint_torque != eqs.newton_euler.joint_torque
    report = verify_equations(mutated)
    assert report.failed() == ("newton_euler_matches_lagrange",)
    check = next(
        item for item in report.checks if item.name == "newton_euler_matches_lagrange"
    )
    assert "nonzero symbolic residual" in check.detail


def test_flipped_coriolis_sign_is_rejected(eqs: EquationSet) -> None:
    mutated = with_flipped_coriolis(eqs)
    for index in range(2):
        assert (
            sp.expand(mutated.lagrange.coriolis[index] + eqs.lagrange.coriolis[index])
            == 0
        )
    assert mutated.lagrange.residual != eqs.lagrange.residual
    assert mutated.lagrange.euler_lagrange != eqs.lagrange.euler_lagrange
    failed = set(verify_equations(mutated).failed())
    assert {"coriolis_power_balance", "energy_conservation_rate"} <= failed
    assert not _CROSS_FORMALISM_FAILURES & failed


def test_workless_error_has_zero_power_and_is_rejected(eqs: EquationSet) -> None:
    mutated = with_workless_error(eqs)
    s = eqs.tree.symbols
    extra = sp.Matrix(
        [
            sp.expand(mutated.lagrange.coriolis[i] - eqs.lagrange.coriolis[i])
            for i in range(2)
        ]
    )
    assert extra != sp.zeros(2, 1)
    assert sp.expand((s.qd.T * extra)[0]) == 0
    assert mutated.lagrange.euler_lagrange != eqs.lagrange.euler_lagrange
    report = verify_equations(mutated)
    failed = set(report.failed())
    assert "coriolis_matches_christoffel_from_mass_matrix" in failed
    assert not _CROSS_FORMALISM_FAILURES & failed


def test_added_damping_is_rejected(eqs: EquationSet) -> None:
    report = verify_equations(with_added_damping(eqs))
    failed = set(report.failed())
    assert {
        "coriolis_power_balance",
        "coriolis_homogeneity",
        "energy_conservation_rate",
        "coriolis_matches_christoffel_from_mass_matrix",
    } <= failed
    assert not _CROSS_FORMALISM_FAILURES & failed


def test_mutation_gate_rejects_all_known_defects(eqs: EquationSet) -> None:
    outcomes = {outcome.name: outcome for outcome in mutation_gate(eqs)}
    assert set(outcomes) == {
        "changed mass in the Newton-Euler branch",
        "flipped Coriolis sign",
        "workless error in the velocity vector",
        "added damping in the velocity vector",
    }
    assert all(outcome.rejected for outcome in outcomes.values())


def test_numeric_tolerances_are_relative_to_term_sizes(eqs: EquationSet) -> None:
    tiny = _scaled(eqs, _TINY_SCALE)
    assert verify_equations(tiny).passed
    s = tiny.tree.symbols
    damping = _TINY_SCALE * sp.Matrix([s.qd1, s.qd2])
    report = verify_equations(_with_velocity_term(tiny, damping))
    failed = set(report.failed())
    assert {
        "coriolis_power_balance",
        "coriolis_homogeneity",
        "energy_conservation_rate",
    } <= failed


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        "3.0",
        None,
        1 + 2j,
        float("nan"),
        float("inf"),
        float("-inf"),
        0.0,
        -1.0,
    ],
)
def test_evaluate_expressions_rejects_invalid_parameter_values(
    eqs: EquationSet, value: object
) -> None:
    with pytest.raises(ValueError):
        evaluate_expressions(eqs, parameters={"m1": value})  # type: ignore[dict-item]


@pytest.mark.parametrize(
    "value", [True, "0.5", None, 1 + 2j, float("nan"), float("inf"), float("-inf")]
)
def test_evaluate_expressions_rejects_invalid_state_values(
    eqs: EquationSet, value: object
) -> None:
    with pytest.raises(ValueError):
        evaluate_expressions(eqs, state={"q1": value})  # type: ignore[dict-item]


def test_evaluate_expressions_rejects_unknown_override_keys(eqs: EquationSet) -> None:
    with pytest.raises(ValueError, match="unknown parameter"):
        evaluate_expressions(eqs, parameters={"typo": 3.0})
    with pytest.raises(ValueError, match="unknown state"):
        evaluate_expressions(eqs, state={"typo": 3.0})
    with pytest.raises(ValueError, match="unknown parameter"):
        evaluate_expressions(eqs, parameters={"q1": 0.5})
    with pytest.raises(ValueError, match="unknown state"):
        evaluate_expressions(eqs, state={"m1": 1.0})


def test_evaluate_expressions_accepts_valid_overrides(eqs: EquationSet) -> None:
    default = evaluate_expressions(eqs)
    values = evaluate_expressions(
        eqs,
        parameters={"m1": 2.0, "g": 9.81},
        state={"q1": 0.0, "tau1": -1.5},
    )
    assert all(math.isfinite(value) for value in values.values())
    assert values["M11"] != default["M11"]


def test_write_report_creates_text_and_latex(tmp_path: Path) -> None:
    written = write_report(tmp_path, pdf=False)
    assert written.pdf is None
    assert (tmp_path / TEXT_FILE).read_text(encoding="utf-8") == written.text
    assert (tmp_path / LATEX_FILE).read_text(encoding="utf-8") == written.latex
    assert not (tmp_path / PDF_FILE).exists()


def test_pdf_compile_failure_without_pdflatex(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "src.shared.python.eom_report.report.shutil.which", lambda _: None
    )
    with pytest.raises(PdfToolchainError):
        write_report(tmp_path, pdf=True)
    assert (tmp_path / LATEX_FILE).exists()


def test_compile_pdf_resolves_relative_outdir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A relative outdir must not be doubled against cwd and must use POSIX paths."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "src.shared.python.eom_report.report.shutil.which", lambda _: "pdflatex"
    )
    calls: list[tuple[list[str], Path]] = []

    def fake_run(command: list[str], *, cwd: Path, **_kwargs: object) -> object:
        resolved_cwd = Path(cwd)
        calls.append((list(command), resolved_cwd))
        (resolved_cwd / PDF_FILE).write_bytes(b"%PDF-1.5\n")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("src.shared.python.eom_report.report.subprocess.run", fake_run)
    pdf = compile_pdf("% synthetic latex", Path("reports/eom_report"))

    expected = (tmp_path / "reports" / "eom_report").resolve()
    assert pdf == expected / PDF_FILE
    assert len(calls) == 1
    command, cwd = calls[0]
    assert cwd == expected
    assert command[-1] == LATEX_FILE
    output_dir = command[command.index("-output-directory") + 1]
    assert output_dir == expected.as_posix()
    assert "\\" not in output_dir
    assert (expected / LATEX_FILE).read_text(encoding="utf-8") == "% synthetic latex"


def test_write_report_resolves_relative_outdir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    written = write_report(Path("reports/eom_report"), pdf=False)
    expected = (tmp_path / "reports" / "eom_report").resolve()
    assert (expected / TEXT_FILE).read_text(encoding="utf-8") == written.text
    assert (expected / LATEX_FILE).read_text(encoding="utf-8") == written.latex


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not installed")
def test_write_report_creates_pdf(tmp_path: Path) -> None:
    written = write_report(tmp_path, pdf=True)
    assert written.pdf == tmp_path / PDF_FILE
    assert written.pdf.read_bytes().startswith(b"%PDF")
    assert not (tmp_path / "eom_report.aux").exists()


def test_cli_writes_outputs_and_returns_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--outdir", str(tmp_path), "--no-pdf"]) == 0
    assert (tmp_path / TEXT_FILE).exists() and (tmp_path / LATEX_FILE).exists()
    assert "all gates PASS" in capsys.readouterr().out
