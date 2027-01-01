"""Text, LaTeX and PDF rendering of the double-pendulum equations-of-motion report.

Issue #18302 (E1). Every printed equation comes from the same SymPy object that
the numerical algorithm lambdifies. Each section is labelled derivation,
algorithm or restatement. Parameters and states are synthetic; the model is a
textbook planar double pendulum, not a golfer.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path

import sympy as sp

from src.shared.python.core.constants import GRAVITY_M_S2

from .tree import EquationSet, PendulumSymbols, build_equations
from .verify import MutationOutcome, VerificationReport, mutation_gate, verify_equations

TEXT_FILE, LATEX_FILE, PDF_FILE = "eom_report.txt", "eom_report.tex", "eom_report.pdf"
SYNTHETIC_PARAMETERS = {
    "m1": 3.2,
    "m2": 1.4,
    "l1": 0.42,
    "l2": 0.31,
    "lc1": 0.21,
    "lc2": 0.17,
    "I1": 0.056,
    "I2": 0.021,
    "g": GRAVITY_M_S2,
}
SYNTHETIC_STATE = {
    "q1": 0.37,
    "q2": -0.52,
    "qd1": 1.1,
    "qd2": -2.3,
    "qdd1": 0.7,
    "qdd2": 3.1,
    "tau1": 1.2,
    "tau2": -0.4,
}
_PARAMETER_NAMES = frozenset(SYNTHETIC_PARAMETERS)
_STATE_NAMES = frozenset(SYNTHETIC_STATE)

TREE_NAMES = (
    "r_c1_x",
    "r_c1_y",
    "v_c1_x",
    "v_c1_y",
    "r_c2_x",
    "r_c2_y",
    "v_c2_x",
    "v_c2_y",
    "T",
    "V",
)
LAGRANGE_NAMES = ("M11", "M12", "M22", "C1", "C2", "G1", "G2", "E_L1", "E_L2")
NEWTON_EULER_NAMES = ("F_e_x", "F_e_y", "tau_NE1", "tau_NE2")
KANE_NAMES = ("F1", "F2", "Fstar1", "Fstar2", "K1", "K2")

_LATEX_LABELS = {
    "r_c1_x": r"x_{c1}",
    "r_c1_y": r"y_{c1}",
    "r_c2_x": r"x_{c2}",
    "r_c2_y": r"y_{c2}",
    "v_c1_x": r"\dot{x}_{c1}",
    "v_c1_y": r"\dot{y}_{c1}",
    "v_c2_x": r"\dot{x}_{c2}",
    "v_c2_y": r"\dot{y}_{c2}",
    "T": "T",
    "V": "V",
    "M11": r"M_{11}",
    "M12": r"M_{12}",
    "M22": r"M_{22}",
    "C1": r"C_{1}",
    "C2": r"C_{2}",
    "G1": r"G_{1}",
    "G2": r"G_{2}",
    "E_L1": r"E_{L,1}",
    "E_L2": r"E_{L,2}",
    "F_e_x": r"F_{e,x}",
    "F_e_y": r"F_{e,y}",
    "tau_NE1": r"\tau_{\mathrm{NE},1}",
    "tau_NE2": r"\tau_{\mathrm{NE},2}",
    "F1": r"F_{1}",
    "F2": r"F_{2}",
    "Fstar1": r"F^{*}_{1}",
    "Fstar2": r"F^{*}_{2}",
    "K1": r"K_{1}",
    "K2": r"K_{2}",
}

LEGEND = (
    "derivation = derived symbolically from the single expression tree; "
    "algorithm = a procedure executed on the printed expressions; "
    "restatement = a rewritten form of a derived result."
)
SYNTHETIC_NOTICE = "All parameters and states are synthetic; the model is a textbook planar double pendulum, not a golfer."
CLAIM_LIMIT = (
    "Agreement between the three formalisms shows consistent algebra only. "
    "It does not show that the parameters represent a golfer."
)
NOT_COVERED = (
    "Flexible shaft: not covered.",
    "Contact: not covered.",
    "Muscle actuation: not covered.",
)


class OutputKind(str, Enum):
    """The role of a rendered section."""

    DERIVATION = "derivation"
    ALGORITHM = "algorithm"
    RESTATEMENT = "restatement"

    @property
    def label(self) -> str:
        """Title-cased label used in LaTeX section headings."""
        return self.value.title()


@dataclass(frozen=True)
class Section:
    title: str
    kind: OutputKind
    text: str
    latex: str


@dataclass(frozen=True)
class ReportBundle:
    sections: tuple[Section, ...]
    text: str
    latex: str
    values: dict[str, float]
    verification: VerificationReport
    mutations: tuple[MutationOutcome, ...]
    pdf: Path | None = None


class PdfToolchainError(RuntimeError):
    """Raised when PDF output is requested but pdflatex is unavailable."""


def _validated_overrides(
    overrides: dict[str, float] | None,
    allowed: frozenset[str],
    kind: str,
    *,
    positive: bool,
) -> dict[str, float]:
    """Validate caller-supplied overrides against the allowed names and domains.

    Raises:
        ValueError: on an unknown name, a non-real or non-finite value, or a
            non-positive value when ``positive`` is set.
    """
    if overrides is None:
        return {}
    validated: dict[str, float] = {}
    for key, value in overrides.items():
        if key not in allowed:
            raise ValueError(f"unknown {kind} name: {key!r}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"{kind} {key!r} must be a real number, got {type(value).__name__}"
            )
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{kind} {key!r} must be finite, got {value!r}")
        if positive and number <= 0.0:
            raise ValueError(f"{kind} {key!r} must be positive, got {value!r}")
        validated[key] = number
    return validated


def evaluate_expressions(
    eqs: EquationSet,
    parameters: dict[str, float] | None = None,
    state: dict[str, float] | None = None,
) -> dict[str, float]:
    """Lambdify each printed expression and evaluate it at the synthetic point.

    ``parameters`` may override physical parameters (strictly positive finite
    real numbers); ``state`` may override joint states and torques (finite real
    numbers). Unknown names and invalid values raise ``ValueError``.
    """
    symbols = eqs.tree.symbols
    values = {
        **SYNTHETIC_PARAMETERS,
        **_validated_overrides(
            parameters, _PARAMETER_NAMES, "parameter", positive=True
        ),
        **SYNTHETIC_STATE,
        **_validated_overrides(state, _STATE_NAMES, "state", positive=False),
    }
    args = [values[symbol.name] for symbol in symbols.arg_order]
    return {
        name: float(sp.lambdify(symbols.arg_order, expr, "numpy")(*args))
        for name, expr in eqs.evaluated().items()
    }


def latex_symbol_names(symbols: PendulumSymbols) -> dict[sp.Symbol, str]:
    """LaTeX spellings of the model symbols, shared by the renderer and its tests."""
    return {
        symbols.q1: "q_1",
        symbols.q2: "q_2",
        symbols.qd1: r"\dot{q}_1",
        symbols.qd2: r"\dot{q}_2",
        symbols.qdd1: r"\ddot{q}_1",
        symbols.qdd2: r"\ddot{q}_2",
        symbols.tau1: r"\tau_1",
        symbols.tau2: r"\tau_2",
        symbols.m1: "m_1",
        symbols.m2: "m_2",
        symbols.l1: "l_1",
        symbols.l2: "l_2",
        symbols.lc1: r"l_{c1}",
        symbols.lc2: r"l_{c2}",
        symbols.i1: "I_1",
        symbols.i2: "I_2",
        symbols.g: "g",
    }


def latex_expression(expr: sp.Expr, symbols: PendulumSymbols) -> str:
    """Render one printed equation body in LaTeX with the shared symbol names."""
    return sp.latex(expr, symbol_names=latex_symbol_names(symbols))


def _escape(text: str) -> str:
    special = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\^{}",
    }
    return "".join(special.get(char, char) for char in text)


def _equation_lines(
    eqs: EquationSet, names: Sequence[str]
) -> tuple[list[str], list[str]]:
    evaluated = eqs.evaluated()
    text = [f"{name} = {evaluated[name]}" for name in names]
    latex = []
    for name in names:
        body = f"{_LATEX_LABELS.get(name, _escape(name))} = {latex_expression(evaluated[name], eqs.tree.symbols)}"
        if len(body) > 88:
            latex.append(
                r"\[ \resizebox{0.98\linewidth}{!}{$\displaystyle " + body + r"$} \]"
            )
        else:
            latex.append(r"\[ " + body + r" \]")
    return text, latex


def _section(
    title: str, kind: OutputKind, text: Sequence[str], latex: Sequence[str]
) -> Section:
    return Section(title, kind, "\n".join(text), "\n".join(latex))


def _equation_section(
    eqs: EquationSet,
    title: str,
    kind: OutputKind,
    text: Sequence[str],
    latex: Sequence[str],
    names: Sequence[str],
) -> Section:
    eq_text, eq_latex = _equation_lines(eqs, names)
    return _section(title, kind, [*text, *eq_text], [*latex, *eq_latex])


def _scope_section() -> Section:
    return _section(
        "Model Scope",
        OutputKind.RESTATEMENT,
        [
            "Planar double pendulum: two rigid links, fixed hub, revolute joints, relative angles",
            "q1 (upper link from downward vertical) and q2 (lower link relative to upper link),",
            "positive counterclockwise, y up, gravity g along -y. Link 1: m1, l1, lc1, I1; link 2:",
            "m2, l2, lc2, I2 (mass, length, centre-of-mass distance, inertia about the centre of mass).",
            *NOT_COVERED,
            CLAIM_LIMIT,
        ],
        [
            r"\noindent Planar double pendulum: two rigid links, fixed hub, revolute joints, relative angles $q_1$ (upper link from downward vertical) and $q_2$ (lower link relative to upper link), positive counterclockwise, $y$ up, gravity $g$ along $-y$. Link 1: $m_1$, $l_1$, $l_{c1}$, $I_1$; link 2: $m_2$, $l_2$, $l_{c2}$, $I_2$ (mass, length, centre-of-mass distance, inertia about the centre of mass).",
            r"\begin{itemize}",
            *[rf"\item {_escape(item)}" for item in NOT_COVERED],
            r"\end{itemize}",
            r"\noindent " + _escape(CLAIM_LIMIT),
        ],
    )


def _formalism_sections(eqs: EquationSet) -> list[Section]:
    return [
        _equation_section(
            eqs,
            "Expression Tree",
            OutputKind.DERIVATION,
            [
                "Positions and velocities of both link centres of mass, and the tree energies T and V:"
            ],
            [
                r"\noindent Positions and velocities of both link centres of mass, and the tree energies $T$ and $V$:"
            ],
            TREE_NAMES,
        ),
        _equation_section(
            eqs,
            "Lagrange Formalism",
            OutputKind.DERIVATION,
            [
                "Euler-Lagrange: L = T - V and d/dt(dL/dqd_i) - dL/dq_i = tau_i (i = 1, 2).",
                "Mass matrix M, Christoffel Coriolis vector C, gravity vector G, residual E_L = M qdd + C + G - tau:",
            ],
            [
                r"\noindent Euler-Lagrange: $L = T - V$ and $\frac{d}{dt}\frac{\partial L}{\partial \dot{q}_i} - \frac{\partial L}{\partial q_i} = \tau_i$ ($i = 1, 2$). Mass matrix $M$, Christoffel Coriolis vector $C$, gravity vector $G$, residual $E_L = M\ddot{q} + C + G - \tau$:"
            ],
            LAGRANGE_NAMES,
        ),
        _equation_section(
            eqs,
            "Newton-Euler Formalism",
            OutputKind.DERIVATION,
            [
                "Distal-to-proximal balance: elbow force F_e on link 2, then joint torques tau_NE from the",
                "moment balances about each centre of mass; the equations of motion are tau_NE - tau = 0:",
            ],
            [
                r"\noindent Distal-to-proximal balance: elbow force $F_e$ on link 2, then joint torques $\tau_{\mathrm{NE}}$ from the moment balances about each centre of mass; the equations of motion are $\tau_{\mathrm{NE}} - \tau = 0$:"
            ],
            NEWTON_EULER_NAMES,
        ),
        _equation_section(
            eqs,
            "Kane Formalism",
            OutputKind.DERIVATION,
            [
                "Generalised speeds equal the joint rates. F: generalised active forces (gravity and tau).",
                "Fstar: generalised inertia forces from partial velocities. Kane's equations: K = F + Fstar = 0:",
            ],
            [
                r"\noindent Generalised speeds equal the joint rates. $F$: generalised active forces (gravity and $\tau$). $F^{*}$: generalised inertia forces from partial velocities. Kane's equations: $K = F + F^{*} = 0$:"
            ],
            KANE_NAMES,
        ),
    ]


def _matrix_section() -> Section:
    return _section(
        "Shared Matrix Form",
        OutputKind.RESTATEMENT,
        [
            "The three derivations restate one matrix equation of motion:  M(q) qdd + C(q, qd) + G(q) = tau",
            "with M = [[M11, M12], [M12, M22]], C = [C1, C2], G = [G1, G2], tau = [tau1, tau2], q = [q1, q2],",
            "and E_L = tau_NE - tau = -K = 0 on the equations of motion.",
        ],
        [
            r"\noindent The three derivations restate one matrix equation of motion: $M(q)\ddot{q} + C(q, \dot{q}) + G(q) = \tau$, with $M = \begin{bmatrix} M_{11} & M_{12} \\ M_{12} & M_{22} \end{bmatrix}$, $C = [C_1, C_2]^{T}$, $G = [G_1, G_2]^{T}$, $\tau = [\tau_1, \tau_2]^{T}$, $q = [q_1, q_2]^{T}$, and $E_L = \tau_{\mathrm{NE}} - \tau = -K = 0$ on the equations of motion."
        ],
    )


def _evaluation_section(eqs: EquationSet, values: dict[str, float]) -> Section:
    params = "Synthetic parameters: " + ", ".join(
        f"{key} = {value:g}" for key, value in SYNTHETIC_PARAMETERS.items()
    )
    state = "Synthetic state: " + ", ".join(
        f"{key} = {value:g}" for key, value in SYNTHETIC_STATE.items()
    )
    return _section(
        "Numerical Evaluation",
        OutputKind.ALGORITHM,
        [
            "The algorithm lambdifies every printed expression by name and evaluates it at the point below.",
            params,
            state,
            "Quantity : Value",
            *[f"  {name} : {values[name]:.8g}" for name in eqs.evaluated()],
        ],
        [
            r"\noindent The algorithm lambdifies every printed expression by name and evaluates it at the point below.",
            r"\noindent " + _escape(params),
            r"\noindent " + _escape(state),
            r"\begin{center}",
            r"\begin{tabular}{lr}",
            r"\textbf{Quantity} & \textbf{Value} \\",
            *[
                rf"\texttt{{{_escape(name)}}} & {values[name]:.8g} \\"
                for name in eqs.evaluated()
            ],
            r"\end{tabular}",
            r"\end{center}",
        ],
    )


def _gate_section(
    verification: VerificationReport, mutations: tuple[MutationOutcome, ...]
) -> Section:
    return _section(
        "Verification Gate",
        OutputKind.ALGORITHM,
        [
            f"Clean equation set: {'PASS' if verification.passed else 'FAIL'} (8 seeded synthetic samples).",
            *[
                f"  {'PASS' if check.passed else 'FAIL'}  {check.name} : {check.detail}"
                for check in verification.checks
            ],
            "Mutation gate: each injected defect must be rejected by the same harness.",
            *[
                f"  {'REJECTED' if outcome.rejected else 'MISSED'}  {outcome.name} : "
                + (", ".join(outcome.failed_checks) or "no failing check")
                for outcome in mutations
            ],
        ],
        [
            rf"\noindent Clean equation set: \textbf{{{('PASS' if verification.passed else 'FAIL')}}} (8 seeded synthetic samples).",
            r"\begin{center}",
            r"\begin{tabular}{lll}",
            r"\textbf{Check} & \textbf{Result} & \textbf{Detail} \\",
            *[
                rf"\texttt{{{_escape(check.name)}}} & {'PASS' if check.passed else 'FAIL'} & {_escape(check.detail)} \\"
                for check in verification.checks
            ],
            r"\end{tabular}",
            r"\end{center}",
            r"\noindent Mutation gate: each injected defect must be rejected by the same harness.",
            r"\begin{center}",
            r"\begin{tabular}{lll}",
            r"\textbf{Mutation} & \textbf{Outcome} & \textbf{Failed Checks} \\",
            *[
                rf"{_escape(outcome.name)} & {'REJECTED' if outcome.rejected else 'MISSED'} & \texttt{{{_escape(', '.join(outcome.failed_checks) or 'none')}}} \\"
                for outcome in mutations
            ],
            r"\end{tabular}",
            r"\end{center}",
        ],
    )


def _build_sections(
    eqs: EquationSet,
    values: dict[str, float],
    verification: VerificationReport,
    mutations: tuple[MutationOutcome, ...],
) -> list[Section]:
    return [
        _scope_section(),
        *_formalism_sections(eqs),
        _matrix_section(),
        _evaluation_section(eqs, values),
        _gate_section(verification, mutations),
    ]


def _render_text(sections: Sequence[Section]) -> str:
    lines = [
        "# Equations-of-Motion Report: Planar Double Pendulum (E1, Issue 18302)",
        "",
        "Every section is labelled derivation, algorithm or restatement. " + LEGEND,
        SYNTHETIC_NOTICE,
        "",
    ]
    for section in sections:
        lines += [f"## {section.title} [{section.kind.value}]", section.text, ""]
    return "\n".join(lines).rstrip() + "\n"


def _render_latex(sections: Sequence[Section]) -> str:
    lines = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[margin=1in]{geometry}",
        r"\usepackage{amsmath,amssymb,graphicx}",
        r"\title{Equations-of-Motion Report: Planar Double Pendulum (E1, Issue 18302)}",
        r"\date{}",
        r"\begin{document}",
        r"\maketitle",
        r"\noindent\textbf{Output Kinds.} Every section is labelled derivation, algorithm or restatement. "
        + _escape(LEGEND),
        r"\noindent " + _escape(SYNTHETIC_NOTICE),
        "",
    ]
    for section in sections:
        lines += [
            rf"\section*{{{_escape(section.title)} ({section.kind.label})}}",
            section.latex,
            "",
        ]
    lines.append(r"\end{document}")
    return "\n".join(lines) + "\n"


def build_report(eqs: EquationSet | None = None) -> ReportBundle:
    """Build the text and LaTeX report and run the verification and mutation gates."""
    equations = build_equations() if eqs is None else eqs
    values = evaluate_expressions(equations)
    verification = verify_equations(equations)
    mutations = mutation_gate(equations)
    sections = tuple(_build_sections(equations, values, verification, mutations))
    return ReportBundle(
        sections,
        _render_text(sections),
        _render_latex(sections),
        values,
        verification,
        mutations,
    )


def compile_pdf(latex_source: str, outdir: Path) -> Path:
    """Write the LaTeX source and compile it to PDF with pdflatex.

    Preconditions:
        ``outdir`` is a filesystem path, absolute or relative to the process cwd.
    Postconditions:
        ``outdir`` is resolved to an absolute path before use; the returned PDF
        path is absolute; ``pdflatex`` runs with ``cwd`` set to that directory,
        receives the bare file name ``LATEX_FILE`` as its input and a POSIX
        ``-output-directory`` so a relative ``outdir`` is never doubled and
        Windows backslashes never reach TeX.
    """
    outdir = Path(outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    tex_path = outdir / LATEX_FILE
    tex_path.write_text(latex_source, encoding="utf-8")
    executable = shutil.which("pdflatex")
    if executable is None:
        raise PdfToolchainError(
            "pdflatex not found on PATH; install a LaTeX toolchain or pass pdf=False"
        )
    command = [
        executable,
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-output-directory",
        outdir.as_posix(),
        LATEX_FILE,
    ]
    completed = subprocess.run(  # nosec B603 - fixed LaTeX compiler arguments, no shell
        command, cwd=outdir, capture_output=True, text=True, timeout=120, check=False
    )
    pdf_path = outdir / PDF_FILE
    if completed.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(
            f"pdflatex failed with code {completed.returncode}: {completed.stdout[-2000:]}"
        )
    for suffix in (".aux", ".log"):
        (outdir / f"eom_report{suffix}").unlink(missing_ok=True)
    return pdf_path


def write_report(
    outdir: Path, eqs: EquationSet | None = None, *, pdf: bool = True
) -> ReportBundle:
    """Write text, LaTeX and (when requested) PDF outputs into outdir."""
    bundle = build_report(eqs)
    outdir = Path(outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / TEXT_FILE).write_text(bundle.text, encoding="utf-8")
    (outdir / LATEX_FILE).write_text(bundle.latex, encoding="utf-8")
    return bundle if not pdf else replace(bundle, pdf=compile_pdf(bundle.latex, outdir))


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: write the report and return 0 only when every gate passes."""
    parser = argparse.ArgumentParser(
        description="Render the planar double-pendulum EOM report (#18302 E1)."
    )
    parser.add_argument("--outdir", type=Path, default=Path("reports/eom_report"))
    parser.add_argument(
        "--no-pdf", action="store_true", help="skip pdflatex compilation"
    )
    args = parser.parse_args(argv)
    outdir = args.outdir.resolve()
    bundle = write_report(outdir, pdf=not args.no_pdf)
    ok = bundle.verification.passed and all(item.rejected for item in bundle.mutations)
    written = [str(outdir / TEXT_FILE), str(outdir / LATEX_FILE)]
    if bundle.pdf is not None:
        written.append(str(bundle.pdf))
    sys.stdout.write(
        "Wrote "
        + ", ".join(written)
        + ("; all gates PASS\n" if ok else "; GATES FAILED\n")
    )
    return 0 if ok else 1
