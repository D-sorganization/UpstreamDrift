"""Equations-of-motion report for the planar double pendulum (issue #18302, E1).

One SymPy expression tree feeds three closed-form derivations (Lagrange,
Newton-Euler, Kane). The report prints every expression its algorithm evaluates,
labels each section derivation, algorithm or restatement, and runs a
mutation-tested harness (changed mass, flipped Coriolis sign, a zero-power
workless velocity error, added damping, and Coriolis rebuilt from the mass
matrix). Outputs are text, LaTeX and optional PDF. Parameters and states are
synthetic; the model is not a golfer.
"""

from __future__ import annotations

from .report import (
    LATEX_FILE,
    PDF_FILE,
    SYNTHETIC_PARAMETERS,
    SYNTHETIC_STATE,
    TEXT_FILE,
    OutputKind,
    PdfToolchainError,
    ReportBundle,
    Section,
    build_report,
    compile_pdf,
    evaluate_expressions,
    latex_expression,
    latex_symbol_names,
    write_report,
)
from .tree import (
    SYMBOLS,
    DoublePendulumTree,
    EquationSet,
    KaneForm,
    LagrangeForm,
    NewtonEulerForm,
    PendulumSymbols,
    build_equations,
    build_tree,
)
from .verify import (
    Check,
    MutationOutcome,
    VerificationReport,
    mutation_gate,
    verify_equations,
    with_added_damping,
    with_flipped_coriolis,
    with_mass_typo,
    with_workless_error,
)

__all__ = [
    "Check",
    "DoublePendulumTree",
    "EquationSet",
    "KaneForm",
    "LATEX_FILE",
    "LagrangeForm",
    "MutationOutcome",
    "NewtonEulerForm",
    "OutputKind",
    "PDF_FILE",
    "PdfToolchainError",
    "PendulumSymbols",
    "ReportBundle",
    "SYMBOLS",
    "SYNTHETIC_PARAMETERS",
    "SYNTHETIC_STATE",
    "Section",
    "TEXT_FILE",
    "VerificationReport",
    "build_equations",
    "build_report",
    "build_tree",
    "compile_pdf",
    "evaluate_expressions",
    "latex_expression",
    "latex_symbol_names",
    "mutation_gate",
    "verify_equations",
    "with_added_damping",
    "with_flipped_coriolis",
    "with_mass_typo",
    "with_workless_error",
    "write_report",
]
