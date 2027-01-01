# Double-Pendulum Equations-of-Motion Report

Issue #18302 (E1): one SymPy expression tree produces closed-form Lagrange,
Newton-Euler and Kane equations of motion for the planar double pendulum, and
the report prints every expression its algorithm evaluates.

## Command

```bash
python -m src.shared.python.eom_report --outdir reports/eom_report
```

Writes `eom_report.txt`, `eom_report.tex` and `eom_report.pdf` (via `pdflatex`;
pass `--no-pdf` to skip compilation). Exit code 0 requires every verification
check to pass and every mutation to be rejected.

## Labels, Claims and Harness

Every section is labelled derivation, algorithm or restatement. Parameters and
states are synthetic; flexible shaft, contact and muscle actuation are not
covered, and agreement shows consistent algebra only, not that the parameters
represent a golfer. `verify_equations` checks symbolic agreement between the
three formalisms, the Christoffel Coriolis vector rebuilt from the mass matrix,
and, on eight seeded synthetic samples, relative mass-matrix symmetry and
positive definiteness, Coriolis power balance and homogeneity, and the unforced
energy rate, each scaled by the matrix norm or the term sizes at that sample.
`mutation_gate` injects a changed mass, a flipped Coriolis sign, a zero-power
workless velocity error and added damping; each must fail the harness.
`evaluate_expressions` rejects unknown symbol names, non-finite or non-real
values and non-positive physical parameters with `ValueError`.

## Tests

```bash
python -m pytest tests/unit/eom_report -q
```
