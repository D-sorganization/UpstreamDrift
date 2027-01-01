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
represent a golfer. `verify_equations` checks symbolic agreement plus mass-matrix
definiteness, Coriolis power balance and homogeneity, and the unforced energy
rate on eight seeded synthetic samples. `mutation_gate` injects a changed mass,
a flipped Coriolis sign and a workless velocity term; each must fail the harness.

## Tests

```bash
python -m pytest tests/unit/eom_report -q
```
