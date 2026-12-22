# UD-E-14: Make the Python and Rust Equilibrium Solvers Agree on Tolerance, Failure and the Zero-Activation Case

| Field                    | Value                                                               |
| ------------------------ | ------------------------------------------------------------------- |
| Audit ID                 | `UD-E-14`                                                           |
| Severity                 | Low                                                                 |
| Category                 | numerical-method                                                    |
| Auditor Confidence       | Confirmed-Reproduced                                                |
| Independent Verification | Not independently re-verified                                       |
| Domain                   | [UD-E](../domains/UD-E.md) — OpenSim Engine Layer and Muscle Models |
| Suggested Issue Template | Physics                                                             |
| Suggested Labels         | `physics`, `needs-triage`                                           |
| Size                     | S                                                                   |
| Suggested Assignee       | Low-level agent                                                     |
| Wave                     | 3                                                                   |
| Depends On               | `UD-E-05`                                                           |
| Related                  | None                                                                |
| Shares Files With        | `UD-E-05`, `UD-E-07`                                                |
| Owner Decision Needed    | No                                                                  |
| Prior Coverage           | none                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                      |

## Locations

- `rust_core/upstream-muscle/src/muscle_equilibrium.rs` (lines 49-50)
- `src/shared/python/biomechanics/muscle_equilibrium.py` (lines 48)

## Problem

The two implementations of one solver differ where it matters for robustness. Python converges on a step
tolerance of 1e-9 m and only logs a warning when the force residual is large; Rust uses a different
tolerance constant (1e-6). For a relaxed muscle with a slack tendon (activation 0, `l_MT < l_slack + l_opt`)
the equilibrium is a continuum: Python raises `RuntimeError`, Rust returns `Ok` with a value that depends
only on the initial guess.

## Evidence

`muscle_equilibrium.py:48`: `TOLERANCE = 1e-9  # Convergence tolerance [m]`; `:183-185`: `if abs(residual) > TOLERANCE * self.muscle.params.F_max:` / `logger.warning(` / `f"Equilibrium solver converged but residual is large:\\n"`.

`muscle_equilibrium.rs:49-50`: `let max_iterations = 100;` / `let tolerance = 1e-6;`

Reproduction, Python (`../evidence/UD-E/repro_equilibrium.py.txt`) and Rust (`rust_probe`), same muscle, `l_MT = 0.33`, `a = 0`:

```
solve_fiber_length(l_MT=0.33, a=0, guess=None) raised RuntimeError: Muscle equilibrium solver failed for l_MT=0.330000m, a=0.000
solve_fiber_length(l_MT=0.33 (<l_slack+l_opt), a=0, guess=0.14) = 0.12
zero-activation slack: Ok(0.10908)
zero-activation slack, guess 0.14: Ok(0.12000001263575803)
```

## Why It Is Wrong

With `a = 0` and no passive force (`l_CE <= l_opt`) both sides of the force balance are zero for every
`l_CE` in `[(l_MT - l_slack) / cos(alpha), l_opt]`. The physically meaningful value is the limit of the
`a -> 0+` solutions, where tendon strain tends to zero: `l_CE = (l_MT - l_slack) / cos(alpha)` (0.08 m here).
Neither implementation returns it, and they disagree with each other (exception vs. 0.109 vs. 0.120). A
"converged but residual is large" warning accepts a solution that fails the function's own acceptance test.

## Impact

Relaxed antagonists at short muscle-tendon length are a routine state. Python-backed and Rust-backed runs
diverge there (one raises, the other proceeds from an arbitrary fibre length), and `rust_muscle.py` switches
between them depending on whether the wheel is installed.

## Fix Specification

1. In both languages, before iterating: compute `l_taut = (l_MT - l_slack) / cos(alpha)`. If
   `activation * force_length_active(l_taut / l_opt) * F_max < 1e-9 * F_max` and `l_taut <= l_opt`, return
   `max(l_taut, minimum fibre length)` directly (document: "slack-tendon, zero-force state").
2. Use one acceptance test in both: `|residual| <= 1e-9 * F_max` (define a shared constant name
   `EQUILIBRIUM_FORCE_TOL_FRACTION`); in Rust replace `tolerance = 1e-6` accordingly.
3. Python: replace the warning at lines 183-189 with `raise RuntimeError(...)` carrying the same message.
4. Add the zero-activation and three low-activation cases (`a = 0.001, 0.01, 0.05` at `l_MT = 0.33`) to the
   parity fixture generator so the Rust test compares them.

## Tests to Add

- `tests/unit/biomechanics/test_equilibrium_edge_cases.py`: `solve_fiber_length(0.33, 0.0) == 0.08` to 1e-9 for
  any `initial_guess` in `{None, 0.08, 0.14}`; continuity: `solve_fiber_length(0.33, 1e-4)` within 1e-4 m of 0.08;
  a forced non-convergent case raises.
- Rust: the same three assertions in `tests/issue_15045_contract.rs`.

## Acceptance Criteria

- [ ] Python and Rust return the same value (to 1e-9 m) for the four added fixture rows.
- [ ] No "converged but residual is large" path returns a value.

## Size and Dependencies

S–M. After UD-E-05.

## Reproduction Scripts

- [`repro_equilibrium.py.txt`](../evidence/UD-E/repro_equilibrium.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
