# UD-E-05: Normalise Fibre Velocity by `v_max * l_opt` in the Equilibrium Residual (Python and Rust)

| Field                    | Value                                                               |
| ------------------------ | ------------------------------------------------------------------- |
| Audit ID                 | `UD-E-05`                                                           |
| Severity                 | Medium                                                              |
| Category                 | units                                                               |
| Auditor Confidence       | Confirmed-Reproduced                                                |
| Independent Verification | Not independently re-verified                                       |
| Domain                   | [UD-E](../domains/UD-E.md) — OpenSim Engine Layer and Muscle Models |
| Suggested Issue Template | Physics                                                             |
| Suggested Labels         | `physics`, `needs-triage`                                           |
| Size                     | S                                                                   |
| Suggested Assignee       | Low-level agent                                                     |
| Wave                     | 2                                                                   |
| Depends On               | None                                                                |
| Related                  | None                                                                |
| Shares Files With        | `UD-E-06`, `UD-E-07`, `UD-E-12`, `UD-E-14`, `UD-E-17`, `UD-K-16`    |
| Owner Decision Needed    | No                                                                  |
| Prior Coverage           | none                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                      |

## Locations

- `rust_core/upstream-muscle/src/model.rs` (lines 250)
- `rust_core/upstream-muscle/src/muscle_equilibrium.rs` (lines 14)
- `src/shared/python/biomechanics/hill_muscle.py` (lines 238, 41)
- `src/shared/python/biomechanics/muscle_equilibrium.py` (lines 95)

## Problem

`v_max` is documented in optimal fibre lengths per second. `compute_force` divides the fibre velocity (m/s)
by `v_max * l_opt`; the equilibrium residual divides it by `v_max` alone. The two functions therefore
disagree about the force-velocity factor for the same state by a factor `1 / l_opt` in normalised velocity
(8.3x for a 12 cm fibre). The Rust port copies the inconsistency.

## Evidence

`hill_muscle.py:41`: `v_max: float = 10.0  # Max contraction velocity [l_opt/s] (default ~10)`

`hill_muscle.py:238`: `v_norm = state.v_CE / (self.params.v_max * self.params.l_opt)`

`muscle_equilibrium.py:95`: `v_CE_norm = v_CE / self.muscle.params.v_max`

`model.rs:250`: `let v_norm = state.v_ce / (self.params.v_max * self.params.l_opt);`

`muscle_equilibrium.rs:14`: `let v_ce_norm = v_ce / self.muscle.params.v_max;`

Reproduction (`../evidence/UD-E/repro_equilibrium.py.txt`; `F_max = 1000 N`, `l_opt = 0.12 m`, `l_slack = 0.25 m`, `v_max = 10`, tendon exactly slack so the residual is the fibre force):

```python
v = -0.6  # m/s = -0.5 * v_max * l_opt
m.compute_force(MuscleState(1.0, 0.12, v, l_MT=0.37))
s._equilibrium_residual(0.12, 0.37, 1.0, v)
```

Output (Python, default damping 0.05 N s/m; the Rust probe, built with damping 0, prints 166.666666667 and 758.064516129 for the same state):

```
compute_force   (a=1, l=l_opt, v=-0.6 m/s) = 166.63666666666666
equilibrium fibre force, same state         = 758.0645161290322
  -> v_norm used by compute_force = -0.5 ; by the equilibrium residual = -0.06
solve_fiber_length(l_MT=0.385, a=0.7, v_CE=+0.0) = 0.126797
solve_fiber_length(l_MT=0.385, a=0.7, v_CE=-0.6) = 0.127760
```

## Why It Is Wrong

With `v_max` in `l_opt/s`, the dimensionless velocity is `v / (v_max l_opt)` (Zajac 1989; Thelen 2003,
eq. 6). `v / v_max` has units of metres. At half the maximum shortening velocity the Hill hyperbola gives
`f_v = 0.1667` (166.7 N), not 0.758.

## Impact

Any call of `solve_fiber_length`, `_equilibrium_residual` or their Rust equivalents with a non-zero `v_CE`
uses a force-velocity factor that is far too close to isometric; the equilibrium fibre length is biased and
inconsistent with the force later computed by `compute_force` for the same state. The in-repo callers I
found pass `v_CE = 0` (`solve_fiber_velocity`, `hill_mtu_drive.py:136-137`), so the defect is latent in the
default paths, but the argument is part of the public API and of the PyO3 surface.

## Fix Specification

1. `muscle_equilibrium.py:95`: `v_CE_norm = v_CE / (self.muscle.params.v_max * self.muscle.params.l_opt)`.
2. `muscle_equilibrium.rs:14`: `let v_ce_norm = v_ce / (self.muscle.params.v_max * self.muscle.params.l_opt);`.
3. Better: add one method `normalized_velocity(v_ce)` to `HillMuscleModel` in both languages and use it in
   `compute_force` and the residual, so the normalisation exists once.
4. Regenerate any Rust parity fixture that includes a non-zero equilibrium velocity with
   `rust_core/upstream-muscle/scripts/generate_parity_fixture*.py` and commit it in the same PR.
5. Do not change `v_max` units or defaults.

## Tests to Add

- `tests/unit/biomechanics/test_muscle_equilibrium_velocity_units.py`:
  - `test_residual_matches_compute_force_when_tendon_slack`: parameters above, `l_MT = l_CE + l_slack`; assert `_equilibrium_residual(0.12, 0.37, 1.0, -0.6)` and `compute_force(...)` agree to 0.1 N and both equal `1000 * (1 - 0.5) / (1 + 0.5 / 0.25) = 166.667` to 0.1 N (closed-form Hill hyperbola; the 0.03 N offset seen in Python is the model's damping term `0.05 * v`).
- `rust_core/upstream-muscle/tests/issue_15045_contract.rs`: the same assertion on `equilibrium_residual`.

## Acceptance Criteria

- [ ] Both languages print 166.6 +/- 0.1 N for the reproduction state from both functions.
- [ ] `grep -n "v_ce / self.muscle.params.v_max;" rust_core/upstream-muscle/src` and the Python equivalent return nothing.

## Size and Dependencies

S. Independent.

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
