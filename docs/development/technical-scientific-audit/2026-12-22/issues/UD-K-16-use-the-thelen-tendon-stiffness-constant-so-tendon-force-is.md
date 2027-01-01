# UD-K-16: Use the Thelen Tendon Stiffness Constant so Tendon Force Is 1.0 at the Reference Strain

| Field                    | Value                                                                                               |
| ------------------------ | --------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-K-16`                                                                                           |
| Severity                 | Low                                                                                                 |
| Category                 | numerical-method                                                                                    |
| Auditor Confidence       | Confirmed-Reproduced                                                                                |
| Independent Verification | Not independently re-verified                                                                       |
| Domain                   | [UD-K](../domains/UD-K.md) — Biomechanics, Anthropometrics, Joint Angles, Spine, Injury and Lifting |
| Suggested Issue Template | Physics                                                                                             |
| Suggested Labels         | `physics`, `needs-triage`                                                                           |
| Size                     | S                                                                                                   |
| Suggested Assignee       | Low-level agent                                                                                     |
| Wave                     | 3                                                                                                   |
| Depends On               | None                                                                                                |
| Related                  | None                                                                                                |
| Shares Files With        | `UD-E-05`, `UD-E-06`, `UD-E-12`, `UD-E-17`                                                          |
| Owner Decision Needed    | No                                                                                                  |
| Prior Coverage           | none                                                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                                                      |

## Locations

- `rust_core/upstream-muscle/src/hill.rs` (lines 161)
- `src/shared/python/biomechanics/hill_muscle.py` (lines 183-186, 203-211)
- `src/shared/python/biomechanics/rust_muscle.py`

## Problem

The tendon force–strain curve cites Thelen (2003) and states that normalised force is 1.0 at the reference strain. The linear-region stiffness is coded as `1.75 / eps_0`; Thelen's value is `1.712 / eps_0`. With 1.75 the curve gives 1.014 at the reference strain and has a 2.3 % jump in slope where the toe region meets the linear region.

## Evidence

`hill_muscle.py:203-211`:

```python
        f_toe = 0.33
        k_toe = 3.0
        eps_toe = 0.609 * eps_0
        k_lin = 1.75 / eps_0
        if strain <= eps_toe:
            return float(
                f_toe * (np.exp(k_toe * strain / eps_toe) - 1.0) / (np.exp(k_toe) - 1.0)
            )
        return float(f_toe + k_lin * (strain - eps_toe))
```

Docstring `:185-186`: "Normalized tendon force reaches F_max (1.0) at the reference strain epsilon_0 (typically 0.033 - 0.04)."

Reproduction (`../evidence/UD-K/small_checks.py.txt`):

```
tendon_force at reference strain eps0=0.04 (docstring: 1.0): 1.01425 | with Thelen k_lin=1.712/eps0: 0.99939
passive force multiplier at l_norm=1.6: 0.187 | at 2.0: 1.0
```

## Why It Is Wrong

Force at `eps_0`: `0.33 + k_lin * (1 - 0.609) * eps_0 = 0.33 + 0.391 * 1.75 = 1.014`; with 1.712 it is 0.9994. Slope continuity at `eps_toe`: the toe-region slope there is `f_toe * k_toe / eps_toe * e^3 / (e^3 - 1) = 0.33 * 3 / 0.609 * 1.0524 / eps_0 = 1.711 / eps_0`, which is Thelen's linear stiffness; 1.75 breaks C1 continuity. A slope discontinuity matters to the Newton and bisection solvers used for muscle–tendon equilibrium. Second line of the output: the passive curve reaches the maximum isometric force at a fibre length of 2.0 optimal lengths; the common Thelen/OpenSim parameterisation reaches it at 1.6 (passive strain at maximum force 0.6). The passive docstring does not claim a source, so this second point is an undocumented parameter choice, not a mis-citation; at 1.6 optimal lengths the code gives 0.19 of maximum force.

## Impact

Tendon force 1.4 % high in the linear region for every Hill muscle (`multi_muscle.py`, `pendulum_simulator/hill_mtu_drive.py`, the Rust parity shim in `rust_muscle.py`). Small, but the Rust kernel carries the same constant and is held to parity with the Python model, so both sides must change together.

## Fix Specification

1. Replace `k_lin = 1.75 / eps_0` with `k_lin = 1.712 / eps_0` and move the four constants to named module constants with the Thelen (2003) reference.
2. Make the same change in the Rust kernel, `rust_core/upstream-muscle/src/hill.rs:161` (`let k_lin = 1.75 / eps_0;`), which `rust_muscle.py` checks against, and regenerate any parity fixtures with their documented command.
3. Add a parameter `passive_strain_at_fmax: float = 1.0` to `force_length_passive` (current behaviour) and document that Thelen (2003) / OpenSim use 0.6; use `(exp(k * (l - 1) / e0m) - 1) / (exp(k) - 1)`. Do not change the default in this PR; changing it alters every muscle simulation and needs its own issue with before/after results.
4. Update any golden values that depended on 1.75 by regeneration, never by hand-editing.

## Tests to Add

- `tests/unit/biomechanics/test_hill_muscle.py` (existing file) `::test_tendon_force_is_one_at_reference_strain` — `tendon_force(1 + eps_0) == pytest.approx(1.0, abs=1e-3)` for `eps_0` in (0.033, 0.04, 0.049).
- `::test_tendon_slope_continuous_at_toe` — one-sided finite-difference slopes at `eps_toe` agree within 0.5 %.

## Acceptance Criteria

- [ ] Tendon force at the reference strain is within 0.1 % of 1.0.
- [ ] Python and Rust tendon curves agree to the existing parity tolerance.
- [ ] The passive curve's strain-at-maximum-force is a documented parameter.

## Size and Dependencies

S (about 50 lines plus Rust and fixtures). Independent.

## Reproduction Scripts

- [`small_checks.py.txt`](../evidence/UD-K/small_checks.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
