# UD-E-12: Use the Thelen (2003) Tendon Stiffness Constant `1.712 / eps0` and Unpin the Wrong Value From the Tests

| Field                    | Value                                                               |
| ------------------------ | ------------------------------------------------------------------- |
| Audit ID                 | `UD-E-12`                                                           |
| Severity                 | Low                                                                 |
| Category                 | scientific-accuracy                                                 |
| Auditor Confidence       | Confirmed-Reproduced                                                |
| Independent Verification | Not independently re-verified                                       |
| Domain                   | [UD-E](../domains/UD-E.md) — OpenSim Engine Layer and Muscle Models |
| Suggested Issue Template | Physics                                                             |
| Suggested Labels         | `physics`, `needs-triage`                                           |
| Size                     | S                                                                   |
| Suggested Assignee       | Low-level agent                                                     |
| Wave                     | 3                                                                   |
| Depends On               | None                                                                |
| Related                  | `UD-E-06`                                                           |
| Shares Files With        | `UD-E-05`, `UD-E-06`, `UD-E-17`, `UD-K-16`                          |
| Owner Decision Needed    | No                                                                  |
| Prior Coverage           | none                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                      |

## Locations

- `rust_core/upstream-muscle/src/hill.rs` (lines 136-144)
- `src/shared/python/biomechanics/hill_muscle.py` (lines 183-186, 185-186, 206)

## Problem

The tendon curve cites Thelen (2003) and says the force reaches `F_max` at the reference strain, but uses
`k_lin = 1.75 / eps0`. The published constant is `1.712 / eps0`. With 1.75 the force at the reference strain
is 1.01425 `F_max`, and the slope jumps by 2.3 % at the toe/linear junction. A Rust unit test asserts the
value 1.01425.

## Evidence

`hill_muscle.py:185-186`: "Normalized tendon force reaches F_max (1.0) at the reference strain / epsilon_0 (typically 0.033 - 0.04)." and `:206`: `k_lin = 1.75 / eps_0`.

`hill.rs:161`: `let k_lin = 1.75 / eps_0;` and `:241-243`:

```
    fn f_t_at_reference_strain_near_fmax() {
        // At reference strain 1.04, F_T ≈ 1.0 (within 2%)
        assert_relative_eq!(f_t(1.04), 1.01425, epsilon = 1e-4);
```

Reproduction (`../evidence/UD-E/repro_curves.py.txt`; an equilibrated OpenSim 4.6 `Thelen2003Muscle`, `FmaxTendonStrain = 0.04`):

```
 strain      OpenSim F/F0   repo f_t     Thelen k_lin=1.712/e0   repo/OpenSim
 0.023599   0.299507      0.298926     0.298926               0.9981
 0.030650   0.599830      0.605167     0.599192               1.0089
 0.039999   0.999945      1.014193     0.999336               1.0142
```

## Why It Is Wrong

Thelen (2003), eq. 5: toe region `F_toe (exp(k_toe eps / eps_toe) - 1) / (exp(k_toe) - 1)` with
`F_toe = 0.33`, `k_toe = 3`, `eps_toe = 0.609 eps0`, and linear region `k_lin (eps - eps_toe) + F_toe` with
`k_lin = 1.712 / eps0`. Then `f_T(eps0) = 0.33 + 1.712 * 0.391 = 0.99939`, and the toe-side slope at the
junction, `0.33 * 3 * e^3 / (e^3 - 1) / (0.609 eps0) = 1.7108 / eps0`, matches `k_lin` to 0.07 % (C1 by
construction). With 1.75 the mismatch is 2.3 %, which is the "not generally C1" property the Rust docstring
records as if it belonged to the cited model.

## Impact

Tendon force is 1.4 % high throughout the linear region; small, but the tests encode the deviation so a
correct port would fail them.

## Fix Specification

1. Set `k_lin = 1.712 / eps_0` at `hill_muscle.py:206` and `hill.rs:161`; name the constant
   (`TENDON_LINEAR_STIFFNESS = 1.712  # Thelen 2003 eq. 5`).
2. Change the Rust test to `assert_relative_eq!(f_t(1.04), 0.999392, epsilon = 1e-6)` and remove the
   "within 2%" comment; update the docstring sentence about C1 to "C1 to within 0.1 %".
3. Regenerate the tendon parity fixture (`tests/fixtures/*.csv`) from Python and commit it (same PR as UD-E-06).

## Tests to Add

- `tests/unit/biomechanics/test_hill_tendon_curve.py`: `tendon_force(1.04) == 0.999392` to 1e-6; slope
  continuity at `eps_toe`: one-sided finite differences agree to 0.2 %; optional `requires_opensim`
  comparison with an equilibrated `Thelen2003Muscle` at three strains to 1e-3.

## Acceptance Criteria

- [ ] `f_t(1.04)` is 0.99939 in both languages.
- [ ] No test asserts 1.01425.

## Size and Dependencies

S. Combine with UD-E-06.

## Reproduction Scripts

- [`repro_curves.py.txt`](../evidence/UD-E/repro_curves.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
