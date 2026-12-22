# UD-E-06: Give the Passive Force-Length Curve a Passive-Strain Parameter (Python and Rust)

| Field                    | Value                                                               |
| ------------------------ | ------------------------------------------------------------------- |
| Audit ID                 | `UD-E-06`                                                           |
| Severity                 | Medium                                                              |
| Category                 | scientific-accuracy                                                 |
| Auditor Confidence       | Confirmed-Reproduced                                                |
| Independent Verification | Not independently re-verified                                       |
| Domain                   | [UD-E](../domains/UD-E.md) — OpenSim Engine Layer and Muscle Models |
| Suggested Issue Template | Physics                                                             |
| Suggested Labels         | `physics`, `needs-triage`                                           |
| Size                     | M                                                                   |
| Suggested Assignee       | Low-level agent                                                     |
| Wave                     | 2                                                                   |
| Depends On               | None                                                                |
| Related                  | `UD-E-12`                                                           |
| Shares Files With        | `UD-E-05`, `UD-E-12`, `UD-E-17`, `UD-K-16`                          |
| Owner Decision Needed    | No                                                                  |
| Prior Coverage           | none                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                      |

## Locations

- `rust_core/upstream-muscle/src/hill.rs` (lines 28)
- `rust_core/upstream-muscle/src/model.rs`
- `src/shared/python/biomechanics/hill_muscle.py` (lines 132-149, 146-149)
- `src/shared/python/biomechanics/rust_muscle.py` (lines 220-222)

## Problem

The passive curve is `(exp(4 (l - 1)) - 1) / (exp(4) - 1)`. It reaches one maximum isometric force only at
twice the optimal fibre length. Every standard Hill formulation the module cites or is compared with reaches
it at about 1.6 `l_opt`. Between 1.2 and 1.6 `l_opt` the repo's passive force is 3 to 7 times too small.

## Evidence

`hill_muscle.py:146-149`:

```
        k_passive = 4.0
        return float(
            (np.exp(k_passive * (l_norm - 1.0)) - 1.0) / (np.exp(k_passive) - 1.0)
        )
```

`hill.rs:101-102`: `let num = (K_PASSIVE * (l_norm - 1.0)).exp() - 1.0;` / `let den = K_PASSIVE.exp() - 1.0;`

Reproduction (`../evidence/UD-E/repro_curves.py.txt`; references evaluated from the OpenSim 4.6 library: `Thelen2003Muscle`
with its defaults `KshapePassive = 5.0`, `FmaxMuscleStrain = 0.6`, `FiberForceLengthCurve` (Millard 2012
default), `DeGrooteFregly2016Muscle.calcPassiveForceMultiplier`):

```
 l/lopt   repo f_p   Thelen2003   Millard2012 curve   DeGrooteFregly2016   repo/DeGroote
 1.20     0.02287    0.02913      0.04969             0.06940              0.329
 1.30     0.04329    0.07586      0.12611             0.13526              0.320
 1.40     0.07375    0.18337      0.26289             0.26353              0.280
 1.50     0.11920    0.43076      0.46026             0.51337              0.232
 1.60     0.18701    1.00000      0.71707             1.00000              0.187
```

The Thelen column was also measured from an equilibrated `Thelen2003Muscle` in OpenSim (passive force
0.28901 `F_max` at `l/l_opt = 1.4530`, 0.59677 at 1.5386); the repo gives 0.0956 and 0.1422 there. The Rust
probe prints the same repo values (`f_p(1.5) = 0.119202922`).

## Why It Is Wrong

Thelen (2003), eq. 3: `f_PE = (exp(k_PE (l - 1) / eps0_M) - 1) / (exp(k_PE) - 1)` with passive muscle strain
at maximum isometric force `eps0_M = 0.6`. The repo's expression is that formula with `eps0_M = 1.0`, i.e.
the strain parameter is missing. Millard et al. (2013) and De Groote et al. (2016) likewise reach `F_max`
at 1.6–1.7 `l_opt`.

## Impact

Passive joint moments, co-contraction stiffness and any equilibrium on the descending limb are
underestimated by a factor of 3–7 in the range where passive force matters. Because the Rust crate ports the
same constant and its parity fixtures are generated from the Python code, the Python↔Rust tests agree and
pin the value.

## Fix Specification

1. Add two fields to `MuscleParameters` (Python `hill_muscle.py`, Rust `model.rs`):
   `passive_strain_at_fmax: float = 0.6` and `passive_shape: float = 5.0` (OpenSim 4.6 `Thelen2003Muscle`
   defaults; validate `passive_strain_at_fmax > 0`, `passive_shape > 0`).
2. `force_length_passive(l_norm)`: return 0 for `l_norm <= 1`, else
   `(exp(passive_shape * (l_norm - 1) / passive_strain_at_fmax) - 1) / (exp(passive_shape) - 1)`.
   In Rust add `f_p_with_params(l_norm, shape, strain)` and make `f_p(l_norm)` call it with the defaults.
3. Backward compatibility: the old curve is exactly `passive_shape = 4.0, passive_strain_at_fmax = 1.0`.
   Mention this in the docstring and in the SPEC change fragment so a user can reproduce earlier results.
4. The batched Rust API takes a `(M, 7)` parameter matrix (`rust_muscle.py:220-222`). Do not silently
   reinterpret columns: add an `(M, 9)` variant or a keyword for the two new values and keep `(M, 7)`
   meaning "defaults".
5. Regenerate `rust_core/upstream-muscle/tests/fixtures/*.csv` from the corrected Python and commit.
6. Update the module docstring to cite Thelen (2003) eq. 3 for this curve and state the parameter values.

## Tests to Add

- `tests/unit/biomechanics/test_hill_passive_curve.py`:
  - `test_passive_reaches_fmax_at_reference_strain`: `force_length_passive(1.6) == 1.0` to 1e-12.
  - `test_passive_matches_thelen_table`: `(1.2, 0.02913), (1.3, 0.07586), (1.4, 0.18337), (1.5, 0.43076)` to 1e-4 (values printed above from the closed form with OpenSim defaults and confirmed against the equilibrated OpenSim muscle).
  - `test_legacy_parameters_reproduce_old_curve`: with `(4.0, 1.0)`, `f_p(1.5) == 0.119202922` to 1e-9.
  - optional, `requires_opensim`: compare against an equilibrated `Thelen2003Muscle` at three lengths to 1e-4.
- Rust: mirror the first two in `src/hill.rs` unit tests.

## Acceptance Criteria

- [ ] `f_p(1.6) = 1.0` in both languages with default parameters.
- [ ] Parity fixtures regenerated; `cargo test -p upstream-muscle` passes.
- [ ] Docstring names the source equation and both parameters.

## Size and Dependencies

M (two languages plus fixtures). Land together with UD-E-12 to regenerate fixtures once.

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
