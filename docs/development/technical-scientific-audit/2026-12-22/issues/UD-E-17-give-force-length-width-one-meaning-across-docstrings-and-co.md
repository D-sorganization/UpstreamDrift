# UD-E-17: Give `force_length_width` One Meaning Across Docstrings and Code

| Field                    | Value                                                               |
| ------------------------ | ------------------------------------------------------------------- |
| Audit ID                 | `UD-E-17`                                                           |
| Severity                 | Low                                                                 |
| Category                 | docs-vs-code                                                        |
| Auditor Confidence       | Confirmed-By-Reading                                                |
| Independent Verification | Not independently re-verified                                       |
| Domain                   | [UD-E](../domains/UD-E.md) — OpenSim Engine Layer and Muscle Models |
| Suggested Issue Template | Bug                                                                 |
| Suggested Labels         | `bug`, `needs-triage`                                               |
| Size                     | S                                                                   |
| Suggested Assignee       | Low-level agent                                                     |
| Wave                     | 3                                                                   |
| Depends On               | None                                                                |
| Related                  | None                                                                |
| Shares Files With        | `UD-E-05`, `UD-E-06`, `UD-E-12`, `UD-K-16`                          |
| Owner Decision Needed    | No                                                                  |
| Prior Coverage           | none                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                      |

## Locations

- `rust_core/upstream-muscle/src/hill.rs` (lines 23)
- `src/shared/python/biomechanics/hill_muscle.py` (lines 82-84, 97)
- `src/shared/python/biomechanics/rust_muscle.py` (lines 62-64, 64)

## Problem

Three descriptions of one parameter disagree. `hill_muscle.py:97` calls `force_length_width` an "Alias for
Gaussian shape parameter gamma"; the code squares it to obtain gamma; `rust_muscle.f_l` says the width
"defaults to 0.56 / Thelen 2003". The actual default is `sqrt(0.45) = 0.6708`.

## Evidence

`hill_muscle.py:97`: `force_length_width: Alias for Gaussian shape parameter gamma (dimensionless).` and `:107`: `self._force_length_gamma = force_length_width**2`.

`rust_muscle.py:64`: `width: Optional Gaussian width (defaults to 0.56 / Thelen 2003).`

`hill.rs:23`: `pub const DEFAULT_FORCE_LENGTH_WIDTH: f64 = 0.6708203932499369;`

## Why It Is Wrong

The curve is `exp(-(l - 1)^2 / gamma)` with Thelen's `gamma = 0.45`. A caller who follows the docstring and
passes `force_length_width = 0.45` gets `gamma = 0.2025` and `f_l(1.4) = exp(-0.16 / 0.2025) = 0.454` instead
of 0.701. Neither 0.56 nor "alias for gamma" describes what the code does.

## Impact

Latent: wrong active force (35 % low at 1.4 `l_opt` in the example) for any caller who trusts the docstring.

## Fix Specification

1. Change `hill_muscle.py:97` to: "`force_length_width`: square root of the Gaussian shape parameter gamma (`gamma = width**2`); default `sqrt(0.45) = 0.6708` reproduces Thelen (2003) `gamma = 0.45`."
2. Change `rust_muscle.py:64` to "defaults to `sqrt(0.45) = 0.6708`, i.e. Thelen (2003) gamma = 0.45".
3. Do not change the numerical behaviour or the Rust constant (the sidekick-style API baselines and parity fixtures depend on it).

## Tests to Add

- `tests/unit/biomechanics/test_force_length_width_contract.py`: `HillMuscleModel(params).force_length_active(1.4) == exp(-0.16 / 0.45)` to 1e-12 with the default; with `force_length_width = 0.5`, equals `exp(-0.16 / 0.25)`.

## Acceptance Criteria

- [ ] The three docstrings state the same definition and the same default value.

## Size and Dependencies

S. Independent.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
