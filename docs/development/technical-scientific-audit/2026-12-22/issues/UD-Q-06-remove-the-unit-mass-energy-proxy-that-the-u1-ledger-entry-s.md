# UD-Q-06: Remove the Unit-Mass Energy Proxy That the U1 Ledger Entry Says Is Gone

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-Q-06`                                                                                                            |
| Severity                 | Medium                                                                                                               |
| Category                 | numerical-method                                                                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                 |
| Independent Verification | Not independently re-verified                                                                                        |
| Domain                   | [UD-Q](../domains/UD-Q.md) — Scientific Governance: Design Manual, SPEC, Ledgers and Validation Evidence Versus Code |
| Suggested Issue Template | Physics                                                                                                              |
| Suggested Labels         | `physics`, `needs-triage`                                                                                            |
| Size                     | S                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 2                                                                                                                    |
| Depends On               | None                                                                                                                 |
| Related                  | None                                                                                                                 |
| Shares Files With        | None                                                                                                                 |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | New. The defect class is the one #9477 (U1) was opened for.                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Locations

- `src/shared/python/pendulum_simulator/cross_engine_perturbation.py` (lines 515)

## Problem

The U1 acceptance evidence states that cross-engine total energy is now "joules rather than a unit-mass velocity
proxy". The final fallback in `_compute_trial_energy` is still that proxy, and potential energy silently becomes
zero when the engine does not expose it.

## Evidence

`cross_engine_perturbation.py:515`, `:525-527`:

```python
        pe_val = pe if pe is not None else 0.0
...
        v_vec = np.asarray(v, dtype=float)
        default_mass = float(getattr(engine, "default_mass", 1.0))
        return 0.5 * default_mass * float(np.dot(v_vec, v_vec)) + pe_val
```

The function's docstring says it returns "total mechanical energy in Joules (J)" (`:498`).

Reproduction (`../evidence/UD-Q/repro_energy_fallback.py.txt`, `v=(3,4)`):

```text
bare engine  'total energy [J]': 12.5   (0.5*1.0*|v|^2 = 12.5 )
KE-only engine 'total energy [J]': 12.5  (PE silently 0)
```

A related proxy at `:480-483` treats a scalar `mass` attribute as `0.5·m·|q̇|²` with generalized velocities.

Refutation attempt: the cited tests might cover the fallback. They cover mass scaling, the single-link analytic
case and native-method lookup. None asserts what happens when no mass information exists.

## Why It Is Wrong

`0.5·|q̇|²` has units rad²/s² for a revolute chain, not joules. Kinetic energy without potential energy is not total
energy. Both are returned under the label `total_energy_final` and enter the cross-engine coefficient of variation.

## Impact

Any engine adapter registered with the runner that lacks energy and mass accessors contributes a non-physical
"energy" to the comparison, which is how #2021 recorded cross-engine CVs above 1. The two adapters used by the
committed receipt both expose native energy, so that receipt is unaffected.

## Fix Specification

1. Replace lines 525–527 with a raise of a domain error (for example `StateError` from `core.contracts.exceptions`)
   that names the engine and says no energy or mass information is available.
2. Replace line 515 so that a missing potential energy with an available kinetic energy also raises, unless the
   engine declares `gravity_free = True`.
3. In `_eval_mass_or_inertia_energy` remove the scalar-`mass` branch for `len(v) > 1` (`:480-483`).
4. In `run_comparison`, catch the error per engine and mark the metric unavailable with a reason, the way
   `cv_summary` already carries a `reason` field.
5. Leave the ledger text as is once the code matches it.

## Tests to Add

- A bare engine raises; the run result records `total_energy_final` as unavailable for that engine.
- A kinetic-only engine raises unless `gravity_free` is set.

## Acceptance Criteria

- [ ] `../evidence/UD-Q/repro_energy_fallback.py.txt` raises for both stub engines.
- [ ] `grep -n "default_mass" src/shared/python/pendulum_simulator/cross_engine_perturbation.py` returns nothing.
- [ ] `tests/unit/engines/pendulum/test_unified_perturbation_receipt.py` still passes.

## Size and Dependencies

S. None.

---

## Reproduction Scripts

- [`repro_energy_fallback.py.txt`](../evidence/UD-Q/repro_energy_fallback.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
