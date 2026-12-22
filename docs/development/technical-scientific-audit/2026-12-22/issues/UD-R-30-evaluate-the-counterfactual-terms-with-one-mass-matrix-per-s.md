# UD-R-30: Evaluate the Counterfactual Terms With One Mass Matrix per Sample

| Field                    | Value                                                                       |
| ------------------------ | --------------------------------------------------------------------------- |
| Audit ID                 | `UD-R-30`                                                                   |
| Severity                 | Low                                                                         |
| Category                 | numerical-method                                                            |
| Auditor Confidence       | Confirmed-Reproduced                                                        |
| Independent Verification | Not independently re-verified                                               |
| Domain                   | [UD-R](../domains/UD-R.md) — Findings Still Open From the 2026-10-16 Review |
| Suggested Issue Template | Physics                                                                     |
| Suggested Labels         | `physics`, `needs-triage`                                                   |
| Size                     | S                                                                           |
| Suggested Assignee       | Low-level agent                                                             |
| Wave                     | 3                                                                           |
| Depends On               | None                                                                        |
| Related                  | `UD-B-14`                                                                   |
| Shares Files With        | `UD-B-07`, `UD-B-14`                                                        |
| Owner Decision Needed    | No                                                                          |
| Prior Coverage           | F-UD-028 (Low) — **still present**. Cost only; no wrong number was found    |
| Baseline Commit          | `06eb3654b6e3`                                                              |

## Locations

- `src/shared/python/simulation_backends/ztcf_zvcf.py` (lines 633-642, 637-642)

## Problem

For every sample the trajectory evaluator calls four functions that each rebuild and factor the same mass
matrix. Two of the five output arrays are copies of two others.

## Evidence

`ztcf_zvcf.py:637-642`:

```python
        ztcf[idx] = ztcf_acceleration(provider, q_i, v_i)
        zvcf[idx] = zvcf_acceleration(provider, q_i, tau_i)
        control_preserved[idx] = zero_velocity_control_preserved_acceleration(
            provider, q_i, tau_i
        )
        drift[idx], control[idx] = drift_and_control_split(provider, q_i, v_i, tau_i)
```

`../evidence/UD-R/repro_f028.py.txt`:

```text
samples=50  mass_matrix calls=300 (6.0/sample)  bias_forces calls=200 (4.0/sample)
drift == ztcf bitwise: True
```

## Why It Is Wrong

At one state the three distinct results share `M(q)`; one mass matrix, two bias evaluations and one solve with
three right-hand sides are enough.

## Impact

Six times the mass-matrix work and twice the bias work needed on each trajectory (`src/sim_run/counterfactual_run.py:77`).

## Fix Specification

1. Add `_pointwise_terms(provider, q, v, tau)` for unconstrained providers. Compute `M = mass_matrix(q)`,
   `h_v = bias_forces(q, v)` and `h_0 = bias_forces(q, 0)`; apply the shape and finiteness checks that
   `_solve_mass` and the four public functions apply now; solve once with
   `np.linalg.solve(M, np.column_stack((-h_v, tau, tau - h_0)))`.
2. In the loop, set `ztcf = drift = column 0`, `zvcf = control = column 1`, `control_preserved = column 2`.
3. When `is_constrained_provider(provider)` is true, keep the present calls: the reaction force must be solved
   again for each case.
4. Leave the four public single-state functions unchanged.

## Tests to Add

In `tests/unit/simulation_backends/test_ztcf_zvcf.py`: `test_trajectory_evaluation_call_counts` (one `mass_matrix` and
two `bias_forces` calls per sample) and `test_trajectory_matches_single_state_functions` (`rtol=1e-12`; a solve with
several right-hand sides need not be bit-identical).

## Acceptance Criteria

- [ ] `repro_f028.py` prints 1.0 and 2.0 calls per sample.
- [ ] `test_ztcf_zvcf.py` and `test_constrained_ztcf_zvcf.py` pass.

## Size and Dependencies

S. Independent of UD-R-04, which edits the shape guard in the same file.

## Reproduction Scripts

- [`repro_f028.py.txt`](../evidence/UD-R/repro_f028.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
