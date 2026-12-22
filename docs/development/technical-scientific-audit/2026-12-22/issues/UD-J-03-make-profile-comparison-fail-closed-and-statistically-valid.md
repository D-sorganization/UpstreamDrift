# UD-J-03: Make Profile Comparison Fail Closed and Statistically Valid

| Field                    | Value                                                                                                   |
| ------------------------ | ------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-J-03`                                                                                               |
| Severity                 | Medium                                                                                                  |
| Category                 | scientific-accuracy                                                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                                                    |
| Independent Verification | Confirmed by independent verifier                                                                       |
| Domain                   | [UD-J](../domains/UD-J.md) — Estimation, Closed-Loop Null-Space Analysis, Perturbation and Optimisation |
| Suggested Issue Template | Physics                                                                                                 |
| Suggested Labels         | `physics`, `needs-triage`                                                                               |
| Size                     | M                                                                                                       |
| Suggested Assignee       | Low-level agent                                                                                         |
| Wave                     | 2                                                                                                       |
| Depends On               | `UD-J-10`                                                                                               |
| Related                  | None                                                                                                    |
| Shares Files With        | `UD-J-02`, `UD-J-10`, `UD-J-11`                                                                         |
| Owner Decision Needed    | No                                                                                                      |
| Prior Coverage           | none                                                                                                    |
| Baseline Commit          | `06eb3654b6e3`                                                                                          |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Ran the comparison on both analyser base classes. A profile whose every perturbed trial fails was declared the winner with confidence 0.9355. `perturbation_base` gave no warning. `analyzer_base`, which the finding had not executed, emits a partial-results warning (150 of 300 trials) but returns the same winner. Comparing a profile with itself returned "B" as the winner of every metric with confidence 0.0, so ties are never reported. Lowered to Medium for the same reason as UD-J-02: these analysers are exported by their packages but nothing outside tests calls them, and the shipped dashboard uses other code.

## Locations

- `src/shared/python/loop_nullspace/paired_statistics.py` (lines 133-147)
- `src/shared/python/perturbation/analyzer_base.py` (lines 363, 436-441)
- `src/shared/python/perturbation/config.py` (lines 56, 57)
- `src/shared/python/perturbation/perturbation_base.py` (lines 569-589, 587-589)

## Problem

`compare_profiles` (i) substitutes the single value `0.0` for a profile with no successful trial, which then
has the lowest mean on every "lower is better" metric and wins; (ii) reports `confidence = 1 − median(p)`,
which is not a confidence; (iii) applies an unpaired Mann–Whitney test to two samples generated with the same
seeds (common random numbers); (iv) picks the winner by counting metric means regardless of significance,
ties going to A, and equal means counted as a win for B; (v) treats lower final total energy as better.

## Evidence

`perturbation_base.py:587-589` and `:629-631`:

```python
                except (ValueError, RuntimeError):
                    continue
            return np.array(values) if values else np.array([0.0])
...
        winner = name_a if a_wins >= b_wins else name_b
        confidence = 1.0 - float(np.median(list(pvalues.values())))
        confidence = max(0.0, min(1.0, confidence))
```

`../evidence/UD-J/run.sh.txt r02_perturbation.py`, profile B sits on the torque limit so its nominal run succeeds and every
perturbed trial raises:

```
winner: B  confidence: 0.9355
  end_effector_speed_final     mean_a=2.661 mean_b=0 winner=A p=0.0645
  peak_end_effector_speed      mean_a=2.661 mean_b=0 winner=A p=0.0645
  total_energy_final           mean_a=9.857 mean_b=0 winner=B p=0.0645
  trajectory_rmse              mean_a=0.01081 mean_b=0 winner=B p=0.0645
  trajectory_max_deviation     mean_a=0.02436 mean_b=0 winner=B p=0.0645
=== B2. compare_profiles: identical profile vs itself ===
winner: B  confidence: 0.0 {'end_effector_speed_final': 'B', 'peak_end_effector_speed': 'B', 'total_energy_final': 'B', 'trajectory_rmse': 'B', 'trajectory_max_deviation': 'B'}
=== B3. two profiles that differ negligibly (1e-9), n=30: 'confidence' ===
winner: B  confidence: 0.1697 {'end_effector_speed_final': 0.83, 'peak_end_effector_speed': 0.83, 'total_energy_final': 0.83, 'trajectory_rmse': 1.0, 'trajectory_max_deviation': 1.0}
```

Refutation attempt: the reproduction uses `perturbation_base` (MuJoCo, Pinocchio, MyoSuite, OpenSim), which
drops failures silently (`:587-588`; `run_batch` likewise at `:533-534`). The Drake base does count them:
`analyzer_base.py:436-441` calls `_handle_partial_results`, which emits a `PartialResultsWarning` when the
pooled success rate is below `min_success_rate` (0.95) and raises only if `raise_on_partial_results` is set
(default `False`, `perturbation/config.py:57`). By reading, it still returns the `[0.0]` placeholder
(`analyzer_base.py:363`) and computes the winner and "confidence" from it (`:443-445`); that path was not
executed here.

## Why It Is Wrong

A sample with no observation carries no evidence; a placeholder value is fabricated data. `1 − p` is not the
probability that the winner is better (a p-value is computed under the null). With common random numbers the
correct analysis is paired (sign test, Wilcoxon signed-rank or a paired bootstrap on per-seed differences), as
`loop_nullspace/paired_statistics.py` already does. Total mechanical energy has no preferred direction.

## Impact

`ComparisonReport.winner` and `.confidence` for all five engine analyzers. A torque profile that fails in
every perturbed trial can be reported as the better profile with 0.94 "confidence".

## Fix Specification

1. In both files, `_collect_scalar` returns `(values, n_failed)`; never substitute `[0.0]`.
2. Collect all metrics for one profile in one pass per seed (one simulation per seed, not one per metric),
   keeping per-seed alignment: `rows_a[seed]`, `rows_b[seed]`, `None` on failure.
3. If either profile, taken separately, has a success rate below the existing
   `PerturbationConfig.min_success_rate` (0.95, `perturbation/config.py:56`), return a `ComparisonReport`
   with `winner=None`, `confidence=nan`, and a `reason` naming the failing profile and its failure count
   (and raise `PartialResultsError` when `raise_on_partial_results` is set). Apply this in both bases; the
   present pooled check in `analyzer_base.py:436-441` lets one fully failed profile hide behind the other.
4. For each metric use only seeds where both succeeded; compute per-seed differences `d = a − b`; report the
   mean difference, a seeded percentile-bootstrap 95 % interval (reuse the resampling helper pattern of
   `loop_nullspace/paired_statistics.py:133-147`), and a Wilcoxon signed-rank p-value
   (`scipy.stats.wilcoxon`, `zero_method="wilcox"`; if all differences are zero report p = 1).
5. Remove `total_energy_final` from the win logic; keep it as a reported difference only. Speed metrics:
   higher is better; deviation metrics: lower is better. A metric counts as a win only if its bootstrap
   interval excludes zero; otherwise it is `"tie"`.
6. `winner` is the profile with more significant wins, `None` on a tie. Replace `confidence` by
   `n_significant_metrics` and the per-metric intervals; if the field must remain for compatibility, set it to
   NaN and deprecate it in the docstring.
7. Apply Holm correction across the tested metrics and store adjusted p-values.

## Tests to Add

`tests/unit/perturbation/test_compare_profiles_statistics.py`:

- `test_all_failed_profile_never_wins`: toy analyzer whose profile B always raises → `winner is None`, reason
  mentions B.
- `test_identical_profiles_tie`: `winner is None`, every metric `"tie"`.
- `test_paired_detection`: profile B = A with `c0` raised by 1 % → speed metrics significant for B with
  n = 30 (unpaired test on the same data is not significant; assert the paired interval excludes zero).
- `test_energy_is_not_a_win_metric`.

## Acceptance Criteria

- [ ] No placeholder value is ever inserted for a failed profile.
- [ ] A profile below the success-rate threshold cannot be the winner.
- [ ] Identical profiles yield no winner.
- [ ] The reported quantities are per-seed paired differences with intervals.

## Size and Dependencies

M (about 300 lines across both bases and tests). Easier after UD-J-10.

## Reproduction Scripts

- [`run.sh.txt`](../evidence/UD-J/run.sh.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
