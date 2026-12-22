# UD-O-13: Split Imitation Data by Demonstration and Stop Reporting Training Loss as Validation Loss

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-13`                                                                                    |
| Severity                 | Medium                                                                                       |
| Category                 | validation-gap                                                                               |
| Auditor Confidence       | Confirmed-Reproduced                                                                         |
| Independent Verification | Not independently re-verified                                                                |
| Domain                   | [UD-O](../domains/UD-O.md) — Robotics, Control, Learning, Neural Motion and Research Modules |
| Suggested Issue Template | Bug                                                                                          |
| Suggested Labels         | `bug`, `needs-triage`                                                                        |
| Size                     | M                                                                                            |
| Suggested Assignee       | Low-level agent                                                                              |
| Wave                     | 2                                                                                            |
| Depends On               | None                                                                                         |
| Related                  | None                                                                                         |
| Shares Files With        | `UD-O-14`                                                                                    |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | none                                                                                         |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Locations

- `src/learning/imitation/_bc.py` (lines 170-183, 175-183)
- `src/learning/imitation/_gail.py` (lines 164-167)

## Problem

`BehaviorCloning.train` pools all frames of all demonstrations and splits them with a random permutation.
Consecutive frames of a smooth trajectory are near-duplicates, so the "validation" set is interleaved with the
training set (and augmented copies made by `DemonstrationDataset.augment` straddle the split). When
`validation_split=0` the code still fills `history["val_loss"]`, using the first 100 training samples. The
GAIL-alias learner takes the first `n_val` frames unshuffled as validation, i.e. the opening of the first
demonstration.

## Evidence

`src/learning/imitation/_bc.py:175-183`:

```python
        indices = self._rng.permutation(n)
        train_idx = indices[n_val:]
        val_idx = indices[:n_val]

        train_obs = observations[train_idx]
        train_act = actions[train_idx]

        val_obs = observations[val_idx] if n_val > 0 else train_obs[:100]
        val_act = actions[val_idx] if n_val > 0 else train_act[:100]
```

Reproduction `../evidence/UD-O/bc_repro.py.txt` — six training demonstrations, three unseen demonstrations drawn from the
same generator. The stress fixture is deliberately adversarial (each demonstration's action is a smooth
per-demonstration signal, so interpolation between neighbouring frames works but generalisation does not):

```
(2) final train_loss           : 0.0020779678561528804
    reported val_loss (frames) : 0.0032477127775696283
    loss on held-out demos     : 0.7566472515884517
(3) validation_split=0.0 -> val_loss history is populated: [3.48213, 3.17107, 2.88836, 2.63712, 2.41285]
```

The reported validation loss is within a factor 1.6 of the training loss while the loss on unseen
demonstrations is ~230× larger.

## Why It Is Wrong

Validation must estimate error on trajectories not used for fitting. For time-series data the independent
unit is the trajectory (or subject), not the frame; frame-level random splits leak through temporal
autocorrelation (standard grouped/blocked cross-validation practice, e.g. Roberts et al., Ecography 2017). A
metric named `val_loss` that is computed on training samples is mislabelled.

## Impact

Learning curves and model selection based on `val_loss` are optimistic by an unbounded factor; over-fitting is
invisible. Any downstream "BC baseline" number (for example `src/research/neural_policy/bc_mlp_baseline.py`,
which uses this class) inherits the bias.

## Fix Specification

1. `DemonstrationDataset.to_transitions` / `to_state_action_pairs`: add `return_groups: bool = False`; when
   true also return an integer array `groups` (demonstration index per row). `augment` must copy the source
   demonstration's group id into `metadata["source_demo"]`, and grouping must use that id so augmented copies
   stay with their original.
2. `BehaviorCloning.train`, the GAIL-alias learner and DAgger's aggregation: split by group. Permute the unique
   group ids with the learner's RNG, assign whole groups to validation until at least
   `validation_split × n_frames` frames are reached; if there is only one group and `validation_split > 0`
   raise `ValueError("need ≥2 demonstrations for a validation split")` (offer an explicit
   `split_mode="blocked"` that holds out the final contiguous fraction of each demonstration, never a random
   frame split).
3. When no validation data exists, leave `history["val_loss"]` empty (or fill with `float("nan")`) and document
   it; remove the `train_obs[:100]` substitution.
4. Record `history["val_groups"]` (ids held out) for reproducibility.

## Tests to Add

`tests/learning/test_imitation_validation_split.py`:

- `test_no_demonstration_appears_in_both_splits` (inspect returned group ids).
- `test_augmented_copies_follow_source_demo`.
- `test_zero_validation_split_reports_no_val_loss`.
- `test_single_demo_random_split_rejected`.
- `test_group_split_detects_overfit`: fixture from `bc_repro.py`; assert `val_loss > 20 × train_loss`.

## Acceptance Criteria

- [ ] `bc_repro.py` (2) reports a validation loss of the same order as the held-out-demo loss.
- [ ] `validation_split=0` produces no numeric `val_loss`.

## Size and Dependencies

M. Independent.

## Reproduction Scripts

- [`bc_repro.py.txt`](../evidence/UD-O/bc_repro.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
