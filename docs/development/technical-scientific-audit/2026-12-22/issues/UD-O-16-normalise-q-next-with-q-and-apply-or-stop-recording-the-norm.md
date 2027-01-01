# UD-O-16: Normalise `q_next` With `q`, and Apply (Or Stop Recording) the Normaliser in the Baseline Trainer

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-16`                                                                                    |
| Severity                 | Medium                                                                                       |
| Category                 | implementation-bug                                                                           |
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
| Shares Files With        | None                                                                                         |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | none                                                                                         |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Locations

- `src/shared/python/neural_motion/baselines/classical.py` (lines 128)
- `src/shared/python/neural_motion/episodes/normalize.py` (lines 79-110)

## Problem

(a) `TrainOnlyNormalizer.transform` scales `q`, `v`, `u`, `a_native` but passes `q_next` through unchanged, so
a transformed episode has inputs and next-state targets on different scales. (b) `DynamicsBaselineTrainer`
accepts a `normalizer` and writes its `stats_digest` into the pilot card and the content digest, but never
applies it — the matrices are built from the raw store. (c) The "analytical_pendulum" baseline hard-codes the
synthetic fixture's generating equations and `dt = 0.05`, and the card's `analytical_beats_mlp` flag compares
an MLP with the exact data generator; `best_seed_metrics.train_mse/val_mse` fall back to the analytical
validation MSE when the MLP is skipped.

## Evidence

`normalize.py:99-103`:

```python
            q=_scaled("q", episode.q),  # type: ignore[arg-type]
            v=_scaled("v", episode.v),
            u=_scaled("u", episode.u),
            a_native=_scaled("a_native", episode.a_native),
            q_next=episode.q_next,
```

Reproduction `../evidence/UD-O/split_repro.py.txt`:

```
q scaled: True | q_next scaled: False | max|q_next - q shifted by one row| before: 0.0 after transform: 0.43799254256537457
```

`train.py` `_load_pilot_matrices` calls `build_trial_matrices(cfg.store, cfg.split, …)` with no reference to
`cfg.normalizer`; `_content_digest` includes `"normalizer_digest": … cfg.normalizer.stats_digest`.
`classical.py:128`: `dt = 0.05` … `return q + v * dt + 0.5 * a * dt * dt`.

## Why It Is Wrong

`q_next[t]` is `q[t+1]`; both must be mapped by the same affine transform or the learned map is not a dynamics
map in either unit system. A provenance field naming a normaliser asserts that it was part of the experiment.
A baseline that encodes the simulator's own equations is an oracle, valid only for that fixture and step size.

## Impact

Next-state models trained on transformed episodes learn a scale mismatch (0.44 standard deviations in the
fixture above). Pilot cards claim a normaliser that had no effect. Applied to any corpus other than the
software-contract fixture (e.g. the MuJoCo corpus in `episodes/mujoco_corpus.py`), the "analytical" row is
meaningless but still drives `analytical_beats_mlp`. The cards do carry the limitation
`software_contract_fixtures_only`, which bounds the damage.

## Fix Specification

1. `normalize.py`: scale `q_next` with the `q` statistics whenever `"q"` is in `channels`
   (`(q_next − mean["q"]) / std["q"]`), keeping the availability rule. Add `inverse_transform_channel(name,
array)` so predictions can be mapped back to physical units for reporting.
2. `train.py`: if `cfg.normalizer` is supplied, apply it to every episode before building matrices (pass a
   `transform` callable into `build_trial_matrices`) and report MSEs in physical units via the inverse
   transform; if not applied for any reason, set `normalizer_digest=None`. Assert that the normaliser was
   fitted on train trial ids only (store the fitting trial ids in `TrainOnlyNormalizer` and compare with
   `plan.ids_for("train")`).
3. `classical.py`: read the step from the episode (`np.diff(sample_times_s)`) instead of `dt = 0.05`; make
   `ANALYTICAL_PENDULUM` refuse (`ValueError`) unless every episode's `model_id` is the mock double pendulum
   it encodes; rename the card field to `fixture_oracle_beats_mlp`.
4. `_assemble_pilot_card`: when the MLP is skipped, set `best_seed_metrics` values to `None`, not to the
   analytical MSE.

## Tests to Add

`tests/unit/neural_motion/test_normalizer_q_next.py`: `test_q_next_equals_shifted_q_after_transform`
(max abs difference < 1e-12); `test_inverse_transform_roundtrip`.
`tests/unit/neural_motion/test_baseline_trainer_normalizer.py`: `test_normalizer_applied_or_digest_none`;
`test_normalizer_fitted_on_non_train_rejected`; `test_oracle_baseline_refuses_other_models`;
`test_skipped_mlp_reports_none_metrics`.

## Acceptance Criteria

- [ ] `split_repro.py` prints `q_next scaled: True` and an after-transform mismatch of 0.0.
- [ ] A pilot card never contains a `normalizer_digest` for a normaliser that was not applied.

## Size and Dependencies

M. Independent.

## Reproduction Scripts

- [`split_repro.py.txt`](../evidence/UD-O/split_repro.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
