# UD-O-14: Restore the Saved Network Configuration When Loading an Imitation Policy

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-14`                                                                                    |
| Severity                 | Medium                                                                                       |
| Category                 | implementation-bug                                                                           |
| Auditor Confidence       | Confirmed-Reproduced                                                                         |
| Independent Verification | Not independently re-verified                                                                |
| Domain                   | [UD-O](../domains/UD-O.md) — Robotics, Control, Learning, Neural Motion and Research Modules |
| Suggested Issue Template | Bug                                                                                          |
| Suggested Labels         | `bug`, `needs-triage`                                                                        |
| Size                     | S                                                                                            |
| Suggested Assignee       | Low-level agent                                                                              |
| Wave                     | 2                                                                                            |
| Depends On               | None                                                                                         |
| Related                  | None                                                                                         |
| Shares Files With        | `UD-O-13`                                                                                    |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | none                                                                                         |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Locations

- `src/learning/imitation/_bc.py` (lines 260-309, 276, 284-309)

## Problem

`save()` stores the training configuration (including the hidden-layer activation) as `config_json`; `load()`
restores only the weight arrays and the two dimensions. A policy trained with `tanh` and loaded into a learner
constructed with defaults is evaluated with `relu`, silently changing every prediction.

## Evidence

`_bc.py:276`: `save_data["config_json"] = np.array(json.dumps(self.config.to_dict()))`; in `load`
(`_bc.py:284-309`) the only keys read are `observation_dim`, `action_dim`, `num_layers`, `layer_{i}_W`,
`layer_{i}_b`.

Reproduction `../evidence/UD-O/bc_repro.py.txt` (1):

```
(1) saved activation: tanh | activation after load(): relu
    prediction before save: [-1.04912636  0.30251151]
    prediction after load : [-0.44277814 -0.24772004]
    max abs difference    : 0.6063482159145301
```

## Why It Is Wrong

A serialised model must round-trip: `load(save(m)).predict(x) == m.predict(x)`. The activation function is
part of the function the weights parameterise.

## Impact

Wrong actions from any reloaded non-default policy, with no error. Evaluation of saved checkpoints can differ
from the training-time evaluation.

## Fix Specification

1. In `BehaviorCloning.load` (and the GAIL-alias and DAgger loaders): if `"config_json" in data`, parse it and
   rebuild `self.config = TrainingConfig(**json.loads(str(data["config_json"])))` (use a
   `TrainingConfig.from_dict` that ignores unknown keys and validates through `__post_init__`).
2. Validate that the loaded layer shapes match `[observation_dim, *config.hidden_sizes, action_dim]`; raise
   `ValueError` on mismatch.
3. If `config_json` is absent (older files), keep the current configuration but log a WARNING that the
   activation could not be verified.
4. Set dropout masks off at inference regardless of the loaded dropout value (already the case — keep).

## Tests to Add

`tests/learning/test_imitation_checkpoint_roundtrip.py`:

- `test_roundtrip_predictions_identical` parametrised over `activation ∈ {relu, tanh, identity}` and learner
  class ∈ {BC, GAIL-alias, DAgger}: `np.testing.assert_allclose(before, after, rtol=0, atol=1e-12)` with the
  loading learner constructed with default config.
- `test_shape_mismatch_raises`.
- `test_legacy_file_without_config_warns`.

## Acceptance Criteria

- [ ] `bc_repro.py` (1) prints a max abs difference of 0.0.

## Size and Dependencies

S. Independent.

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
