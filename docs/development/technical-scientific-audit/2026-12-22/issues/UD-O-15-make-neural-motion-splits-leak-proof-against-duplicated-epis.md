# UD-O-15: Make Neural-Motion Splits Leak-Proof Against Duplicated Episodes

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-15`                                                                                    |
| Severity                 | Medium                                                                                       |
| Category                 | validation-gap                                                                               |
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
| Shares Files With        | None                                                                                         |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | none                                                                                         |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Locations

- `src/shared/python/neural_motion/episodes/record.py` (lines 245-274, 250-253)
- `src/shared/python/neural_motion/episodes/splits.py` (lines 109)

## Problem

`build_family_splits` promises "Near-duplicates and augmentations … always land in the same split", but it
groups only by the caller-supplied `family_id`. The helper meant to catch copies, `detect_source_aliases`,
hashes `content_payload_digest()`, which includes `trial_id`, `family_id` and `ancestry` — so two episodes
with identical numerical content but different ids can never collide, and the content branch of the detector
is dead. The detector is also never called by the split builder. Identical data filed under two family ids is
therefore split across train/val/test.

## Evidence

`record.py:250-253`:

```python
        payload: dict[str, Any] = {
            "trial_id": self.trial_id,
            "family_id": self.family_id,
            "model_id": self.model_id,
```

`splits.py:109` (`families[episode.family_id].append(episode)`) groups by `family_id` only; no call to `detect_source_aliases` in the function.

Reproduction `../evidence/UD-O/split_repro.py.txt` (12 payloads, each stored twice under different trial/family ids;
ratios 0.6/0.2/0.2):

```
alias groups detected by detect_source_aliases: 0
identical-content pairs assigned to DIFFERENT splits by build_family_splits: 9 of 12
   payload 0: orig -> test  | copy -> train
   payload 2: orig -> val   | copy -> test
   payload 3: orig -> train | copy -> val
```

Refutation attempt: the existing unit test `test_source_copy_alias_detection_and_workbook_lineage` passes
because both of its episodes share `family_id` and a `workbook:` ancestry tag — it exercises the lineage
branch, not the content branch.

## Why It Is Wrong

A held-out split is only held out if no member (or copy of a member) is in the training set. Content identity
must be computed from the numerical payload and the modelling context, not from labels that differ between
copies.

## Impact

Test/validation scores for any neural-motion surrogate trained on a corpus containing re-exported or
re-labelled trials are inflated; the split plan's `content_digest` gives false assurance.

## Fix Specification

1. Add `EpisodeRecord.numeric_payload_digest()` hashing only: `model_id`, `control_basis`, `units`,
   `joint_names`, `sample_times_s`, `q`, `v`, `u`, `a_native`, `q_next`, `coefficients` (array digests as
   today). Leave `content_payload_digest()` unchanged (it is a store identity).
2. `detect_source_aliases`: use `numeric_payload_digest()` for the `content:` groups.
3. `build_family_splits`: before allocation, merge families that share an alias group (union–find over
   `family_id` using the groups from step 2 and the lineage groups); allocate merged super-families as one
   unit; record the merges in the plan (`merged_families: dict[str, tuple[str, ...]]`) and include them in the
   plan digest. Provide `on_alias="merge" | "raise"` (default `"merge"`).
4. Optional near-duplicate guard: also group episodes whose arrays agree to 1e-9 after rounding (digest of
   `np.round(x, 9)`); document the tolerance.

## Tests to Add

`tests/unit/neural_motion/test_split_alias_leakage.py`:

- `test_identical_payload_different_ids_detected` (alias group of size 2).
- `test_aliases_across_families_share_a_split` (reproduction; zero cross-split pairs).
- `test_on_alias_raise`.
- `test_plan_digest_changes_when_merge_changes`.

## Acceptance Criteria

- [ ] `split_repro.py` prints 12 alias groups and 0 cross-split pairs.
- [ ] Existing NM-03 tests pass.

## Size and Dependencies

S–M. Independent.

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
