# UD-H-02: Read the Receipt's Acceptance Block Instead of Defaulting the Tool Verdict to PASSED

| Field                    | Value                                                                                                 |
| ------------------------ | ----------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-H-02`                                                                                             |
| Severity                 | High                                                                                                  |
| Category                 | validation-gap                                                                                        |
| Auditor Confidence       | Confirmed-Reproduced                                                                                  |
| Independent Verification | Confirmed by independent verifier                                                                     |
| Domain                   | [UD-H](../domains/UD-H.md) — Motion Matching Pipeline, Club-Only Matching, Loaders and Matching Tools |
| Suggested Issue Template | Bug                                                                                                   |
| Suggested Labels         | `bug`, `needs-triage`                                                                                 |
| Size                     | S                                                                                                     |
| Suggested Assignee       | Low-level agent                                                                                       |
| Wave                     | 1                                                                                                     |
| Depends On               | None                                                                                                  |
| Related                  | None                                                                                                  |
| Shares Files With        | `UD-G-03`, `UD-G-10`                                                                                  |
| Owner Decision Needed    | No                                                                                                    |
| Prior Coverage           | none                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                        |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

I ran the tool's own summary and verdict functions over every committed receipt they accept. All 28 produced `PASSED`. Of these, 18 carry `acceptance.status: REJECTED` and the other 10 have no acceptance block; none contains the `constrained_ik` block the verdict depends on. One receipt with a 311 mm whole-run root tracking RMS also reads `PASSED`. The badge in the Motion Matching tile uses this value directly, so without constrained IK it cannot fail. Fix note: an existing test, `test_summarise_receipt_default_mujoco` in `tests/unit/motion_matching/test_pink_pipeline_receipts.py`, asserts that both flags are `True` when the block is absent. It pins the defect and must be changed with the fix, which the specification does not mention. Related to UD-G-03 but not a duplicate: a different function that never reads the acceptance block at all.

## Locations

- `docs/development/full_body_models/evidence/ground_support/anthro_driver/receipt.json`
- `src/shared/python/motion_matching/acceptance.py`
- `src/shared/python/motion_matching/pipeline/receipt.py` (lines 218-219)
- `src/tools/motion_matching/gui.py` (lines 1001, 968-969)
- `src/tools/motion_matching/pipeline.py` (lines 107-111, 107-115, 472-474)

## Problem

After a matching run, the Motion Matching tool shows an acceptance badge. The badge is derived from two
flags of the optional `ik.constrained_ik` block; when that block is absent — which is the case for every
run without constrained IK — both flags default to `True` and the badge reads `PASSED`. The receipt's own
`acceptance` block, which the pipeline computes for every run, is never read.

## Evidence

`src/tools/motion_matching/pipeline.py:472-474`:

```python
    constrained = receipt["ik"].get("constrained_ik") or {}
    all_frames_converged = constrained.get("all_frames_converged", True)
    is_qualified = constrained.get("is_qualified", True)
```

`src/tools/motion_matching/pipeline.py:107-111`:

```python
    is_qual = summary.get("is_qualified")
    converged = summary.get("all_frames_converged")
    if is_qual is True and (converged is True or converged is None):
        verdict = "PASSED"
```

The pipeline writes the real verdict at `src/shared/python/motion_matching/pipeline/receipt.py:218-219`
(`verdict = evaluate(receipt_dict, horizon=Horizon.G3)`; `receipt_dict["acceptance"] = verdict.as_dict()`)
and labels the run `"... not a fit, not acceptance"` (`receipt.py:209-212`).

Reproduction (`../evidence/UD-H/t12_verdict.py.txt`; the two functions are executed verbatim from the source file because
importing the module pulls in `cv2`):

```python
for p in glob("docs/development/full_body_models/evidence/**/receipt.json", recursive=True):
    r = json.load(open(p)); s = summarise_receipt(r)
    _, verdict = extract_five_metrics_and_acceptance(s)
    own = (r.get("acceptance") or {}).get("status")
```

Output:

```
ground_support/anthro_driver/receipt.json | tool verdict: PASSED | receipt.acceptance keys: ['gates', 'horizon', 'is_physically_accepted', 'qualification_note', 'status'] | receipt.qualification: parity); not a fit, not acceptance
...
18 receipts -> ('summarise failed', 'ValueError')
18 receipts -> ('PASSED', 'REJECTED', 'no constrained_ik block')
10 receipts -> ('PASSED', 'None', 'no constrained_ik block')
```

For `ground_support/anthro_driver/receipt.json` the receipt says
`{'horizon': 'G3', 'is_physically_accepted': False, 'status': 'REJECTED', 'qualification_note': 'Physical or kinematic thresholds violated'}`
with a failed gate `whole_marker_rmse_m: 63.06 mm > 60.00 mm`.

## Why It Is Wrong

A missing measurement is not a pass. The receipt already carries the authoritative verdict
(`acceptance.status`), computed by `motion_matching.acceptance.evaluate`; a display that reads `PASSED` for
every receipt it can read (28 of 28, 18 of them rejected by the pipeline) is a gate that cannot fail. The repository's own rule in `CLAUDE.md`
("a mock-only success ... is not acceptance evidence") and the receipt text "not a fit, not acceptance"
say the opposite of the badge.

## Impact

Every user of the Motion Matching tile sees a green `PASSED` badge next to runs the pipeline rejected.
The existing test (`tests/tools/motion_matching/test_motion_matching_gui.py:226-248`) feeds hand-made
summaries and never a real receipt, so it cannot catch this.

## Fix Specification

1. In `summarise_receipt` remove both `True` defaults: use `constrained.get("all_frames_converged")` and
   `constrained.get("is_qualified")` (so they are `None` when the block is absent).
2. Add `"acceptance_status": (receipt.get("acceptance") or {}).get("status")` and
   `"is_physically_accepted": (receipt.get("acceptance") or {}).get("is_physically_accepted")` to the summary.
3. Rewrite the verdict rule in `extract_five_metrics_and_acceptance`:
   - `REJECTED` if `acceptance_status == "REJECTED"` or `is_qualified is False` or `all_frames_converged is False`;
   - `PASSED` only if `acceptance_status` is the accepted value written by `acceptance.evaluate`
     (read the enum in `src/shared/python/motion_matching/acceptance.py`; do not hard-code a guess) **and**
     neither constrained-IK flag is `False`;
   - `UNCLASSIFIED` otherwise (including receipts with no `acceptance` block).
4. Show `acceptance.qualification_note` and the names of failed gates in the results text.
5. Do not change `acceptance.evaluate` or any threshold.

## Tests to Add

`tests/tools/motion_matching/test_motion_matching_gui.py`:

- `test_verdict_matches_committed_receipt_acceptance` — parametrised over every
  `docs/development/full_body_models/evidence/**/receipt.json` that `summarise_receipt` accepts; assert the
  verdict is `REJECTED` when `acceptance.status == "REJECTED"` and never `PASSED` when the block is absent.
- `test_summary_without_constrained_block_has_no_qualification_claim` — assert
  `summary["is_qualified"] is None`.

## Acceptance Criteria

- [ ] `../evidence/UD-H/t12_verdict.py.txt` prints no row whose first element is `PASSED` and second is `REJECTED` or `None`.
- [ ] `summarise_receipt` contains no `.get(..., True)`.
- [ ] The badge text for `ground_support/anthro_driver/receipt.json` is `REJECTED`.

## Size and Dependencies

S. Independent.

## Reproduction Scripts

- [`t12_verdict.py.txt`](../evidence/UD-H/t12_verdict.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
