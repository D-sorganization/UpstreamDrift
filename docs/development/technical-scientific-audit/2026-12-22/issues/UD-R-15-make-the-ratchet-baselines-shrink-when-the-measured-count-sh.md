# UD-R-15: Make the Ratchet Baselines Shrink When the Measured Count Shrinks

| Field                    | Value                                                                                   |
| ------------------------ | --------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-R-15`                                                                               |
| Severity                 | Medium                                                                                  |
| Category                 | validation-gap                                                                          |
| Auditor Confidence       | Confirmed-Reproduced                                                                    |
| Independent Verification | Not independently re-verified                                                           |
| Domain                   | [UD-R](../domains/UD-R.md) — Findings Still Open From the 2026-10-16 Review             |
| Suggested Issue Template | Bug                                                                                     |
| Suggested Labels         | `bug`, `needs-triage`                                                                   |
| Size                     | S                                                                                       |
| Suggested Assignee       | Low-level agent                                                                         |
| Wave                     | 2                                                                                       |
| Depends On               | None                                                                                    |
| Related                  | `UD-R-10`                                                                               |
| Shares Files With        | `UD-R-10`, `UD-R-11`                                                                    |
| Owner Decision Needed    | No                                                                                      |
| Prior Coverage           | F-UD-010 (Medium) — **still present** (one counter, `noqa_F841`, was tightened 22 → 10) |
| Baseline Commit          | `06eb3654b6e3`                                                                          |

## Locations

- `scripts/ci/check_error_handling_ratchet.py`
- `scripts/ci/lod_baseline.txt`
- `scripts/config/error_handling_baseline.json`

## Problem

Each ratchet compares a measured count to a committed baseline and fails only when the count is higher. When
the count falls, the script prints "IMPROVED" and exits 0 without requiring the baseline to follow. The slack
between baseline and reality is head-room for regressions.

## Evidence

Run at this checkout:

```
check_error_handling_ratchet.py : IMPROVED noqa_F401: was 711, now 216 (-495); raw_popen: was 42, now 26 (-16)
suppression ratchet             : bare_type_ignore: was 60, now 36 (-24); bare_noqa: was 3, now 2
hardcoded-style ratchet         : 165 -> 153 (-12)
```

So 495 new `# noqa: F401`, 16 new raw `Popen` calls, 24 new bare `# type: ignore` and 12 new hard-coded style
sites can be added today without any gate failing.

## Why It Is Wrong

A ratchet is defined by not slipping back. `AGENTS.md` ("Git Safety"): "Never loosen a tolerance, performance
budget or coverage floor to turn CI green" — an untightened baseline is a standing loosened budget.

## Impact

The error-handling rules of ADR-0016 (`raw_popen`, blind excepts) can regress by the amounts above unnoticed.

## Fix Specification

1. In each ratchet script, treat `measured < baseline` as a failure on `main`-targeting PRs with the message
   "count improved: lower <key> in <baseline file> to <measured> in this PR". Keep exit 0 only when
   `measured == baseline`. Provide `--write-baseline` to update the file.
2. In one PR, run every ratchet with `--write-baseline` and commit the lowered baselines
   (`noqa_F401` 216, `raw_popen` 26, `bare_type_ignore` 36, `bare_noqa` 2, hardcoded-style 153; re-measure at
   implementation time).
3. For `scripts/ci/lod_baseline.txt` (426 lines) and the DRY baseline (5,095 entries + 604 quarantined), add a
   line-count ceiling stored next to the file and fail when the file has more lines than the ceiling or fewer
   lines than the ceiling without the ceiling being lowered.
4. Do not change what the ratchets count in this PR (that is UD-R-10).

## Tests to Add

`tests/unit/ci/test_ratchet_requires_tightening.py`: for the shared comparison function, baseline 10 /
measured 7 → non-zero exit and the message contains "lower"; 10/10 → exit 0; 10/11 → non-zero.

## Acceptance Criteria

- [ ] Every ratchet baseline equals its measured value on `main`.
- [ ] A PR that reduces a count without lowering the baseline fails with the instructive message.

## Size and Dependencies

S–M. Do before or with UD-R-10.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
