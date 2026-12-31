# UD-Q-12: Void the Retracted Drake G1 Receipt in Place

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-Q-12`                                                                                                            |
| Severity                 | Low                                                                                                                  |
| Category                 | evidence-integrity                                                                                                   |
| Auditor Confidence       | Confirmed-By-Reading                                                                                                 |
| Independent Verification | Not independently re-verified                                                                                        |
| Domain                   | [UD-Q](../domains/UD-Q.md) — Scientific Governance: Design Manual, SPEC, Ledgers and Validation Evidence Versus Code |
| Suggested Issue Template | Bug                                                                                                                  |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                |
| Size                     | S                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 3                                                                                                                    |
| Depends On               | None                                                                                                                 |
| Related                  | None                                                                                                                 |
| Shares Files With        | None                                                                                                                 |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | The repository retracted this receipt itself (#10363). The residue is new.                                           |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Locations

- `src/shared/python/motion_matching/ledger.py` (lines 369-392)

## Problem

The receipt still states `"is_physically_accepted": true`, `"status": "PASSED"`, all-zero marker errors, an all-zero
capture hash, and "Drake native trajectory optimization milestone reaches G1 independently". The retraction lives
only in a sibling file.

## Evidence

`reevaluation.json:6`: "Retracted: the PASSED verdict came from a hard-coded physical audit, target markers copied
as the fit (RMSE 0 by construction), a silent warm-start fallback when the Drake plant failed, and an all-zero
capture hash. Void under MS-100; see #10363."

`receipt.json:93-94`:

```json
    "is_physically_accepted": true,
    "status": "PASSED",
```

Refutation attempt: the generator might still fabricate. It does not; `full_body_fit.py` no longer contains the
hard-coded audit values. The motion-matching ledger is fail-closed and does not trust the receipt's own verdict
(`motion_matching/ledger.py:369-392`).

## Why It Is Wrong

A file under `evidence/` that reads PASSED on its own is evidence to any reader or tool that opens only that file.
The waiver list keeps it exempt from the validator that would flag the placeholder hash.

## Impact

Low. Risk of a future consumer, report or reviewer reading the receipt alone.

## Fix Specification

1. Add top-level fields to `receipt.json`: `"retracted": true`, `"retraction": "<text of reevaluation note>"`,
   `"superseded_by": "reevaluation.json"`. Set `acceptance.is_physically_accepted` to `false` and
   `acceptance.status` to `"RETRACTED"`. Keep the original values under `"original_claim"` for the record.
2. Change `qualification` to "RETRACTED — see reevaluation.json (#10363)".
3. Remove this path from the waiver list once the evidence validator accepts a retracted receipt.
4. Add a rule to the evidence validator: a receipt with a sibling `reevaluation.json` whose verdict is `REJECTED`
   must itself carry `retracted: true`.

## Tests to Add

- The validator rule in step 4, with a fixture pair that violates it.

## Acceptance Criteria

- [ ] `grep -n '"status": "PASSED"' evidence/matched/driver_g1_drake/receipt.json` returns nothing outside
      `original_claim`.
- [ ] The evidence validator passes without the waiver for this path.

## Size and Dependencies

S. None.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
