# UD-H-17: Honour `require_hipcal_document` When No Hip-Calibration Path Is Given

| Field                    | Value                                                                                                 |
| ------------------------ | ----------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-H-17`                                                                                             |
| Severity                 | Low                                                                                                   |
| Category                 | validation-gap                                                                                        |
| Auditor Confidence       | Confirmed-By-Reading                                                                                  |
| Independent Verification | Not independently re-verified                                                                         |
| Domain                   | [UD-H](../domains/UD-H.md) — Motion Matching Pipeline, Club-Only Matching, Loaders and Matching Tools |
| Suggested Issue Template | Bug                                                                                                   |
| Suggested Labels         | `bug`, `needs-triage`                                                                                 |
| Size                     | S                                                                                                     |
| Suggested Assignee       | Low-level agent                                                                                       |
| Wave                     | 3                                                                                                     |
| Depends On               | None                                                                                                  |
| Related                  | None                                                                                                  |
| Shares Files With        | `UD-G-03`, `UD-H-14`                                                                                  |
| Owner Decision Needed    | No                                                                                                    |
| Prior Coverage           | none                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                        |

## Locations

- `src/shared/python/motion_matching/pipeline/receipt.py` (lines 221)
- `src/shared/python/motion_matching/pipeline/receipt_provenance.py` (lines 217-219, 217-220)

## Problem

The provenance-chain validator checks the hip-calibration document only when a path is supplied **and**
the flag is set. `require_hipcal_document=True` with `hipcal_spec_path=None` passes silently. In
addition, a search of `src/` and `scripts/` finds no caller of `validate_receipt_provenance_chain` other
than its re-export in `pipeline/receipt_schema.py:49,108`, so the chain check is exercised only by tests.

## Evidence

`receipt_provenance.py:217-219`:

```python
    if inputs.hipcal_spec_path is not None and inputs.require_hipcal_document:
        if not inputs.hipcal_spec_path.is_file():
            raise ValueError(
```

## Why It Is Wrong

"Required" must fail when the required thing is absent, including when its location was never given.

## Impact

A receipt can be validated as having a complete provenance chain without the hip-calibration document
it declares as required. Low because the validator is not yet on a production path.

## Fix Specification

1. Split the condition: `if inputs.require_hipcal_document: if inputs.hipcal_spec_path is None: raise ValueError("hipcal specification is required but no path was supplied")`, then the existing file check.
2. Call `validate_receipt_provenance_chain` from the validation branch of `write_receipt`
   (`pipeline/receipt.py:221`, `if inputs.validate:`) so that written receipts are checked; if that
   fails for committed receipts, report the failures instead of relaxing the validator.

## Tests to Add

`tests/unit/motion_matching/pipeline/test_receipt_provenance.py::test_required_hipcal_without_path_raises`.

## Acceptance Criteria

- [ ] The new test passes; `validate_receipt_provenance_chain` has at least one non-test caller.

## Size and Dependencies

S. Independent.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
