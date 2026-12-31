# UD-O-22: Reconcile the Control-Loop-Tuning Wall-Time Figure With Its Committed Receipt

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-22`                                                                                    |
| Severity                 | Low                                                                                          |
| Category                 | docs-vs-code                                                                                 |
| Auditor Confidence       | Confirmed-By-Reading                                                                         |
| Independent Verification | Not independently re-verified                                                                |
| Domain                   | [UD-O](../domains/UD-O.md) — Robotics, Control, Learning, Neural Motion and Research Modules |
| Suggested Issue Template | Bug                                                                                          |
| Suggested Labels         | `bug`, `needs-triage`                                                                        |
| Size                     | S                                                                                            |
| Suggested Assignee       | Low-level agent                                                                              |
| Wave                     | 3                                                                                            |
| Depends On               | None                                                                                         |
| Related                  | None                                                                                         |
| Shares Files With        | None                                                                                         |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | none                                                                                         |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Locations

- `docs/development/feedback_controls/F04_NATIVE_COUPLING_TURNOVER.md`
- `manuals/upstreamdrift/chapters/21-control-loop-tuning.qmd` (lines 80)

## Problem

The chapter and the turnover note state a tuner wall/CPU time of 5.96/5.89 s. The only committed F04 receipt
records 6.81/6.69 s. Every other number in the chapter matches that receipt, so the timing is the one value
not traceable to committed evidence.

## Evidence

Chapter line 80: "Its roughly 5.96 s wall-clock measurement includes trial preflight, …".
Turnover line 39: "Total tuner wall/CPU time was 5.96/5.89 s".
Receipt lines 50-51: `"total_cpu_s": 6.6875,` / `"total_wall_s": 6.806780899991281,`.
`grep -rl "5.96" docs/development/feedback_controls/*.json` → no file.

## Why It Is Wrong

The design-manual governance requires quoted values to come from the bound receipt. The value probably comes
from an earlier run whose receipt was overwritten.

## Impact

Small; it weakens the otherwise exact chapter-to-receipt traceability.

## Fix Specification

1. Edit the QMD source (`manuals/upstreamdrift/chapters/21-control-loop-tuning.qmd`, never the generated
   artifacts) to quote the receipt: "roughly 6.8 s wall-clock (6.7 s CPU)", or drop the figure and reference
   the receipt field `timing.total_wall_s`.
2. Make the same edit in `F04_NATIVE_COUPLING_TURNOVER.md`.
3. Run `python3 -m scripts.check_design_manual_governance` and regenerate through the pinned toolchain.
4. Do not edit the receipt to match the prose.

## Tests to Add

Extend the existing chapter/receipt consistency test for chapter 21 (search `tests/` for
`F04_NATIVE_COUPLING_RECEIPT`) with `test_chapter_timing_matches_receipt`: parse the seconds figure from the
QMD and assert `abs(value − receipt["…"]["total_wall_s"]) < 0.05`.

## Acceptance Criteria

- [ ] `grep -n "5.96" manuals/upstreamdrift/chapters/21-control-loop-tuning.qmd` returns nothing.

## Size and Dependencies

S. Independent.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
