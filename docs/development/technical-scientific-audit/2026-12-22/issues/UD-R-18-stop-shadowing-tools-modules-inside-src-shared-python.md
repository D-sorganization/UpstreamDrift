# UD-R-18: Stop Shadowing Tools Modules Inside `src/shared/python`

| Field                    | Value                                                                               |
| ------------------------ | ----------------------------------------------------------------------------------- |
| Audit ID                 | `UD-R-18`                                                                           |
| Severity                 | Medium                                                                              |
| Category                 | architecture                                                                        |
| Auditor Confidence       | Confirmed-Reproduced                                                                |
| Independent Verification | Not independently re-verified                                                       |
| Domain                   | [UD-R](../domains/UD-R.md) — Findings Still Open From the 2026-10-16 Review         |
| Suggested Issue Template | Bug                                                                                 |
| Suggested Labels         | `bug`, `needs-triage`                                                               |
| Size                     | L                                                                                   |
| Suggested Assignee       | Senior agent or interactive session                                                 |
| Wave                     | 2                                                                                   |
| Depends On               | None                                                                                |
| Related                  | None                                                                                |
| Shares Files With        | None                                                                                |
| Owner Decision Needed    | No                                                                                  |
| Prior Coverage           | F-UD-022 (Medium) — **still present** (631 → 592 shared paths; 271 → 263 divergent) |
| Baseline Commit          | `06eb3654b6e3`                                                                      |

## Locations

- `CLAUDE.md`
- `tests/unit/repo_hygiene/tools_child_copy_missing_counterparts.txt`

## Problem

`CLAUDE.md` names Tools as the single source of truth for the shared utilities and forbids editing or
shadowing them here. 592 files exist at the same relative path in both repositories; 329 are byte-identical
and 263 differ (about 138k lines in total). The allow-list of files without counterparts has 133 entries
while its header says 142.

## Evidence

Counted with a path walk of both trees and `filecmp`: shared paths 592, identical 329, different 263.
A fix to a file that exists in both trees must be made twice, or arrive by a pin bump.

## Why It Is Wrong

Two copies of one module that differ is the duplicate-implementation hazard; which one runs depends on import
order and on the seam redirect table (`src/shared/python/_seam_redirect.py`).

## Impact

Fixes land in one copy only; behaviour differs between the desktop app (child copy) and anything importing
the Tools wheel.

## Fix Specification

This is the open fleet migration (#9406 is cited in `CLAUDE.md` for the first retired copies). Concretely:

1. Regenerate the comparison against the **pinned** tree (`vendor/ud-tools`): list identical and divergent
   files per top-level package.
2. For every package whose files are all identical, delete the UpstreamDrift copies and add the package root
   to the seam redirect table so imports resolve to the pinned tree (pattern already used for `logging_pkg`
   and `safe_eval`). One package per PR.
3. For divergent files, produce a per-file diff report and open one Tools issue per package to upstream the
   UpstreamDrift-side changes; do not delete until merged and pinned.
4. Fix the header count in `tools_child_copy_missing_counterparts.txt` (133).

## Tests to Add

Extend `tests/unit/repo_hygiene/test_no_shadow_of_tools_shared.py` with a shrink-only count of shadowed
paths (baseline 592, may only decrease).

## Acceptance Criteria

- [ ] Shadowed-path count is recorded and can only decrease.
- [ ] Each removed package still imports through the seam (existing hygiene tests pass).

## Size and Dependencies

L (many PRs, one package each). Needs the Tools submodule initialised.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
