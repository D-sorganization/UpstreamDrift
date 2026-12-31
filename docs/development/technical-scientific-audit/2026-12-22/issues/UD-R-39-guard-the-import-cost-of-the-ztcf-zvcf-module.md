# UD-R-39: Guard the Import Cost of the ZTCF/ZVCF Module

| Field                    | Value                                                                       |
| ------------------------ | --------------------------------------------------------------------------- |
| Audit ID                 | `UD-R-39`                                                                   |
| Severity                 | Low                                                                         |
| Category                 | validation-gap                                                              |
| Auditor Confidence       | Confirmed-Reproduced                                                        |
| Independent Verification | Not independently re-verified                                               |
| Domain                   | [UD-R](../domains/UD-R.md) — Findings Still Open From the 2026-10-16 Review |
| Suggested Issue Template | Bug                                                                         |
| Suggested Labels         | `bug`, `needs-triage`                                                       |
| Size                     | S                                                                           |
| Suggested Assignee       | Low-level agent                                                             |
| Wave                     | 3                                                                           |
| Depends On               | None                                                                        |
| Related                  | None                                                                        |
| Shares Files With        | None                                                                        |
| Owner Decision Needed    | No                                                                          |
| Prior Coverage           | F-UD-021 (Medium) — **fixed**, without a regression test                    |
| Baseline Commit          | `06eb3654b6e3`                                                              |

## Locations

- `src/shared/python/simulation_backends/wrench_extractor.py` (lines 18-19)

## Problem

Importing `ztcf_acceleration` used to load 1,720 modules, because the package imported `bunkershot3d` at module level. The
import is now under `TYPE_CHECKING` or inside functions. Nothing prevents it from being moved back.

## Evidence

`wrench_extractor.py:18-19`:

```python
if TYPE_CHECKING:
    from bunkershot3d.postproc.wrench_trace import WrenchTrace
```

`../evidence/UD-R/f021_modules.py.txt` now counts 315 newly loaded modules, none of them `bunkershot3d`. No test under `tests/` checks this.

## Why It Is Wrong

The fix depends on where three import statements stand. An automatic import sorter or a small refactor can undo it, and
every existing test would still pass.

## Impact

Slower start of command-line tools, and an unwanted dependency of the shared dynamics code on one product package.

## Fix Specification

Add the test below. Do not add a time limit; it would be unreliable on shared runners.

## Tests to Add

`tests/unit/simulation_backends/test_import_footprint.py::test_ztcf_import_does_not_load_bunkershot3d`: in a subprocess run
`import sys; import src.shared.python.simulation_backends.ztcf_zvcf` and print the loaded top-level names. Assert that
`bunkershot3d`, `matplotlib` and `PyQt6` are absent.

## Acceptance Criteria

- [ ] The test passes now.
- [ ] It fails when the import at `wrench_extractor.py:19` is moved out of the `TYPE_CHECKING` block.

## Size and Dependencies

S. Independent.

## Reproduction Scripts

- [`f021_modules.py.txt`](../evidence/UD-R/f021_modules.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
