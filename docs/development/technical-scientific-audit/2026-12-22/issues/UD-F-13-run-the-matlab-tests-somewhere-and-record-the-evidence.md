# UD-F-13: Run the MATLAB Tests Somewhere and Record the Evidence

| Field                    | Value                                                                                                        |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Audit ID                 | `UD-F-13`                                                                                                    |
| Severity                 | Medium                                                                                                       |
| Category                 | validation-gap                                                                                               |
| Auditor Confidence       | Confirmed-By-Reading                                                                                         |
| Independent Verification | Not independently re-verified                                                                                |
| Domain                   | [UD-F](../domains/UD-F.md) — Simscape Multibody Models and MATLAB Analysis Code                              |
| Suggested Issue Template | Bug                                                                                                          |
| Suggested Labels         | `bug`, `needs-triage`                                                                                        |
| Size                     | M                                                                                                            |
| Suggested Assignee       | Low-level agent                                                                                              |
| Wave                     | 2                                                                                                            |
| Depends On               | None                                                                                                         |
| Related                  | None                                                                                                         |
| Shares Files With        | `UD-D-09`, `UD-P-03`, `UD-P-04`, `UD-P-05`, `UD-R-19`                                                        |
| Owner Decision Needed    | No                                                                                                           |
| Prior Coverage           | none (related: F-UD-013 for the cross-engine gate; tour-matching R2025b evidence exists and is not disputed) |
| Baseline Commit          | `06eb3654b6e3`                                                                                               |

## Locations

- `.github/workflows/ci-standard.yml` (lines 746-753, 746-761)
- `.github/workflows/motion-matching-leaderboard.yml` (lines 26)
- `AGENTS.md`
- `docs/development/simscape_tour_matching/native_evidence/native_r2025b_suite.json`
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/tests/dataset_generator/test_granular_angular_impulse.m` (lines 14-15)

## Problem

The 3D tree has about 170 MATLAB files under test directories. No workflow starts MATLAB. The only
MATLAB-named CI step runs a Python static script. The standard workflow excludes
`3D_Golf_Model/matlab/**` from several checks and ignores the Python bridge tests.

Tracked R2025b evidence does exist, but only for the tour-matching path:
`docs/development/simscape_tour_matching/native_evidence/native_r2025b_suite.json` records 22 native tests
passing. I found no equivalent record for `tests/dataset_generator/`, for the 2D scripts, or for the Python
adapter's MATLAB branch. Three findings above (UD-F-03, -04, -09) concern code in those uncovered areas
whose own tests would fail on first execution.

## Evidence

`ci-standard.yml:746-753`: step "MATLAB Quality Check" runs
`PYTHONPATH=. python src/tools/matlab_utilities/scripts/matlab_quality_check.py`.

`motion-matching-leaderboard.yml:26` shows the MATLAB command only inside a comment/echo
(`matlab -batch "addpath(genpath('motion_matching')); run_leaderboard"`).

`grep -rn "matlab-actions\|runtests" .github/workflows/` → no executing step.

Example of a test that cannot pass:
`3D_Golf_Model/matlab/tests/dataset_generator/test_granular_angular_impulse.m:14-15` builds a `table` and
calls a function that rejects tables (UD-F-04).

## Why It Is Wrong

AGENTS.md makes R2025b the required validation release for Simscape. For the dataset generator, the 2D
pipeline and the adapter there is neither an executed check nor recorded evidence, so the requirement
cannot be shown to hold there. The tour-matching evidence shows the repository already has a workable
pattern; it has not been applied to the rest of the slice.

## Impact

MATLAB-side regressions and long-standing defects outside the tour-matching path are invisible.

## Fix Specification

1. Add a workflow `matlab-tests.yml` with `workflow_dispatch` and a path filter on
   `src/engines/Simscape_Multibody_Models/**/*.m`, targeted at a fleet runner that has R2025b, running
   `matlab -batch "results = runtests('<tests dir>','IncludeSubfolders',true); assertSuccess(results)"`
   and uploading the JUnit XML. Follow the repository's workflow rules (`merge_group` trigger only if it
   becomes a required check).
2. Until such a runner exists, extend the existing native-evidence pattern: for each uncovered test tree
   (`3D_Golf_Model/matlab/tests/dataset_generator`, the 2D scripts' closure checks from UD-F-01/02) commit
   a JSON in the same shape as `native_r2025b_suite.json` (`source_revision`, `matlab`, `names`, `passed`,
   `failed`, `incomplete`, `duration_s`). Add a Python test that fails when a `.m` file under a covered
   tree has changed since the recorded `source_revision`.
3. Add the Python-side checks listed in UD-F-01, -02, -03, -04, -08, -10 (they need no MATLAB) so the most
   consequential behaviours are gated on hosted runners.
4. Record in the deferred-validation catalogue that MATLAB execution is deferred, per the fleet rule
   "Work You Cannot Execute: Defer It, Never Fake It".

Do not mark MATLAB tests as passing based on the static quality script.

## Tests to Add

- The freshness test in step 2.

## Acceptance Criteria

- [ ] Every MATLAB test tree in the slice has a workflow run or an R2025b evidence file naming its source revision.
- [ ] CI fails when `.m` files change and no newer evidence exists.

## Size and Dependencies

M. Needs a runner with R2025b (owner input).

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
