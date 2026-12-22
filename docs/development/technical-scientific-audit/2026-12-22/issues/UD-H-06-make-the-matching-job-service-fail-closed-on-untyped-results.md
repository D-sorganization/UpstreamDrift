# UD-H-06: Make the Matching Job Service Fail Closed on Untyped Results and Unlisted Exceptions

| Field                    | Value                                                                                                 |
| ------------------------ | ----------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-H-06`                                                                                             |
| Severity                 | Medium                                                                                                |
| Category                 | validation-gap                                                                                        |
| Auditor Confidence       | Confirmed-Reproduced                                                                                  |
| Independent Verification | Not independently re-verified                                                                         |
| Domain                   | [UD-H](../domains/UD-H.md) — Motion Matching Pipeline, Club-Only Matching, Loaders and Matching Tools |
| Suggested Issue Template | Bug                                                                                                   |
| Suggested Labels         | `bug`, `needs-triage`                                                                                 |
| Size                     | S                                                                                                     |
| Suggested Assignee       | Low-level agent                                                                                       |
| Wave                     | 2                                                                                                     |
| Depends On               | None                                                                                                  |
| Related                  | None                                                                                                  |
| Shares Files With        | None                                                                                                  |
| Owner Decision Needed    | No                                                                                                    |
| Prior Coverage           | none                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                        |

## Locations

- `src/shared/python/motion_matching/jobs/contracts.py` (lines 219)
- `src/shared/python/motion_matching/jobs/service.py` (lines 190-207, 234-245, 254-261, 285, 51-59)

## Problem

Three gaps in the service that decides whether a matching run is "accepted":

1. If the work callable returns anything other than a `MatchingWorkOutcome` (including `None`), the job
   is recorded as `SUCCEEDED` / `ACCEPTED`. The check that accepted work may not bypass qualification
   blockers only runs for explicit outcomes, so the default path bypasses it.
2. Only seven exception types are handled. An `IndexError`, `ZeroDivisionError`, `AssertionError`,
   `AttributeError` or `ImportError` from the work propagates out of the service after the manifest has
   been written as `RUNNING`; nothing rewrites it, and no diagnostics file is produced.
3. `MatchingJobSpec.budget_wall_s` is validated (`contracts.py:234`) but never read by `service.py`.

## Evidence

`service.py:195-199`:

```python
        explicit = isinstance(outcome, MatchingWorkOutcome)
        return JobResult(
            run_id=spec.run_id,
            status=JobStatus.SUCCEEDED,
            acceptance=outcome.acceptance if explicit else AcceptanceState.ACCEPTED,
```

`service.py:254-261`:

```python
                if (
                    isinstance(outcome, MatchingWorkOutcome)
                    and outcome.acceptance == AcceptanceState.ACCEPTED
                    and spec.blockers
                ):
                    raise ValueError(
                        "Accepted work cannot bypass job qualification blockers"
```

Reproduction (`../evidence/UD-H/t08_jobs.py.txt`; a spec with `blockers=("unqualified_plant", "no_reference_data")`, work
callables `lambda progress, cancel: None` and one that raises `IndexError`):

```
(1) returns None  -> status: succeeded | acceptance: accepted | blockers: ('unqualified_plant', 'no_reference_data')
    manifest on disk: {'status': 'succeeded', 'acceptance': 'accepted', 'blockers': ['unqualified_plant', 'no_reference_data']}
    advertise_as_accepted(): no error -> advertised as accepted
(2) join() raised IndexError - list index out of range
    manifest on disk: {'status': 'running', 'acceptance': 'partial'} | diagnostics.json exists: False
```

## Why It Is Wrong

The module's own contract is that acceptance must be earned (`jobs/checkpoint.py` refuses `ACCEPTED`
checkpoints; `MatchingJobService.advertise_as_accepted`, `service.py:384`, exists to stop unqualified promotion). A default of
`ACCEPTED` for an untyped return is the opposite. A manifest left at `RUNNING` after the process has
moved on is indistinguishable from a live job for `jobs/recovery.py`.

## Impact

Current production callers (`src/shared/python/workspace/necromatcher_video_jobs.py`,
`necromatcher_impact_jobs.py`) return `MatchingWorkOutcome`, so (1) is latent today; any new work
function that forgets the wrapper is promoted to accepted with its blockers attached. (2) is live: an
array-shape bug in any stage leaves a stale `RUNNING` run on disk. (3) means the advertised 30 s budget
does not bound anything.

## Fix Specification

1. `_completed_result`: when `outcome` is not a `MatchingWorkOutcome`, raise
   `TypeError("matching work must return MatchingWorkOutcome")` inside the `try` so it is recorded as a
   failed job; remove the `AcceptanceState.ACCEPTED` default entirely.
2. Replace `except _JOB_WORK_ERRORS` by `except Exception` (with `# noqa: BLE001 - job boundary: every work failure must be recorded` as
   CLAUDE.md requires) and keep `classify_fault` for the fault kind; let `KeyboardInterrupt`/`SystemExit` pass.
3. Wrap the body in `try/finally` so that if `result` was never assigned the manifest is rewritten as
   `FAILED` / `REJECTED` with `fault:unknown` before the exception leaves.
4. Enforce `budget_wall_s`: measure `time.monotonic()` around `work`; if exceeded, add blocker
   `budget_exceeded:<seconds>` and cap acceptance at `PARTIAL`. Do not kill the thread.
5. Update `tests/unit/motion_matching/jobs/` accordingly; do not weaken the existing blocker test.

## Tests to Add

`tests/unit/motion_matching/jobs/test_service_fail_closed.py`:

- `test_untyped_return_is_failed_not_accepted` — work returns `None`; result status `FAILED`, acceptance `REJECTED`, manifest on disk the same.
- `test_index_error_is_recorded` — work raises `IndexError`; `join()` returns a `FAILED` result, manifest not `RUNNING`, diagnostics file exists.
- `test_budget_overrun_caps_acceptance` — work sleeps past a 0.05 s budget and returns `ACCEPTED`-eligible outcome without blockers; acceptance is `PARTIAL` and the blocker is present.

## Acceptance Criteria

- [ ] `../evidence/UD-H/t08_jobs.py.txt` case 1 prints `failed | rejected`; case 2 leaves no `running` manifest.
- [ ] `AcceptanceState.ACCEPTED` appears in `service.py` only in comparisons, never as a default.
- [ ] `budget_wall_s` is read in `service.py`.

## Size and Dependencies

S–M. Independent.

## Reproduction Scripts

- [`t08_jobs.py.txt`](../evidence/UD-H/t08_jobs.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
