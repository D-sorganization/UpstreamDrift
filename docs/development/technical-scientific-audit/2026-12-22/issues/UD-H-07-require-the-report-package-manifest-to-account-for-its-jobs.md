# UD-H-07: Require the Report-Package Manifest to Account for Its Jobs and Artifacts

| Field                    | Value                                                                                                 |
| ------------------------ | ----------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-H-07`                                                                                             |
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

- `src/tools/swing_report_package/gpu_multiplexer.py` (lines 159)
- `src/tools/swing_report_package/manifest_verify.py` (lines 112-127, 130-149, 132, 152-182, 174-181, 185-198)
- `src/tools/swing_report_package/regenerate_and_loadback.py` (lines 169-174)

## Problem

`verify_manifest` checks what a manifest lists but not that it lists anything. A release manifest with no
`jobs`, no `artifacts`, a job marked `done` whose output file does not exist, and `git.commit` set to an
arbitrary string verifies clean, and `regenerate` returns `OK` (exit code 0) for it. The resume key omits
the run identity, so two packages for different runs with the same tensor/settings/code hashes and the
same (possibly empty) artifact list share a key.

## Evidence

`manifest_verify.py:174-181`:

```python
    for job in manifest.get("jobs", ()):
        if job.get("status") not in _COMPLETE:
            add(
                "incomplete_job",
                ...
    _check_artifacts(manifest, root, add)
```

`manifest_verify.py:132`: `for i, art in enumerate(manifest.get("artifacts", ())):` — nothing links a
job's declared outputs to the artifact list. `_check_git` (`:112-127`) only requires the keys `commit`
and `dirty`.

Reproduction (`../evidence/UD-H/t11_manifest.py.txt`; a folder containing only `manifest.json` with valid hashes,
`kind: "release"`, `git: {"commit": "not-a-commit", "dirty": false}`):

```
no jobs, no artifacts                         verify: OK exit 0 issues [] | regenerate(release): OK exit 0
keys 'jobs'/'artifacts' absent                verify: OK exit 0 issues [] | regenerate(release): OK exit 0
job 'done', output file absent and unhashed   verify: OK exit 0 issues [] | regenerate(release): OK exit 0
files in package folder: ['manifest.json']
```

## Why It Is Wrong

The docstrings promise that a finished package is reused "only when all five match" (`resume_key`) and
that verification returns "every issue found" (`verify_manifest`). An empty package trivially matches. Verification that passes on the
empty set is a gate that cannot fail for the most likely failure (a run that wrote its manifest and
nothing else).

## Impact

`swing_report_package` resume and release checks can report a package complete when it holds no report.
A consumer that trusts exit code 0 ships or skips regeneration of an empty package.

## Fix Specification

1. In `verify_manifest` add issues: `missing_field` when `jobs` or `artifacts` is absent or not a list;
   `empty_package` when `kind == "release"` and `artifacts` is empty.
2. For each job with a completed status, read its `outputs` list (the key the package writer already
   emits, `swing_report_package/gpu_multiplexer.py:159`) and add `job_output_unlisted` for any output
   path that is not in `artifacts`, and `job_without_outputs` when a `done` job lists none.
3. In `_check_git` require `commit` to match `^[0-9a-f]{40}$`; add `bad_commit` otherwise.
4. Extend `resume_key` with the `run` content ids (`sorted(manifest["run"].items())`) and bump the
   manifest schema version if the tuple length is persisted anywhere (search for `resume_key(` callers).
5. Keep `_COMPLETE` unchanged; do not treat `skipped` as complete.

## Tests to Add

`tests/unit/tools/swing_report_package/test_manifest_verify.py`:

- `test_empty_release_package_is_rejected`, `test_missing_jobs_key_is_rejected`,
  `test_done_job_with_unlisted_output_is_rejected`, `test_non_sha_commit_is_rejected`,
  `test_resume_key_differs_between_runs` — each builds the minimal manifest of `../evidence/UD-H/t11_manifest.py.txt` and
  asserts the named issue code / inequality.

## Acceptance Criteria

- [ ] All three `../evidence/UD-H/t11_manifest.py.txt` cases print a failing verification and a non-zero `regenerate` exit code.
- [ ] `resume_key` changes when any `run.*` hash changes.

## Size and Dependencies

S–M. Independent.

## Reproduction Scripts

- [`t11_manifest.py.txt`](../evidence/UD-H/t11_manifest.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
