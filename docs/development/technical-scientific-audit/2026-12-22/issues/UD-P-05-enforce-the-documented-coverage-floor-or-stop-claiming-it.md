# UD-P-05: Enforce the Documented Coverage Floor or Stop Claiming It

| Field                    | Value                                                                                       |
| ------------------------ | ------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-P-05`                                                                                   |
| Severity                 | Medium                                                                                      |
| Category                 | docs-vs-code                                                                                |
| Auditor Confidence       | Confirmed-By-Reading                                                                        |
| Independent Verification | Not independently re-verified                                                               |
| Domain                   | [UD-P](../domains/UD-P.md) — Backend API, Security, Deployment, CI and Test-Suite Integrity |
| Suggested Issue Template | Bug                                                                                         |
| Suggested Labels         | `bug`, `needs-triage`                                                                       |
| Size                     | S                                                                                           |
| Suggested Assignee       | Low-level agent                                                                             |
| Wave                     | 2                                                                                           |
| Depends On               | `UD-P-04`                                                                                   |
| Related                  | None                                                                                        |
| Shares Files With        | `UD-D-09`, `UD-F-13`, `UD-G-12`, `UD-P-03`, `UD-P-04`, `UD-R-10`, `UD-R-11`, `UD-R-19`      |
| Owner Decision Needed    | No                                                                                          |
| Prior Coverage           | None found for the floor itself (F-UD-010 concerns other ratchets).                         |
| Baseline Commit          | `06eb3654b6e3`                                                                              |

## Locations

- `.github/workflows/ci-standard.yml` (lines 2504, 2655-2665, 2666-2668, 2783-2790)
- `.github/workflows/heavy-tests-opt-in.yml` (lines 748-749)
- `AGENTS.md`
- `CLAUDE.md` (lines 131)
- `SPEC.md` (lines 2451, 2490)
- `pyproject.toml` (lines 872-875)
- `scripts/config/mypy_exclusion_budget.json`

## Problem

`pyproject.toml` sets `fail_under = 75`, and `SPEC.md`/`CLAUDE.md` present it as an enforced CI requirement. In
`ci-standard.yml` every branch of the `tests` job that reaches the core pytest invocation first sets
`coverage_args=(--no-cov)`. The only path that keeps `--cov=src` is a manual `workflow_dispatch` on a non-default
branch (empty `diff_base`). The heavy workflow passes `--cov-fail-under=0` / `coverage json --fail-under=0`.

## Evidence

`.github/workflows/ci-standard.yml:2655-2665` (the branch taken whenever a `src/**/*.py` or manifest file changed):

```bash
              echo "Source/dependency targets changed; running scoped dependency-light unit targets for this PR."
              ...
              coverage_args=(--no-cov)
              coverage_report_args=()
```

The default-branch branch does the same at line 2557; the tests-only branch uses `coverage_mode=(--no-cov)` (line 2671) and exits. The workflow is candid at run time — it prints "PR-scoped dependency-light lane is running without
coverage to avoid self-hosted runner OOM" and "coverage: not measured" (`ci-standard.yml:2783-2790`) — so the defect is
in the documents and the policy record that say the floor is enforced there.

`scripts/config/mypy_exclusion_budget.json`, key `combined_report_aggregate` (verbatim excerpt):

```json
 "pyproject_floor": 75,
 "enforced": false,
 "enforced_where": "ci-standard.yml 'Run Core Test Suite' (--cov=src with --cov-config=pyproject.toml)",
 "reason": "... measured 41.6% (49909/120030 gated statements) on run 50777975578 at 9899c5091 ..."
```

`.github/workflows/heavy-tests-opt-in.yml:748-749` (comment): "`coverage json` honours [tool.coverage.report]
fail_under, so on the union it exited 2 with "Coverage failure: total of 22.0 is less than fail-under=75.0"".

`SPEC.md:2451`: `| Overall | 75% | CI baseline | pyproject.toml and ci-standard.yml |`; `SPEC.md:2490`: "the current
global coverage floor is 75%".

Refutation attempts: I traced each branch of the step (`pull_request` — unreachable because the job requires tier
`full`; `merge_group`; default-branch; `push` with `before`; fallthrough). The fallthrough "targeted coverage lane"
(`ci-standard.yml:2666-2668`) is unreachable: when `changed_tests` is empty, `changed_core_targets` equals
`changed_coverage_targets`, which the preceding `elif` already handled.

## Why It Is Wrong

The policy record names `ci-standard.yml` as the place the floor is enforced, and `ci-standard.yml` disables coverage
on every path. The only recorded measurements (22.0 % and 41.6 % on a four-root union) are far below 75 %. Stating a
floor that no lane evaluates misleads reviewers about how much of the physics and API code is exercised.

## Impact

Coverage can fall without any signal. Per-package floors in `coverage_gates` (for example 7.1 % for `src/engines/`,
22.4 % for `engine_core`) are the only enforced numbers, and only on the weekly/manual heavy workflow.

## Fix Specification

1. Pick one of two honest states and implement it fully:
   - **Enforce:** add a blocking coverage job on `merge_group` that runs the marker-selected suite with
     `--cov=src --cov-config=pyproject.toml`, and set `fail_under` to the value actually measured on `main` rounded
     down (record the measurement and run ID in the PR). Raise it by ratchet only.
   - **Do not enforce:** remove the "Overall 75 %" row from `SPEC.md:2451`, reword `SPEC.md:2490` and `CLAUDE.md:131`,
     and change `enforced_where` in `mypy_exclusion_budget.json` to `"nowhere"`.
2. Delete the unreachable branch at `ci-standard.yml:2666-2668` and the dead `pull_request` handling in the `tests`
   job, or make the job run on PRs.
3. Do **not** lower `fail_under` silently and do not add `--cov-fail-under=0` to a lane that is described as a gate.
   A change of the number needs the `Tolerance-Change-Evidence` trailer required by `AGENTS.md`.

## Tests to Add

- `tests/unit/ci/test_coverage_floor_truth.py`: assert that if `SPEC.md` contains a global coverage floor, some job
  in `ci-standard.yml` that feeds `quality-gate` runs pytest with `--cov` and without `--cov-fail-under=0`, and that
  `combined_report_aggregate.enforced` matches.

## Acceptance Criteria

- [ ] `SPEC.md`, `CLAUDE.md`, `pyproject.toml` and the policy JSON state the same floor and the same enforcement place.
- [ ] If enforced: a merge-queue run fails when total coverage drops below the floor (demonstrated once on a branch).

## Size and Dependencies

S for the documentation route, M for enforcement. Depends on UD-P-04 item 1 for a meaningful denominator.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
