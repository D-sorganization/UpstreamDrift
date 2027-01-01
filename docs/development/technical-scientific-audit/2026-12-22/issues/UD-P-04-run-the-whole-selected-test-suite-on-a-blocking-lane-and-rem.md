# UD-P-04: Run the Whole Selected Test Suite on a Blocking Lane and Remove the No-Op Dry-Run

| Field                    | Value                                                                                           |
| ------------------------ | ----------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-P-04`                                                                                       |
| Severity                 | High                                                                                            |
| Category                 | validation-gap                                                                                  |
| Auditor Confidence       | Confirmed-By-Reading                                                                            |
| Independent Verification | Confirmed by independent verifier                                                               |
| Domain                   | [UD-P](../domains/UD-P.md) — Backend API, Security, Deployment, CI and Test-Suite Integrity     |
| Suggested Issue Template | Bug                                                                                             |
| Suggested Labels         | `bug`, `needs-triage`                                                                           |
| Size                     | L                                                                                               |
| Suggested Assignee       | Senior agent or interactive session                                                             |
| Wave                     | 1                                                                                               |
| Depends On               | None                                                                                            |
| Related                  | `UD-P-05`                                                                                       |
| Shares Files With        | `UD-D-09`, `UD-F-13`, `UD-P-03`, `UD-P-05`, `UD-R-19`                                           |
| Owner Decision Needed    | No                                                                                              |
| Prior Coverage           | F-UD-006 (partially fixed), F-UD-035 (open). This finding records what remains and three points |
| Baseline Commit          | `06eb3654b6e3`                                                                                  |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Traced from the workflows. **Pull request:** `tests` is skipped; the unit gate runs modules selected from the diff, or everything if selection falls back. **Merge queue:** the unit gate runs its full marker expression, and `tests` runs three directories if source changed, or only the changed test files if just tests changed, plus two small extra steps. If both changed, edited tests outside those directories are not run by that job. The baseline lists 18,532 unmarked tests; about 16,400, in 1,286 files, lie outside every blocking lane's directories. The weekly dry run installs nothing, and the same command in a clean environment printed `No module named pytest` and exited 0. Context: the unit gate still covers about 4,000 files and can fail, the backlog is recorded openly, and a nightly non-blocking lane runs `tests/api`.

## Locations

- `.github/workflows/ci-standard.yml` (lines 1460, 1466-1483, 1779-1787, 2287, 2511, 2548-2558, 2648)
- `.github/workflows/heavy-tests-opt-in.yml` (lines 814-827)
- `requirements-dev.lock`
- `scripts/ci/classify_event_tier.py` (lines 33)
- `scripts/config/suite_marker_baseline.json`
- `scripts/config/unit_gate_quarantine.json`
- `scripts/config/unit_gate_shard_balance.json`
- `tests/conftest.py` (lines 1368-1394)
- `tests/helpers/suite_marker_reach.py` (lines 128-133, 96-98)
- `tests/unit/ai/gui/test_assistant_submodules.py`
- `tests/unit/ci/test_suite_marker_ratchet.py`
- `tests/unit/sidekick/test_agent_panel_wiring.py`
- `tests/unit/test_contracts_module.py`
- `tests/unit/test_safe_eval.py`
- `tests/unit/tools/starting_pose_matcher/test_body_style_switch.py`

## Problem

1. The job named `tests` runs only when the event tier is `full`. `pull_request` and `push` are `fast`, so the job is
   skipped on every PR and on every push to `main`; it runs on `merge_group`, `schedule` and `workflow_dispatch`.
   This tiering is documented (`docs/operations/ci-standard-tiers.md:14-21` calls the job "the integration matrix");
   items 2-5 are what the documentation does not say.
2. When it runs, its core lane is diff-scoped: if any `src/**/*.py` or dependency manifest changed it runs
   `tests/unit/shared_python`, `tests/unit/sidekick`, `tests/unit/robotics` and one script test; if only test files
   changed it runs those files; otherwise it runs nothing. The weekly default-branch run, which the workflow calls
   "the full core lane, unscoped", runs the same three directories and one file. The step summary written on the
   "not executed" path says "The full lane always runs on pushes to the default branch", which contradicts item 1.
3. The unit gate selects `-m "unit and not …"`. Directory auto-marking applies only to tests that are _not_ in
   `scripts/config/suite_marker_baseline.json` (seven small "verified" directories excepted,
   `tests/helpers/suite_marker_reach.py:17-25`); that file still lists 18,532 unmarked node IDs (13,769 under
   `tests/unit`, including 444 under `tests/unit/core` and 434 under `tests/unit/dbc`, two of the three directories
   `AGENTS.md` names as the minimum pre-push `-m unit` scope).
4. On pull requests the unit gate is further narrowed to modules selected from the diff.
5. The weekly job meant to measure the excluded set has `continue-on-error: true`, runs `pytest … || true`, and has no
   dependency-install step at all.

## Evidence

`scripts/ci/classify_event_tier.py:33`: `FAST_TIER_EVENTS = frozenset({"pull_request", "push"})`.

`.github/workflows/ci-standard.yml:2287`:

```yaml
if: needs.changed-paths.outputs.code == 'true' && needs.changed-paths.outputs.tier == 'full'
```

`.github/workflows/ci-standard.yml:2548-2558`:

```bash
            echo "::notice::Default branch run - running the full core lane, unscoped (#8771)."
            diff_base=""
            dependency_light_targets=(
              tests/unit/shared_python
              tests/unit/sidekick
              tests/unit/robotics
              tests/unit/scripts/test_check_mypy_exclusion_budget.py
            )
            coverage_args=(--no-cov)
```

`tests/helpers/suite_marker_reach.py:128-133`:

```python
        if (
            not inc_baseline
            and not is_verified_auto_mark_directory(nodeid)
            and normalize_nodeid(nodeid) in baseline
        ):
            continue
```

`.github/workflows/heavy-tests-opt-in.yml:814-827` (the job's steps are checkout, setup-python, then):

```yaml
    continue-on-error: true
    ...
          set +e
          python -m pytest tests/unit -m unit --continue-on-collection-errors || true
```

Executed counts (inline Python over committed JSON, output verbatim):

```text
unmarked_nodeids 18532
13769 tests/unit   843 tests/shared   626 tests/engines   541 tests/launchers   271 tests/api   248 tests/integration
test files under tests/: 6353 | with >=1 test in the measured unit-gate JUnit: 3979 (62.6%) | gate files outside tests/: 8
  not in gate:  222/ 419  tests/unit/engines
  not in gate:  159/ 165  tests/integration
  not in gate:  142/ 593  tests/unit/motion_matching
  not in gate:   43/ 159  tests/unit/api
  [tests/api] not in gate 19/46
```

The second block compares the file list on disk with `scripts/config/unit_gate_shard_balance.json`, which the
repository describes as the per-file JUnit timing of the unit gate on a merge-queue run at commit `288dfdd6`; files
added after that commit are counted as "not in gate", so the 37 % figure is an upper estimate for HEAD.
`scripts/config/unit_gate_quarantine.json` additionally skips 31 node IDs in the gate, five of them
`tests/unit/test_safe_eval.py` security tests (F-UD-035).

Refutation attempts: I looked for another blocking lane that runs the excluded directories. `always-on-unit-lane`
runs five explicit paths (`ci-standard.yml:1779-1787`); `shared-tools-consumer-contracts` runs `tests/shared_contracts`
and two drift suites; `heavy-tests-opt-in.yml` is weekly/manual and not part of `quality-gate`. I did not run a
collection (`pytest --collect-only` over ~64k test functions was out of budget), so exact selected/deselected node
counts at HEAD are not measured.

## Why It Is Wrong

A required check communicates "the suite passed". Here the name `tests` on a merge means three directories ran, and
for roughly a third of the test files no blocking lane executes them at all. The instrument meant to shrink that gap
cannot report a failure and cannot even start pytest in a clean runner. The repository's own instructions list
"pytest with `-n auto`, 60s timeout, and the coverage threshold" among the gates that "All Must Pass"
(`CLAUDE.md:131`).

## Impact

Regressions in `tests/integration`, `tests/unit/engines`, `tests/unit/motion_matching`, `tests/api` and the other
directories above are caught only if the PR happens to touch the test file, so physics and API behaviour covered only
by those tests can drift on `main` undetected. Readers of a green `quality-gate` over-trust it.

## Fix Specification

1. Replace the hard-coded `dependency_light_targets` arrays (three occurrences: `ci-standard.yml:2511`, `2551`,
   `2658`) with one definition near the top of the step, and make the `merge_group` branch run the same marker
   expression the unit gate uses over the default `testpaths`, sharded like `unit-test-gate`, **or** delete the `tests`
   job's core lane and rename the job to what it does. Do not keep a job named `tests` that runs three directories.
2. Correct the summary string at `ci-standard.yml:2648` to state when the lane runs.
3. Burn down `suite_marker_baseline.json` by directory: for each `tests/unit/<pkg>` directory, run it locally with
   `UD_AUTO_MARK_BY_DIRECTORY=1 UD_AUTO_MARK_INCLUDE_BASELINE=1`, fix or individually quarantine (with an issue
   number) what fails, add the directory to `VERIFIED_UNIT_DIRECTORY_PREFIXES`, and delete its node IDs from the
   baseline in the same PR. Start with `tests/unit/api`, `tests/unit/core`, `tests/unit/dbc`.
4. Make `suite-marker-auto-mark-dry-run` real: add the same install steps as `unit-test-gate` (fetch pinned Tools,
   `requirements-dev.lock`, editable install), remove `|| true`, keep `continue-on-error: true` only until item 3 is
   complete, and upload the JUnit XML plus a pass/fail count to the step summary.
5. Remove the five `test_safe_eval.py` entries from `unit_gate_quarantine.json` by fixing the tests or the code; they
   guard an evaluator that receives user text.
6. Do **not** add node IDs to either baseline, do not widen marker exclusions, and do not mark tests `slow` to move
   them out of the gate.

## Tests to Add

- `tests/unit/ci/test_tests_job_scope.py`: parse `ci-standard.yml` and assert (a) the `tests` job's targets are not a
  hard-coded subset of `tests/unit`, (b) the summary text and the job's `if:` agree about push events.
- `tests/unit/ci/test_auto_mark_dry_run_is_real.py`: assert the dry-run job installs dependencies and does not contain
  `|| true`.
- Extend the existing baseline ratchet test to fail when `VERIFIED_UNIT_DIRECTORY_PREFIXES` contains a directory that
  still has entries in the baseline.

## Acceptance Criteria

- [ ] A merge-queue run executes every test selected by the documented marker expression, and the step summary
      prints selected/total node counts.
- [ ] `suite_marker_baseline.json` shrinks monotonically; `tests/unit/api` has zero entries.
- [ ] The dry-run job fails when pytest cannot be imported.
- [ ] No `test_safe_eval.py` node ID remains quarantined.

## Size and Dependencies

L (item 3 is a multi-PR burn-down; items 1, 2, 4 are S each and can land first). Related: UD-P-05.

## Merged Report UD-R-03: Put the 18,532 Baseline-Unmarked Tests Into a Lane That Can Fail

A second auditor reported the same defect from a different angle. Fix both together; where the two
specifications differ, the one above governs unless a verification note says otherwise.

### Problem (UD-R-03)

The always-on unit gate selects `-m "unit and ..."`. Since the review, new tests under `tests/unit` are
auto-marked by directory, so _new_ unmarked tests can no longer go dark. The 18,532 test IDs that were already
unmarked are explicitly excluded from auto-marking, and the only job that includes them runs weekly with
`continue-on-error: true` and `|| true`. They still cannot fail a PR, a merge or a scheduled run.

### Evidence (UD-R-03)

`tests/helpers/suite_marker_reach.py:96-98`:

```
    When include_baseline is False (the default when UD_AUTO_MARK_INCLUDE_BASELINE
    is unset or UD_AUTO_MARK_BY_DIRECTORY="new"), items recorded in
    scripts/config/suite_marker_baseline.json are skipped. This ensures that
```

`.github/workflows/ci-standard.yml:1460` sets only `UD_AUTO_MARK_BY_DIRECTORY: "1"`.
`.github/workflows/heavy-tests-opt-in.yml:814-827`:

```yaml
    continue-on-error: true
    ...
        env:
          UD_AUTO_MARK_BY_DIRECTORY: "1"
          UD_AUTO_MARK_INCLUDE_BASELINE: "1"
        run: |
          set +e
          python -m pytest tests/unit -m unit --continue-on-collection-errors || true
```

Baseline size now: 18,532 (review: 19,495), a 4.9 % reduction in 66 days.

### Fix Specification (UD-R-03)

1. Make the weekly dry-run produce a machine-readable result: add `--junitxml=auto-mark-dry-run.xml` and upload
   it as an artifact (`heavy-tests-opt-in.yml`, job `suite-marker-auto-mark-dry-run`).
2. Add `scripts/ci/check_auto_mark_dry_run.py` that reads the JUnit file and a new committed file
   `scripts/config/auto_mark_dry_run_baseline.json` (`{"failed": N, "errors": M}`) and exits non-zero when
   either count is above the committed value. Run it as the last step of that job, and remove
   `continue-on-error: true` and `|| true` from the job. Seed the baseline from the first run; the values may
   only decrease (same shrink-only rule as `tests/unit/ci/test_suite_marker_ratchet.py`).
3. Migrate in directory batches of at most ~2,000 IDs per PR: delete a directory's IDs from
   `scripts/config/suite_marker_baseline.json`, run
   `UD_AUTO_MARK_BY_DIRECTORY=1 python3 -m pytest <dir> -m unit -n auto --timeout=60`, and for each failure
   either fix it or add it to `scripts/config/unit_gate_quarantine.json` with an issue number. Order: the
   directories that back scientific claims first (`tests/unit/physics`, `tests/unit/simulation_backends`,
   `tests/unit/motion_matching`).
4. Add a monthly-decrease assertion to `test_suite_marker_ratchet.py`: store `max_unmarked` in the baseline
   file and fail when `len(unmarked_nodeids) > max_unmarked`; each migration PR lowers it.
5. Do not "fix" this by adding `pytestmark = pytest.mark.unit` to files without running them.

### Tests to Add (UD-R-03)

- `tests/unit/ci/test_check_auto_mark_dry_run.py` — feed the checker a JUnit file with 3 failures and a
  baseline of 2 → exit code 1; baseline 3 → exit code 0; missing file → exit code 2.
- Extend `tests/unit/ci/test_suite_marker_ratchet.py` with `test_unmarked_count_not_above_max`.

### Acceptance Criteria (UD-R-03)

- [ ] The weekly job fails when the failure count rises above the committed baseline.
- [ ] `len(unmarked_nodeids)` is 0, or every remaining ID is in the quarantine file with an issue number.
- [ ] No `continue-on-error` or `|| true` remains on the auto-mark job.

## Merged Report UD-R-26: Resolve the Five Quarantined `safe_eval` Tests and Empty the Stale Entries

A second auditor reported the same defect from a different angle. Fix both together; where the two
specifications differ, the one above governs unless a verification note says otherwise.

### Problem (UD-R-26)

The unit gate skips 31 tests listed in a quarantine file. Five are the tests of the expression evaluator that
receives text typed by users. They still fail, and the gate does not show it.

### Evidence (UD-R-26)

Each listed node was run on its own in this session (`--noconftest`, Tools HEAD):

| Result    | Count | Notes                                                                                                                          |
| --------- | ----- | ------------------------------------------------------------------------------------------------------------------------------ |
| passed    | 12    | stale entries, for example `tests/unit/test_contracts_module.py::TestInvariant::test_failing_invariant_raises_invariant_error` |
| failed    | 10    | includes the five `test_safe_eval.py` entries                                                                                  |
| errored   | 3     | `tests/unit/sidekick/test_agent_panel_wiring.py`                                                                               |
| skipped   | 2     | `test_body_style_switch.py`; skip reason not examined                                                                          |
| no result | 4     | `tests/unit/ai/gui/test_assistant_submodules.py` printed no summary line; not investigated                                     |

The five `safe_eval` failures:

```text
AssertionError: eval must not be called
ValueError: Unsafe operation detected: Starred
Expected regex: 'exceeds the safe limit'   Actual message: 'Exponent too large (> 1000); possible exponentiation bomb'
Expected regex: 'exponent magnitude'       Actual message: 'Exponent too large (> 1000); possible exponentiation bomb'
Failed: DID NOT RAISE ValueError           (10000000 ** 50)
```

Refutation attempt: `../evidence/UD-R/repro_f035.py.txt` calls the live evaluator. `9**9**9**9`, `2**5000`,
`__import__('os').getcwd()` and `(1).__class__` are all refused in under a millisecond, and `10000000 ** 50` is a
harmless 351-digit integer. So these are disagreements between the tests and the Tools implementation, not a
demonstrated hole.

### Fix Specification (UD-R-26)

1. `safe_eval` is owned by `D-sorganization/Tools`. Decide there whether compiling a validated syntax tree and
   passing it to `eval` with empty built-ins is accepted. If it is, delete
   `test_safe_eval_does_not_call_python_eval` and replace it with a test that `__builtins__` is unreachable.
2. Change the two message patterns to `match="exponent"` with `re.IGNORECASE`; assert the refusal, not the wording.
3. For `10000000 ** 50`, bound the result size in Tools (refuse when `exponent * log2(|base|) > 1024`, the range of a double), or
   delete the test if the present limit is accepted.
4. Either support `Starred` in calls or change that test to expect `ValueError`.
5. Remove the five entries from `unit_gate_quarantine.json`, and every entry that passes in the gate's own
   environment. Do not add entries.

### Tests to Add (UD-R-26)

`tests/unit/ci/test_unit_gate_quarantine.py`: assert that no entry names `test_safe_eval.py` and that the number of
entries does not exceed a committed maximum that may only decrease.

### Acceptance Criteria (UD-R-26)

- [ ] `tests/unit/test_safe_eval.py` passes with `UNIT_GATE_QUARANTINE` unset, against the pinned Tools commit.
- [ ] No `safe_eval` node ID is quarantined.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
