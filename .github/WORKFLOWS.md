# Workflow Inventory

This inventory is the ownership ledger for active GitHub Actions workflows.

The current durable guardrail is a no-growth cap at 78 active workflows. The
consolidation target for issue #3835 remains 25 active workflows or fewer after
owners validate low-risk removals.

## Security Audit: `pull_request_target` Workflows (Issue #5915)

Audited 2026-10-24 (RM `docs/security/public-repo-exposure-audit-2026-10.md`).
No workflow uses `pull_request_target`; the last one was retired in #16960.

**`pr-body-lint.yml`** — triggers on `pull_request` (plus `merge_group`, where it
is an explicit no-op job). It checks out only the PR **base** commit
(`persist-credentials: false`) and runs the vendored `shared_scripts` linter from
that trusted tree, so PR head code never executes. PR title, body, labels and
author are **not** bound as step `env:` — the runner prints every step's resolved
`env:` block verbatim in its preamble, so binding the untrusted body there writes
it into the log; instead the probe reads them from `$GITHUB_EVENT_PATH` (the
event-bound, read-only source) and injects them into the module's process env at
runtime. That read is a typed envelope, not a defaulting one: every field the
validators consume (`title`, `body`, `labels`, `user.login`) must be present and
usable, so an empty or wrongly-typed `pull_request` object is `event_invalid`
with a non-zero run, never a payload quietly filled with empty strings that a
check could pass. Read-only permissions (`contents: read`, `issues: read`,
`pull-requests: read`), no repository secrets, and only the closing-reference
step receives the job token (`GH_TOKEN`) for its read-only GitHub lookup; every
validator verdict is a warning, never a failing check; the only steps that fail
on purpose before a probe runs are the runner refusal below and a probe's own
fault status.
The probe itself is one shared layer, `scripts/ci/pr_body_lint_status.py`, used by
both module steps; it runs the module in a child process, so `os._exit`, a signal
or a hang cannot take the reporter down, and the child's diagnostics are captured
from process start. Each probe step is gated on the base checkout
(`steps.base_checkout.outcome == 'success'`) and on nothing else: an implicit
`success()` would let a fault in the first validator skip the second step, so
both terminal records always appear, each carrying its own outcome code, while
the failing probe's own non-zero status still keeps the run red.
Each probe ends in a single terminal structured record and a separate policy
line: `state=available outcome=ran verdict=pass|report` only for one recognised
terminal `PASS:`/`REPORT:` line on the module's stdout, otherwise
`state=unavailable verdict=unverified` with one outcome code
(`absent_from_base` for no file on the base commit,
`no_interpreter` or `no_gh_cli` for a runner that lacks the tool,
`unresolved_module`, `missing_dependency`, `import_defect`,
`runtime_defect`, `no_verdict_data`, `unknown_verdict`, `ambiguous_verdict`,
`verdict_exit_mismatch`, `lookup_unavailable`, `module_nonzero_exit`,
`module_system_exit`,
`event_missing`/`event_unreadable`/`event_invalid`, `unknown_validator`,
`module_timeout`, `fault_record_invalid`, `probe_defect`). Merged stdout and
stderr that is merely nonblank but holds no recognised verdict is
`unknown_verdict`, never `available` and never a pass; text that exists only on
stderr is diagnostics, not a verdict. A `FAIL:` verdict is reported as
`verdict=fail` with the module's own exit. Exit semantics: `0` for a recognised
PASS/REPORT or an expected skip (`absent_from_base`, or a capability gap such as
`no_interpreter`/`no_gh_cli`), the module's own non-zero
status preserved, `3` probe fault (including `probe_defect`), `4` non-integer
SystemExit payload, `5` runtime defect, `6` timeout. Unavailable is never worded
as a pass. What the reporter even retains of a child is bounded where it is read
(128 KiB per stream, head plus tail) and the kept excerpt names its own bound, so
a verbose module can neither grow the reporter nor have a verdict manufactured at
a truncation boundary. The runner-local path, the module's raw stdout/stderr and
any exception text are kept only in `$RUNNER_TEMP/pr-body-lint`, bounded to
64 KiB per module; an `if: always()` cleanup step removes that directory at the
end of the job and it is never uploaded as an artifact — the log carries bounded,
payload-free tokens and a stable `detail_ref=` basename, never the path or the
pull-request fields, so the payload lives for the lifetime of the job only. A
diagnostics sink that cannot be written is said in the log and never displaces
the record, and a fault inside the layer itself ends in one typed `probe_defect`
record rather than a traceback with runner-absolute paths (#16960). Hosted execution is an explicit
`CI_RUNNER_MODE=hosted` opt-in (#16993 decision shape); an unset or unknown value
fails the first step, before the checkout, naming the accepted values -- the
selector never routes hosted implicitly. ✅ Safe (report-only validator;
RM #2427, #16960).

**`anti-phantom-merge.yml`** — uses `pull_request` only (including `labeled` /
`unlabeled`). It checks out trusted **base** SHA only and reads PR files/commits via
the REST API; no `pull_request_target`. ✅ Safe.

**Action item**: when adding new `pull_request_target` triggers, ensure no PR-head
code is executed and no secrets beyond minimum necessary permissions are exposed.

Runner note: most workflows use the self-hosted `d-sorg-fleet` runner. That
runner is administered by repository infrastructure owners. When it is offline,
jobs that target it fail or remain queued rather than silently passing. Because
the runner executes jobs with workflow-scoped `GITHUB_TOKEN` permissions and any
secrets explicitly exposed by each workflow, every write scope must be visible in
this table and treated as a security boundary.

## Agent Automation Budget Contract

Mutating workflows owned by `@agents` are permitted only under these default
guardrails until the active workflow count reaches the 25-workflow target:

- **Max wall time:** each mutating agent workflow must set a workflow or job
  timeout and fail closed when the budget is exhausted.
- **Max parallel sessions:** agent launchers must keep explicit parallelism
  limits in workflow inputs or command arguments; unbounded fan-out is not
  allowed.
- **Concurrency:** queue writers and branch mutators must document the
  concurrency group, queue lock, or idempotency key that prevents duplicate
  writes.
- **Audit artifact:** prompts, target refs, modified files, approvals, command
  outcomes, and generated PR/issue links must be reconstructable from workflow
  logs or durable artifacts without exposing secrets.
- **Human approval:** destructive, release-impacting, or security-impacting
  agent actions require owner review before merge, release, or workflow-control
  mutation.

<!-- prettier-ignore-start -->
| File                                 | Trigger                                                   | Owner     | Permissions                                                 | Purpose                                                                                                | Replaceable by           |
| ------------------------------------ | --------------------------------------------------------- | --------- | ----------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ | ------------------------ |
| development-admission-report.yml     | workflow_run (completed CI Standard)             | @infra    | contents: read                               | KEEP: publish bounded immutable admission evidence after protected successful default pushes.        | n/a                      |
| reusable-admission-report-publisher.yml | workflow_call                                  | @infra    | contents: read; scoped provider App read       | KEEP: canonical protected publisher copy with pinned runtime and report/receipt provenance.            | n/a                      |
| agent-metrics-dashboard.yml          | workflow_dispatch/schedule                                | @infra    | contents: read                                              | KEEP: publish agent metrics dashboard data.                                                            | n/a                      |
| agent-api-conformance.yml            | pull_request/push/merge_group                             | @core     | contents: read                                              | KEEP: Fleet Agent API v1 conformance runner for ``ud-sim-mcp`` (#15022).                               | n/a                      |
| anti-phantom-merge.yml               | pull_request                                              | @core     | contents: read / pull-requests: write                       | KEEP: blocks phantom PRs with zero real diff (anti-phantom-merge gate).                                | n/a                      |
| approve-same-repo-runs.yml           | schedule/workflow_dispatch                                | @infra    | actions: write                                              | KEEP: approves same-repo action_required runs so bot branch-updates cannot freeze PRs (#8754).         | n/a                      |
| api-parity-matrix-artifact.yml       | push/workflow_dispatch                                    | @core     | contents: read                                              | KEEP: publish the generated API vs PyQt6 vs web parity matrix after merge; report-only (#17267). | n/a                      |
| architecture-map-contract.yml        | push/pull_request                                         | @core     | contents: read                                              | KEEP: validates maintainable Mermaid C4 architecture maps (C4.md contract).                            | n/a                      |
| Bot-CI-Trigger.yml                   | issue_comment/workflow_dispatch                           | @infra    | contents/actions: write                                     | MERGE: comment-driven CI trigger for bot workflows.                                                    | PR-Comment-Responder.yml |
| ci-engine-models.yml                 | pull_request/push/workflow_dispatch                       | @core     | contents: read                                              | KEEP: drake URDF regeneration drift gate (#4129).                                                      | n/a                      |
| ci-failure-digest.yml                | workflow_run/workflow_dispatch                            | @infra    | contents/issues: write                                      | KEEP: summarize CI failures for maintainers.                                                           | n/a                      |
| ci-optional-stack.yml                | pull_request/workflow_dispatch                            | @core     | contents: read                                              | KEEP: optional dependency stack checks.                                                                | n/a                      |
| ci-requires-opensim.yml              | pull_request/push/workflow_dispatch/schedule              | @core     | contents: read                                              | KEEP: real OpenSim 4.6 on path filter or `ci:opensim` label, nightly, not merge queue (#13571).        | n/a                      |
| ci-standard.yml                      | push/pull_request/merge_group/workflow_dispatch/schedule  | @core     | contents: read                                              | KEEP: fast PR/push checks and full merge-group integration, with one fail-closed quality-gate.         | n/a                      |
| codex-review-request.yml | pull_request | @infra | contents/issues/pull-requests: read | KEEP: thin caller; requests one Codex review for risky or large PRs (fleet-workflows reusable). | None |
| Code-Metrics.yml                     | workflow_dispatch                                         | @core     | contents/pull-requests: write                               | KEEP: advisory code metrics reporting; blocking DRY ratchet lives in ci-standard.                      | n/a                      |
| conflict-disarm.yml                  | push/schedule/workflow_dispatch                           | @infra    | contents/pull-requests: write                               | KEEP: dry-run conflict auto-disarm caller for merge-queue conflicts (RM #2195; UD #12634 excluded).  | n/a                      |
| critical-files-guard.yml             | pull_request                                              | @core     | contents: read                                              | KEEP: protect critical file changes.                                                                   | n/a                      |
| dataset-denylist.yml                 | pull_request/merge_group                                  | @core     | contents: read                                              | KEEP: fails PRs that add denylisted dataset payload paths (#16461).                                    | n/a                      |
| divergence-inventory-artifact.yml    | push/workflow_dispatch                                    | @core     | contents: read                                              | KEEP: publish the v2 divergence inventory after merge; gate its committed freshness on main (#16118, #16378). | n/a                      |
| docker-security-scan.yml             | pull_request/workflow_dispatch                            | @security | contents/security-events: write                             | KEEP: Docker image security scan.                                                                      | n/a                      |
| docker-size-gates.yml                | push/pull_request/workflow_dispatch                       | @infra    | contents: read                                              | KEEP: Docker artifact size gates; builds on host `ud-buildkit` (#13208).                               | n/a                      |
| docker-smoke.yml                     | push/pull_request/workflow_dispatch                       | @infra    | contents: read                                              | KEEP: modular-profile smoke tests; shared BuildKit builder per host (#13208).                           | n/a                      |
| docs-ci.yml                          | pull_request/workflow_dispatch                            | @docs     | contents: read                                              | KEEP: documentation validation.                                                                        | n/a                      |
| docs-governance.yml                  | pull_request/workflow_dispatch                            | @docs     | contents: read                                              | KEEP: docs governance checks.                                                                          | n/a                      |
| fleet-policy-gate.yml                | pull_request/merge_group/workflow_dispatch/daily schedule | @infra    | contents: read / Repository_Management contents: read (App) | KEEP: central fleet policy and development-log gate; manual and daily audit.                           | n/a                      |
| heavy-tests-opt-in.yml               | pull_request/workflow_dispatch                            | @core     | contents: read                                              | KEEP: manually opted per-engine heavy tests on the self-hosted fleet.                                  | n/a                      |
| humanoid-models-drift.yml            | pull_request                                              | @physics  | contents/pull-requests: read/write                          | KEEP: PARITY-MODEL-BUILD drift gate (issue #4094, spec §2.6).                                          | n/a                      |
| maturin-movement-optimizer.yml       | push/pull_request/workflow_dispatch                       | @core     | contents: read                                              | KEEP: builds vendored movement_optimizer_core Rust wheel + runs parity non-skipped (#7604).            | n/a                      |
| motion-matching-leaderboard.yml      | pull_request/workflow_dispatch                            | @physics  | contents/pull-requests: write                               | KEEP: cross-option motion-matching leaderboard reports.                                                | n/a                      |
| issue-closure-policy.yml             | issues                                                    | @core     | issues: write / pull-requests: read                         | KEEP: reopens epic/acceptance-criteria issues closed without a merged PR or wontfix.                   | n/a                      |
| Maintenance-Global-Control.yml       | workflow_dispatch                                         | @infra    | actions: write                                              | KEEP: global workflow control plane.                                                                   | n/a                      |
| cross-engine-equivalence.yml         | pull_request/push/workflow_dispatch                       | @physics  | contents: read                                              | KEEP: PARITY-EQUIVALENCE plus Canonical Core conformance gate (issues #4096, #6780).                   | n/a                      |
| cross-engine-leaderboard.yml         | pull_request/workflow_dispatch                            | @physics  | contents/pull-requests: write                               | KEEP: PARITY-LEADERBOARD result report (issue #4097).                                                  | n/a                      |
| cross-engine-leaderboard-publish.yml | push/schedule/workflow_dispatch                           | @physics  | contents: write                                             | KEEP: publish machine-readable cross-engine leaderboard JSON (issue #4713; PR trigger removed #13572). | n/a                      |
| jaxsim-upgrade-guard.yml             | pull_request/workflow_dispatch                            | @physics  | contents: read                                              | KEEP: pinned JaxSim optional dependency upgrade guard with equivalence/gradient checks.                | n/a                      |
| urdf-cross-engine-equivalence.yml    | pull_request/push/workflow_dispatch                       | @physics  | contents: read                                              | KEEP: URDF cross-engine forward-sim equivalence gate (issue #4542).                                    | n/a                      |
| docs-currency-warning.yml            | pull_request                                              | @docs     | contents: read / pull-requests: write                       | KEEP: advisory motion_matching docs-currency PR comment.                                               | n/a                      |
| nightly-cross-engine.yml             | schedule/workflow_dispatch                                | @physics  | contents: read                                              | KEEP: nightly cross-engine validation.                                                                 | n/a                      |
| render-preset-smoke.yml              | schedule                                                  | @physics  | contents: read                                              | KEEP: pinned synthetic render QC, same-commit replay and quarantine deadlines (#17992).                | n/a                      |
| motion-matching-smoke.yml            | schedule/workflow_dispatch                                | @physics  | contents: read / issues: write                              | KEEP: nightly slow motion-matching smokes, incl. MuJoCo-native driver match (#12784).                  | n/a                      |
| Nightly-Doc-Organizer.yml            | schedule/workflow_dispatch                                | @docs     | contents/pull-requests: write                               | MERGE: nightly docs cleanup.                                                                           | docs-ci.yml              |
| latex-references.yml                 | pull_request                                              | @docs     | contents: read                                              | KEEP: compiles docs/research LaTeX references with pinned Tectonic (#11641).                           | n/a                      |
| lint-workflow-files.yml              | pull_request                                              | @core     | contents: read / pull-requests: write                       | KEEP: enforces timeout, concurrency, and cancel-in-progress on modified workflows.                     | n/a                      |
| local-only-runner-guard.yml          | pull_request/push/workflow_dispatch                       | @core     | contents: read                                              | KEEP: canary that rejects any workflow routing jobs to GitHub-hosted runners.                          | n/a                      |
| package-standalone-sidekick.yml      | pull_request                                              | @core     | contents: read                                              | KEEP: builds sdist + wheel, uploads as artifacts, and smoke-tests the wheel.                           | n/a                      |
| pdf-size-guard.yml                   | pull_request                                              | @docs     | contents: read                                              | KEEP: PDF signature and repository-boundary guard.                                                     | n/a                      |
| pr-size-gate.yml                     | pull_request/merge_group                                  | @infra    | contents: read / pull-requests: write                       | KEEP: advisory PR changed-line report vs 500 reference; notices/warnings, optional ``size:large`` label (#14741, RD #4118). | n/a                      |
| pr-auto-labeler.yml                  | pull_request                                              | @triage   | pull-requests: write                                        | KEEP: PR labeling.                                                                                     | n/a                      |
| pr-body-lint.yml                     | pull_request/merge_group                                  | @infra    | contents/issues/pull-requests: read                         | KEEP: report-only PR body closing-reference lint run from the trusted base commit (RM #2427, #16960); hosted lane only on an explicit `CI_RUNNER_MODE=hosted`; does not block merge. | n/a                      |
| quality-gate.yml                     | pull_request/workflow_dispatch                            | @core     | contents: read                                              | KEEP: blocking repo-wide Law-of-Demeter ratchet for production `src/` Python code.                     | n/a                      |
| realtime-soak.yml                    | workflow_dispatch/schedule                                | @realtime | contents: read                                              | KEEP: nightly/manual Rust realtime WebSocket soak validation (#5235).                                  | n/a                      |
| kernel-wheel.yml                     | workflow_call/pull_request                                | @release  | contents: read                                              | KEEP: builds and verifies the Windows x64 upstream_physics wheel (#18565); publishes nothing.          | n/a                      |
| release.yml                          | push                                                      | @release  | contents: read; job-scoped release/attest                   | KEEP: exact-main companion artifacts and draft-first verified tag releases.                            | n/a                      |
| release-sidekick-binary.yml          | push/workflow_dispatch                                    | @release  | contents: write                                             | KEEP: produces one-file Sidekick binaries via PyInstaller.                                             | n/a                      |
| security-osv-monitor.yml             | schedule/workflow_dispatch                                | @security | contents/issues/security-events: write                      | KEEP: scheduled OSV vulnerability triage SLA monitor.                                                  | n/a                      |
| scheduled-failure-watch.yml          | schedule/workflow_dispatch                                | @infra    | contents: read / issues: write / actions: read              | KEEP: files one issue when any scheduled workflow fails 2 consecutive runs; closes it on recovery (#16701). | n/a                      |
| ui-npm-audit-advisory.yml            | schedule/workflow_dispatch                                | @infra    | contents: read                                              | KEEP: advisory-only live-network npm audit for ui/; keeps it out of the blocking merge_group gate (UD#11594, UD#16130). | n/a                      |
| shadow-workflow-consolidation.yml   | pull_request/workflow_dispatch                            | @core     | contents: read                                              | PILOT: shadow consolidation parity report alongside architecture-map-contract and spec-check; never deletes predecessors (#16552). | n/a                      |
| spec-check.yml                       | pull_request/workflow_dispatch                            | @core     | contents: read                                              | KEEP: SPEC freshness validation; a valid change fragment stands in for the SPEC.md edit.               | n/a                      |
| stale-cleanup.yml                    | schedule/workflow_dispatch                                | @infra    | issues/pull-requests: write                                 | KEEP: stale issue and PR cleanup.                                                                      | n/a                      |
| Stub-Introduction-Guard.yml          | pull_request                                              | @core     | contents: read                                              | KEEP: fails PRs that introduce new stub/placeholder patterns without a tracking issue.                 | n/a                      |
| suite-markers-baseline.yml           | pull_request/merge_group/workflow_dispatch                 | @core     | contents: read                                              | REPORT-ONLY: records the unmarked suite-marker baseline and hard-fails collection errors (#16611, epic #16527). | n/a                      |
| tauri-build.yml                      | push/pull_request/workflow_dispatch                       | @desktop  | contents: read                                              | KEEP: Tauri desktop build.                                                                             | n/a                      |
| Verify-Issue-Closure.yml             | issues                                                    | @core     | issues: write / pull-requests: read                         | KEEP: reopens issues closed without implementation evidence, with cascade protection.                  | n/a                      |
| vendor-freshness.yml                 | schedule/workflow_dispatch                                | @infra    | contents/issues: write                                      | KEEP: vendored dependency freshness.                                                                   | n/a                      |
| anti-phantom-merge.yml               | pull_request                                              | @infra    | contents: read                                              | KEEP: blocks merges that claim to fix an issue without changes that close it.                          | n/a                      |
| issue-closure-policy.yml             | issues/pull_request                                       | @infra    | issues: write                                               | KEEP: enforces "no closure without evidence" policy on issue closes.                                   | n/a                      |
| lint-workflow-files.yml              | pull_request                                              | @infra    | contents: read                                              | KEEP: lint .github/workflows/\*.yml for syntax + actionlint findings.                                  | n/a                      |
| Stub-Introduction-Guard.yml          | pull_request                                              | @infra    | contents: read                                              | KEEP: rejects newly-introduced TRACKED_TASK/`pass`/`...` stubs.                                        | n/a                      |
| Verify-Issue-Closure.yml             | issues                                                    | @infra    | issues: write                                               | KEEP: reopens issues closed without a merged PR (#641 fleet policy).                                   | issue-closure-policy.yml |
| lock-refresh.yml                     | workflow_dispatch                                         | @infra    | contents/pull-requests: write                               | KEEP: regenerates pip lockfiles on ubuntu + Python 3.12 via `make sync-deps` and opens a PR (#9533).   | n/a                      |
| collate-changes.yml                  | push/workflow_dispatch                                    | @infra    | contents/pull-requests: write                               | KEEP: folds merged `changes/` fragments into SPEC.md and the dev log via a bot PR (RM#1976).           | n/a                      |
| development-log-archive.yml          | schedule/workflow_dispatch                                | @infra    | contents/pull-requests: write                               | KEEP: nightly archiver for terminal dev-log rows via `development_log.py --archive` and a bot PR.      | n/a                      |
| wizard-pack.yml                      | push/pull_request/workflow_dispatch                       | @core     | contents: read                                              | KEEP: builds and verifies Sidekick Drift Wizard SQLite knowledge pack artifact (#10943).               | n/a                      |
<!-- prettier-ignore-end -->

## Engine and Conda Cache Contract (Issue #13579)

Per `docs/ci-cd/CACHE_CONTRACT.md` (Repository_Management #2224), engine image layer caching uses host-shared BuildKit builders (`ud-buildkit`) via `scripts/ci/shared_buildkit.py ensure`.

- **BuildKit Layer Cache:** Scoped to host builder `ud-buildkit` with GC thresholds configured in `scripts/ci/buildkitd.ud.toml`. Per-runner `type=local` or `type=gha` exports are forbidden.
- **Conda Package Caching:** Not Applicable (N/A). UpstreamDrift CI does not create or resolve Conda environments on self-hosted runners (all workloads execute in containerized Docker images or with host Python/pip). Any future workflow introducing Conda environment creation must configure `CONDA_PKGS_DIRS` on a host-local path per CACHE_CONTRACT.md, as enforced by `tests/unit/scripts/test_engine_cache_contract.py`.
