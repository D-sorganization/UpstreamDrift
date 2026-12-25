# CI Standard Fast and Full Tiers

## Scope and Required Check

Issue #13577 separates event tiers without changing the required check name,
`quality-gate`, runner policy, test tolerances, coverage floors or test commands.
The reviewed required-check export is pinned at
`scripts/config/ci-required-checks-live.json` (sourced from the live
`Repository_Protections` ruleset export; see `tests/ci/test_ci_required_checks_live.py`).
Collected 2026-10-24 UTC:
UpstreamDrift's exported required context is `quality-gate`. No repository
settings are changed by this implementation.

| Event                                           | Tier | Full-Only Jobs                  |
| ----------------------------------------------- | ---- | ------------------------------- |
| `pull_request`                                  | Fast | Skipped except `security-scans` |
| `push`                                          | Fast | Skipped except `security-scans` |
| `merge_group`                                   | Full | Required for code changes       |
| `schedule`, `workflow_dispatch`, unknown events | Full | Required for code changes       |

The full-only jobs are `security-scans`, `tests` (the integration matrix),
`rust-wheel-parity`, `core-only-install` and `alembic-postgres-round-trip`.
`security-scans` is the deliberate exception: it also runs on `push` to `main`
(#15765) because a direct or queue-less main commit must still be scanned, and
on `pull_request` (#17017) so a Semgrep finding fails the PR instead of
surfacing only in the merge queue (its steps are delta-scoped on PRs).
Their existing steps, dependency installation and tests are unchanged. Lint,
structure and pinning guards, the sharded unit gate, the always-on minimal lane,
frontend tests, Rust quality checks and consumer/contract checks remain on PRs.
Existing fork restrictions and docs/publication routing still apply.

`dependency-advisory-delta` (#16905) runs on `pull_request` and `merge_group`
only, because it compares the `ui/` lockfile with the event's base commit. It
fails on high or critical npm advisories the change introduces, never on ones
already present at the base. The aggregate requires it to succeed on those two
events and to be skipped on every other event. Waivers live in
`scripts/config/npm_advisory_waivers.json`.

The event provider is vendored byte-for-byte from Repository_Management at the
revision and SHA-256 recorded in
`scripts/config/ci_event_classifier_provenance.json`. It is separate from the
existing OpenSim lane classifier. Only its `tier` output is used: the existing
changed-path detector retains docs/publication authority. An empty PR diff
retains every path-specific gate; a failed diff or classifier fails its job.

## Fail-Closed Aggregation

One `quality-gate` job runs with `always()` on PR and merge-group events. Its
static dependency graph includes both tiers, so failed prerequisites and
unexpected child conclusions reach the aggregate. Expected fast-tier skips are
allowed only for the five named full-only jobs, except `security-scans` on
`push` and `pull_request`, which the gate requires to succeed. A failed or cancelled child is
never excused as an expected skip; a skipped required full-tier child fails.
Missing or invalid tier output also fails. The aggregate checks that the tier
matches the actual event and rejects docs-only code waivers on non-PR events. The always-on lane and agent-context
check remain mandatory, including docs-only PRs.

## Known Failures Before Quarantine Adoption

This change adds no quarantine, rerun, `continue-on-error`, marker exclusion or
new baseline entry. Existing unit-gate quarantine ratchets remain unchanged;
their entries may only be removed under the existing policy. The OpenSim
failure triage is tracked by #13582 and its merged implementation #13589.
Reproducible defects and infrastructure failures are not classified as flakes.
Until #13580 implements the fleet quarantine standard, a failure of an executed
required child blocks its tier. Moving an integration job to the full tier
does not declare that job green or qualified.

## Validation and Live Acceptance

The workflow tests execute the production aggregate shell with fixture child
conclusions for fast/full, docs-only and fork cases. They reject failed,
cancelled and unexpectedly skipped full-tier children, invalid tier output,
and unexpected heavy-job failures in the fast tier. Classifier tests check its
pinned bytes, event mapping and conservative empty-diff behavior.

```bash
python3 -m pytest -o addopts= --confcutdir=tests/ci \
  tests/ci/test_ci_standard_workflow.py \
  tests/ci/test_required_check_contract.py \
  tests/ci/test_classify_event_tier.py -q
```

These are executable software checks, not live GitHub scheduler evidence.
The first actual merge-group canary must demonstrate that a failing full-tier
child prevents approval. Post-deployment P90 observation (seven UTC days, 15-minute
provisional target) is operational follow-up after merge and is not a merge gate.

## Observation Window and Rollback

UD maintainers own the seven complete UTC days after the workflow is deployed.
Record the deployment commit and exact window bounds. Collect PR workflow-run
creation timestamps and `quality-gate` job completion timestamps with complete
pagination; retain run IDs, attempt numbers, event, head SHA and conclusions.
For successful PR runs, measure wall time from run creation to aggregate
completion (including queue and dependency wait), and report the nearest-rank
P90, sample count and collection coverage. Report failed, cancelled, timed-out
and skipped attempts separately; none belongs in the successful-duration
denominator. Keep retried attempts identifiable rather than counting a rerun
as an independent PR arrival. An incomplete or empty sample is inconclusive.

The provisional fast-tier P90 target is 15 minutes. Investigate or revert this
workflow change if a complete seven-day sample exceeds that target, if the
full-tier canary permits a failed child, if required contexts stop reporting,
or if the required-check failure rate worsens against the stated baseline.
A safety-contract violation warrants immediate rollback without waiting for
the seven-day window. Revert the workflow and classifier adoption together;
do not alter branch protection, disable required checks, widen tolerances or
cancel other sessions' CI as a workaround. Post-deployment evaluation is not
a merge gate and remains outstanding until measured evidence is attached.

## Reviewed Test Retirements and Shard Balance

The code-quality job runs `scripts/ci/check_deleted_test_files.py` on PRs before
installing dependencies, independently of core-test selection and skip decisions.
The existing core-lane check still enforces the merged result in the merge queue.
For an intentional retirement, include its exact path, governing issue and review
rationale in `scripts/config/reviewed_test_deletions.json` in the deleting PR.
Review that record together with replacement coverage or the retirement reason;
missing records, malformed records and unrelated deletions fail closed. No blanket
label exempts unlisted files.

Six-shard assignment packs every file recorded in
`scripts/config/unit_gate_shard_balance.json` longest-first (#16255). That
receipt stores the full per-file JUnit sums from the cited 3-shard merge-group
run, plus the source commit, job IDs and the four-worker xdist width. Those sums
are not wall-clock. Files whose sums later moved by at least 24 seconds were
refreshed from merge-group run 47579142562 so shard 3 does not keep that
stale heavy share, and the matrix was raised from 3 to 6 legs (`shard_count: 6`)
so each leg runs half as many modules and avoids ~30-minute merge-group runs
and xdist worker crashes. After that pack, an unpackaged test file that shares
its filename with another moves to a shard that does not already hold the
filename, so pytest prepend mode does not raise ImportPathMismatchError.
Files absent from the table, and any shard count other
than `shard_count`, stay on CRC32. The unit-gate leg timeout is 45 minutes,
ten minutes above the 35-minute cancellation in run 47364009666.

That fallback is why the receipt and the matrix must never drift apart on
their own: `evidence_weights` returns nothing once `shard_count` and the
matrix disagree, so raising the leg count without re-measuring discards every
recorded sum at once. `tests/ci/test_unit_gate_shard.py` pins the state #16287
bought: the receipt matches the matrix, every recorded module still exists in
the tree, at least 60% of collectable modules carry a measured weight, and the
heaviest planned leg still fits `timeout-minutes` at the receipt's recorded
xdist width. Those checks fail a pull request in seconds; before them the only
signal was a merge queue evicted 45 minutes into a leg.
