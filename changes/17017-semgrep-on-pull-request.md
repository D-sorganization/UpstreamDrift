---
issue: 17017
summary: "ci(security): security-scans runs Semgrep on pull_request too, so a Semgrep finding fails the PR instead of only the merge queue, with the quality-gate aggregate and the CI tier contract kept in step"
---

Handoff

- Branch: `muse-cli-desk-17017-semgrep`; pull request #17020 (partial slice of
  #17017, no closing line).
- Change: `security-scans` in `.github/workflows/ci-standard.yml` now also runs
  on `pull_request` under the same non-docs `code_changed` condition; the
  Semgrep steps were already delta-scoped on PRs, so this only stops the job
  from being skipped outside the merge queue. `quality-gate` expects the job on
  `pull_request` as it already did on `push`; `tests/ci/ci_tier_contract.py` and
  `docs/operations/ci-standard-tiers.md` mirror the tier.
- No rule, config, path or waiver changed — the Semgrep invocations are
  byte-identical, and the new test pins the rule scope, file coverage and the
  PR/merge_group gating so a later edit cannot silently narrow them.
- Validation: `tests/ci/test_semgrep_pr_merge_group_alignment_17017.py` (red
  before the workflow edit), plus `test_ci_standard_workflow`,
  `test_classify_event_tier` and `test_ci_guard_failures_15765`; `ruff check`
  and `ruff format --check` clean; `mypy` clean on the touched Python;
  workflow YAML parses; the quality-gate shell passes `bash -n`.
- This fragment is the SPEC.md stand-in this PR needs: `ci-standard.yml` is not
  a `source/` path, but the two `tests/ci` files are, so `spec-check.yml`
  required either a SPEC.md edit or a fragment. `collate-changes.yml` writes the
  PR-keyed row after merge.
- Next step: review the tier contract and merge; nothing is armed.
