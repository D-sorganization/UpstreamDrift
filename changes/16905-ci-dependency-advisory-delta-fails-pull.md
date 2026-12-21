---
issue: 16905
summary: "ci: dependency-advisory-delta fails pull_request and merge_group runs only on high or critical npm advisories the ui lockfile change introduces, and quality-gate requires it"
---

Handoff

- Branch: `claude/16905-advisory-delta-wiring`; closes #16905.
- Change: `ci-standard.yml` runs `scripts/ci/advisory_delta.py` in a new
  `dependency-advisory-delta` job on `pull_request` and `merge_group` when `ui/`
  changed; `quality-gate` requires success there and a skip on other events.
- Validation: `tests/ci/test_advisory_delta_workflow.py` (red before the edit).
- Next step: independent review and merge.
