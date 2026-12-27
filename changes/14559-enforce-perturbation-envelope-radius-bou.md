---
issue: 14559
summary: "Enforce Perturbation Envelope Radius Bounds and Clarify Independent Acceptance Gates"
---

## Handoff

- Branch: `feat/upstreamdrift-14559-slice-2403`; PR: #17458.
- Commit: the commit containing this fragment, based directly on
  `1b26e163e380158783bb2eb5df5a5815155db747`; no merge from main.
- Bounds regression evidence: four failures before the implementation,
  covering below-minimum and above-maximum inputs with default and custom
  configuration. Both endpoints are accepted; all four combinations of
  rho acceptance and delivery compliance are pinned independently.
- Validation: 44 envelope tests passed normally and under `python -O`;
  affected tests plus the required unit scope: 272 passed, 1 skipped,
  903 deselected. Ruff check and format passed across the repository;
  mypy passed on both touched Python files. Design-manual governance passed.
- Environment limitations: `scripts.pre_pr` is absent at this branch head;
  the coordination claim endpoint timed out after a fail-open claim lookup.
- Next step: independent exact-head review. No self-review, arming, or merge.
