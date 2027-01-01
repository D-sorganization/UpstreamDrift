---
issue: 18408
summary: "draw the posed golfer shirt taut over the chest"
---

## Handoff

Branch: `fix/18408-posed-torso-drape`; PR: #18421.
Commit: use the PR head containing this fragment.
Repair: merge main normally, classify the synthetic cloth tests as unit tests,
and use a schema-valid fragment filename. The script remains a render-preparation
utility; this repair makes no new visual or physics acceptance claim.
Validation: the suite-marker and fragment gates failed before the repair and
passed afterward. Synthetic cloth tests and the standard DbC/core/utils pre-push
scope passed, with optional dependencies skipped. Full-tree Ruff lint/format and
targeted mypy passed. `scripts.pre_pr` is absent from this checkout; invoking it
reports `No module named scripts.pre_pr`.
Reconciliation: retain the released Gemini repair at `8d919837d5` through a
normal merge; its unit marker and fragment rename agree with this repair.
Next step: independent exact-head review and arming after checks pass.
