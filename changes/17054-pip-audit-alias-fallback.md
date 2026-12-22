---
issue: 17054
summary: "fix(ci): the pip-audit severity gate looks up an advisory's aliases when OSV has no record under the reported id, and still fails closed when none resolves"
---

- `scripts/ci/check_pip_audit_severity.py`: on a 404 for the reported id, each
  alias is queried in order and the worst severity among the records that resolve
  applies. No id resolving, or any non-404 lookup failure, still exits 2.
- Waiver matching and expiry are unchanged.
- This does not clear the `dependency-consistency` runtime audit, which calls
  `pip_audit` directly and needs the #17054 waiver.
