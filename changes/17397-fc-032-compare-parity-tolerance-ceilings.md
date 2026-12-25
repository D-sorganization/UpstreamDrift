---
issue: 17397
summary: "FC-032: compare parity tolerance ceilings with the base branch so a PR cannot relax them"
branch: "fix/17397-parity-tolerance-baseline"
paths: "`scripts/validate_parity_capability_matrix.py`, `.github/workflows/ci-standard.yml`"
---

Adds --baseline-ref to the parity gate, reads matrix+tolerances at the ref via git show, fails closed on an unreadable ref, and wires the comparison into ci-standard code-quality.
