---
issue: 17062
summary: "docs(model_appearance): record what guards the face_basis_transfer.py typing fixed in #17065"
---

- Branch: `fix/17062-face-basis-unravel`.
- Scope: this note only; the source fix landed in #17065.
- Guards: the pre-push `mypy` hook in `.pre-commit-config.yaml` (mypy 1.13.0, numpy 2.2.6) checks the typing; `test_face_basis_transfer_17062.py` covers the runtime binding contract.
- No mypy pytest wrapper: CI's mypy also accepts the pre-fix code, so it would have skipped outside a hand-pinned environment.
