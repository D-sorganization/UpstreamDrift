---
issue: 17062
summary: "docs(model_appearance): record what guards the face_basis_transfer.py typing and row-major binding fixed in #17065"
---

- Branch: `fix/17062-face-basis-unravel`.
- Scope: this note only; no source and no test change.
- Source fix: `bind_to_surface` now takes the winner with
  `divmod(int(np.nanargmin(distance)), distance.shape[1])`, the C-order
  `(face, option)` pair the `np.unravel_index` unpack used to produce. Merged on
  `main` in #17065.
- Guards: the pre-push `mypy` hook in `.pre-commit-config.yaml` (mypy 1.13.0,
  numpy 2.2.6) checks the typing;
  `tests/unit/model_appearance/test_face_basis_transfer_17062.py` pins the
  row-major winner on a non-square `(F, 4)` grid, the non-square contract test
  the issue asks for.
- No mypy pytest wrapper: CI's mypy 1.20.1 also accepts the pre-fix code, so the
  wrapper skipped everywhere except a hand-pinned environment.
- Closure: `Refs #17062` only. Both acceptance criteria are already on `main`,
  so the issue can be closed citing #17065 and that contract test; this note
  does not close it.
