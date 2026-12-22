---
issue: 17062
summary: "fix(model_appearance): bind_to_surface indexes its query rows instead of iterating them, so the pre-push mypy hook passes on face_basis_transfer.py under the numpy 2.2.6 stubs"
---

- Branch: `fix/17062-face-basis-unravel`.
- Cause: the stubs type iteration over an unknown-rank array as scalars; the `np.unravel_index` line named in the issue type-checks and is unchanged.
- Validation: the new mypy regression test fails before the fix and passes after under the hook pins (mypy 1.13.0, numpy 2.2.6); CI mypy 1.20.1 accepts both versions; no numerical change.
- Blockers: none. Next step: independent review.
