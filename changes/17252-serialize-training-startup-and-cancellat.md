---
issue: 17252
summary: "Serialize Training Startup and Cancellation; Cover Nonexistent Dataset Folders"
---

## Handoff

Branch: `fix/training-controller-main-052`; PR: #17522; commit: see Git history.
Serialize scheduler admission, handle publication and competing status updates.
Preserve cancellation during startup and tolerate a job finishing during close.

Failing-first evidence at 6db99e50: three new race regressions failed, nine tests
passed. The nonexistent-folder early-return mutation failed the new regression
(one failed, four passed); the existing production guard already refuses it.
Targeted lifecycle/dataset tests: 28 passed (also 28 under `-O`). The broader
training/dashboard and minimum unit gates passed: 767 passed, two skipped.
Whole-tree Ruff lint/format and touched-file mypy passed. Submodules initialized
at their pins; execution uses the repository venv with offscreen backends.
`scripts.pre_pr` is absent at this PR base; design-manual governance passed.
The first broad run had 12 subprocess import failures from an incomplete
PYTHONPATH; including the worktree root fixed them without code changes.

Remote advanced to ac40b2df during this lane with another implementation of the
same fixes. Rebased onto and preserved that commit, including its close lock
and startup/follower tests. Replaced the injected, timing-dependent sweep test
with a real completion between list_jobs and cancel. Final combined tree:
769 unit tests passed, two skipped; 30 targeted tests passed under `-O`.
Whole-tree Ruff lint/format and mypy on all four touched Python files passed.
No production dataset change was needed: the missing-path guard already works.
Next step: independent exact-head review. No self-approval, arming or merging.
