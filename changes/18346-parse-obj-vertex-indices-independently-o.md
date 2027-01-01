---
issue: 18346
summary: "Parse OBJ vertex indices independently of normal and texture indices in native viewer round-trip tests"
---

PR #18403 repair: merged main at 251cdf9185f808dd9081c4f6ed19eae00c523695
normally, then reproduced the merge-group failure on `38//38` before changing
the parser. New plain, normal-only and texture-plus-normal face cases ran first:
one passed and two failed before the fix; all six body-mesh tests now pass.

Validation: repository-wide Ruff lint and formatting pass; touched-test mypy
passes. The marked unit gate plus body-mesh and canonical-normal tests reports
249 passed, 1 skipped. The entire native-viewer directory was executed:
1283 passed, 13 skipped, 14 failed and 7 errors. Remaining local failures involve
disabled GL rendering, mocked optional native engines, a Windows path assertion
and a subprocess import; this is not a clean full-suite acceptance claim.
Windows MuJoCo rejects `MUJOCO_GL=egl`; the full run used `disable` to keep
execution headless. Tools source was extracted from the exact pinned commit
44c89cc67d41a9e1ed64788589e98a5244f7507f without submodule commands.
`scripts.pre_pr` remains unavailable in this repository.

Handoff: branch `codex-ud18403-repair` updates the existing remote branch
`codex-ud18346/appearance-slice` and PR #18403. The repair commit records its
model attribution; the preceding main merge records the contributing models
identified in the merged history. Next step: protected CI and independent
exact-head review. No self-review, arming or merge.
