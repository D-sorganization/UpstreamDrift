---
issue: 17295
summary: "ci: anti-phantom guard counts ui/src/ and ui/src-tauri/ as implementation in Rule 2 and recognises ui/ paths referenced by closed issues in Rule 3"
---

Handoff

- Branch: `claude/17295-anti-phantom-ui`; closes #17295.
- Change: `.github/workflows/anti-phantom-merge.yml` Rule 2 accepts `ui/src/` and
  `ui/src-tauri/` (not UI docs, lockfiles or config), and
  `scripts/ci/check_phantom_guard_paths.py` recognises `ui/` paths and `.tsx`.
- Rule 3 reference contract: an issue-body match counts only when it carries a
  recognized extension or resolves to an existing path inside the repository, so
  prose such as `ui/ux` is never a path requirement.
- Validation: `tests/ci/test_anti_phantom_merge_workflow.py` and
  `tests/scripts/test_check_phantom_guard_paths.py` (red before the edit).
- Next step: independent review and merge.
