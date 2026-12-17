---
issue: 16701
summary: "build_hooks.py pinned-Tools refusal names the searched root and the fix"
branch: "claude/16701-pinned-tools-roots"
---

`build_hooks.py` raised `Pinned Tools package roots are required ... missing: shared, sidekick, chat, python/src/utils, contracts.py` with no location or remedy, and the weekly heavy lane failed nine scheduled runs before the cause was seen. `_missing_tools_roots_message` now names the searched `vendor/ud-tools/src` root and both fixes (`./.github/actions/fetch-pinned-tools` in Actions, `git submodule update --init vendor/ud-tools` locally). Tests in `tests/unit/test_build_hooks.py`.
