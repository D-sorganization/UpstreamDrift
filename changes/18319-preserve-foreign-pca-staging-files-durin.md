---
issue: 18319
summary: "Preserve foreign PCA staging files during interleaved publication failures"
---

## Staging Ownership Repair

Exclusively reserve the video staging path before invoking the writer. Track
staging paths only after successful exclusive creation, so a competing staging
MP4 or JSON remains untouched when this invocation fails. Published outputs
continue to roll back on either rename failure.

Synthetic TDD: both interleaving regressions failed before the repair. The
fixtures create the foreign MP4 during loading and the foreign JSON after
video writing, without threads, private captures, or real render assets.

Next step: independent exact-head acceptance review of PR #18417; this repair
session must not approve, arm, or merge it. Physical and morning-render
acceptance remain outstanding under #18319.

Validation: 117 focused PCA tests passed with normal package imports and the
exact Tools pin exported locally (no submodule commands). The required
`tests/unit/dbc`, `tests/unit/core`, and `tests/unit/utils` scope passed.
Repository-wide Ruff lint and format checks and touched-file mypy passed.
Design-manual governance verified its existing `inventory-partial` release
status. `python3 -m scripts.pre_pr` remains unavailable in this checkout.
