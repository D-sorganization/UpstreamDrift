---
issue: 3125
summary: "Trim AGENTS.md to the 3,000-word fleet budget under Repository_Management#3125 Lever 4, moving detail to docs pages."
dl_state: "in_review"
next_step: "Independent review of the trimmed AGENTS.md, then merge."
branch: "qwen/ud-agents-md-4k-trim"
---

Issue field cites the cross-repository epic `Repository_Management#3125`
(Day-2 plan Lever 4 / WP-3); no UpstreamDrift issue exists for this trim and
the fleet hard stop forbids filing one.

AGENTS.md head reduced from ~2,870 to 709 unmanaged words (total 2,997,
budget 3,000 ≈ 4,000 tokens); all 22 fleet-managed blocks kept byte-identical
and moved behind a dedicated heading so the `AgentsMdLoader` 8,192-char
prompt window now carries repo guidance instead of synced boilerplate.
Duplicated CLAUDE.md/fleet-block prose and the broken `<host>`/vendor-path
corruptions were deleted outright; unique lessons migrated to
`docs/development/agents.md`. Adds the explicit "Local Quality Gate Before
Every Push" section and the size-budget test
`tests/unit/repo_hygiene/test_agents_md_size.py`.
