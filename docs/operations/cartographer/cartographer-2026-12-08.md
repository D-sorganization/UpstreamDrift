# Cartographer Report — UpstreamDrift — 2026-12-08

**Role**: The Silent Cartographer (scheduled pass; cartography pause lifted)
**Scope**: UpstreamDrift only, in a clean worktree from `origin/main`
(`fbcbc72`). No sibling checkouts, so the fleet-wide inventory script was
not run.
**Focus**: CodeMap documentation refresh (`docs/codemap/`) plus catalog
freshness.

## What Was Checked

1. **`docs/agent_context/` catalog freshness.** All 222 source, documentation,
   test and entrypoint paths for the 15 catalog components exist (0 missing).
   The SHA-256 of every review input in `reviews.json` (66 inputs across 6
   relations) matches the working tree (0 mismatches), so no review is stale.
2. **`docs/architecture/C4.md` contract.** `scripts/architecture_map_contract.py`
   gives PASS (1 context, 1 container, 9 features, 3 changelog rows).
3. **Docs governance gates.** `check_docs_governance`, `check_doc_catalog`,
   `check_doc_size_budget` and `check_agent_docs_consistency` all pass;
   `python -m scripts.check_design_manual_governance` passes (70 QMD sources,
   6 registered calculations). The title-case check is diff-scoped in CI.
4. **CodeMap CLI/doc parity.** Compared every command in `docs/codemap/`
   against the installed `codemap` CLI and the Rust crate in
   `rust_core/upstream-codemap/`.

## Findings and Actions

The CodeMap pages had drifted from the implementation since the in-tree
indexer copy was retired (#9406). Corrected in this PR, docs only:

- **`docs/codemap/README.md`**: `codemap summary` does not exist — it is
  `codemap info` (both the Python and Rust binaries expose `info`). Also
  removed the `codemap rebuild --rust` opt-in: no Python CLI flag delegates
  to the Rust binary; the crate is a separate executable. Added the
  `git submodule update --init vendor/ud-tools` prerequisite for the
  `PYTHONPATH` form.
- **`docs/codemap/agents.md`**: `export --jsonl` takes a path argument, so
  the bare form errored; corrected to `export` (default output
  `.codemap/exports/code_map.jsonl.gz`) and documented `--jsonl <path>`.
- **`docs/codemap/integration.md`**: the architecture diagram labelled the
  external-agent box "(gh CLI)" while the line below correctly said Claude
  Code / Codex. Also replaced the dangling `chat_codemap_design.md` pointer
  (not present in the tree) with the tracker issue.
- **`Makefile` / `scripts/hooks/post-commit-codemap.sh`**: comments pointed
  at the nonexistent `docs/codemap-integration.md`; corrected to
  `docs/codemap/integration.md`. No behaviour change.
- **`src/shared/python/ai/tools/codemap_tools.py`**: module docstring claimed
  UpstreamDrift still carried a byte-identical in-tree copy of the canonical
  API, which #9406 retired. That file is a Tools-owned child copy, so the
  docstring correction was deferred to `D-sorganization/Tools` and is not
  part of this PR's diff.

The `_try_local_api()` / `_try_tools_api()` duplication itself is unchanged
and remains a Logged suggestion, because removing it is a source change.

## Environment Note

`vendor/ud-tools` is an uninitialized gitlink in this checkout, so importing
`src` raises the #9733 guard until
`git submodule update --init vendor/ud-tools` is run. This is pre-existing
and is why the CodeMap README now states the prerequisite explicitly.

## Not Done This Pass

- No removal of the duplicate API resolver in `codemap_tools.py` (Logged).
- No fleet-wide inventory (needs sibling checkouts).
- No `src/` behaviour changes.

Full detail: [`cartographer-suggestions.md`](../cartographer-suggestions.md).
