# Cartographer Suggestion Log

Improvement suggestions from Fleet Cartographer passes on UpstreamDrift's
codebase maps. Logged here per
[`fleet-cartographer.md`](https://github.com/D-sorganization/Repository_Management/blob/main/docs/fleet-cartographer.md)
rather than filed as individual issues, unless a suggestion is promoted
(high priority, single small PR cannot cover it, and it needs cross-repo
coordination).

## Suggestion Log

### 2026-10-11 — UpstreamDrift — `docs/codemap/` Referenced a Retired In-Tree Copy

**Current state**: `docs/codemap/README.md` and `docs/codemap/agents.md`
described `src/shared/python/codemap/` as a byte-identical in-tree copy of
the Tools canonical implementation, and gave a Codex/MCP fallback example
(`PYTHONPATH=src`, `python -m shared.python.codemap export --jsonl`) that
assumed that path existed. The directory was retired by
[#9406](https://github.com/D-sorganization/UpstreamDrift/issues/9406); the
CLI/watcher/MCP server now resolve only from the pinned Tools tree
(`vendor/ud-tools/`), as `CLAUDE.md` and `docs/agent_context/USAGE.md`
already correctly state.
**Suggested improvement**: Corrected both files in this pass to point at
`vendor/ud-tools/src` instead of the retired in-tree path.
**Rationale**: An agent following the stale fallback instructions would
`PYTHONPATH=src python -m shared.python.codemap...` against a module that
no longer exists, land on a misleading `ModuleNotFoundError`, and lose time
diagnosing a problem the map itself caused.
**Priority**: Medium
**Status**: Implemented (this pass)

### 2026-10-11 — UpstreamDrift — `codemap_tools.py` API-Resolution Fallback Looks Dead

**Current state**: `src/shared/python/ai/tools/codemap_tools.py` resolves
the codemap API via `_try_tools_api()` first and `_try_local_api()` as a
documented "in-tree shadow copy" fallback. Both functions execute the
identical `from shared.python.codemap import api as ...` import (there is
no second import path left after #9406 retired the in-tree copy), so
`_try_local_api()` can never return a different result than
`_try_tools_api()` already would have. The module docstring still describes
a two-path "canonical vs. in-tree shadow" resolution order that no longer
exists in the import graph.
**Suggested improvement**: Either delete `_try_local_api()` and the
`flavor="local"` branch, or point it at a genuinely distinct fallback
(e.g. a direct `vendor/ud-tools/src` path insertion) if a second resolution
path is still wanted. Update the module docstring to match whichever shape
is kept.
**Rationale**: Dead fallback branches that still read as live design in the
docstring mislead the next agent who touches this file into preserving
behavior that cannot occur in practice.
**Priority**: Low — not a behavior bug (the primary path still resolves
correctly), but worth a small follow-up PR by whoever next touches this
file rather than a cartographer-authored behavior change.
**Status**: Logged

### 2026-10-11 — UpstreamDrift — `PROJECT_MAP.md` Tile Count Is Stale Background, Not Wrong per Se

**Current state**: `docs/architecture/PROJECT_MAP.md` §1 lists "11 tiles
currently visible in the launcher" (dated 2026-06-10), while
`docs/agent_context/README.md` reports the generated launcher manifest at
58 records. The document already carries a banner disclaiming itself as
"historical... retained as background" in favor of
`docs/architecture/CAPABILITY_ATLAS.md`.
**Suggested improvement**: None actioned this pass — the existing banner
already redirects readers to the generated, current atlas. Left as a
backlog item in case a future pass wants to either regenerate the historical
inventory or trim §1 down to a pointer-only stub.
**Priority**: Low
**Status**: Logged

### 2026-12-06 — UpstreamDrift — Grip Subsystem Had No Navigation Map

**Current state**: The grip work under epic
[#15122](https://github.com/D-sorganization/UpstreamDrift/issues/15122)
(the top UpstreamDrift priority) spans `grip_spec/`, `grip_build/`,
`grip_contact/`, `model_appearance/` (`grip_*`, `hand_backends/`),
`motion_matching/grip_*`, `src/tools/grip_build_preview/` and the MuJoCo
`grip_*` adapters. None of it was listed in
`docs/agents/shared-infrastructure.md` or the agent-context catalog, so
agents had to rediscover where each layer lives.
**Suggested improvement**: This pass added a "Grip Modelling" section to
`docs/agents/shared-infrastructure/grip-modelling-gripspec-procedural-builder-contact-and-preview.md`.
A later pass could add a `grip` component and review relation to
`docs/agent_context/catalog.json` once GB-2 and GB-3 settle.
**Rationale**: The discovery workflow in AGENTS.md sends agents to
`shared-infrastructure.md` first. Without an entry there, the parallel grip
children are the most likely place for duplicate modules (see the next
entry).
**Priority**: High
**Status**: Map section Implemented; catalog component Logged

### 2026-12-06 — UpstreamDrift — Two Independent GB-2 Lead-Hand Curl Chains

**Current state**: Two modules implement the HRG-GB2 flat-hand
curl-to-contact chain for the lead fingers:

- `src/shared/python/grip_build/hand_chain.py`, used by
  `grip_build.builder.FlatHandCurlBuilder`, with receipt `BuildReceipt`;
- `src/shared/python/grip_contact/hand_chain.py` (#16296), which stands
  alone and uses receipt schema `hc-0.1.0`.

Each one keeps its own private copy of the Kapandji joint limits (MCP 90°,
PIP 100°, DIP 80°) and the 2/3 DIP/PIP default.
`model_appearance/hand_backends/` (`contact_solver`,
`procedural_finger_solve`) holds a third finger solver, on the visual side.
**Suggested improvement**: The owner of #15124 picks one canonical chain,
then either keeps the other as a thin adapter or retires it. The shared
joint-limit constants move into one module. Until that decision is recorded
on #15124, agents extending GB-3 and later should build on `grip_build/`,
the chain that `registry`, `full_builder` and the goldens use.
**Rationale**: Separate copies of the same anatomical limits and receipt
shapes will drift apart. The epic's acceptance criterion ("one versioned
GripSpec drives every grip consumer") assumes a single build path.
**Priority**: Medium (needs a source change in the grip lane, so it is not a
cartographer edit)
**Status**: Logged

### 2026-12-06 — UpstreamDrift — Re-Check of the 2026-10-11 Entries

`codemap_tools.py` still defines both `_try_tools_api()` (line 80) and
`_try_local_api()` (line 114), so that entry stays Logged. `PROJECT_MAP.md`
has not changed, so that entry also stays Logged.

### 2026-12-08 — UpstreamDrift — CodeMap Docs Drifted From the CLI

**Current state**: `docs/codemap/README.md` documented `codemap summary`
(no such command; the CLI and Rust binary expose `info`) and a
`codemap rebuild --rust` opt-in that no Python CLI flag implements.
`agents.md` invoked `export --jsonl` without its required path argument.
`integration.md` labelled the external-agent box "(gh CLI)" and pointed at
`chat_codemap_design.md`, which is not in the tree. The `Makefile` and
post-commit hook comments pointed at the nonexistent
`docs/codemap-integration.md`.
**Suggested improvement**: Implemented this pass — commands, flags,
diagram label and pointers corrected; the `vendor/ud-tools` submodule
prerequisite is now stated. A future pass could add a tiny CI assertion
that every `codemap <verb>` mentioned in `docs/codemap/` exists in
`codemap --help`.
**Rationale**: These pages are the first stop for agents wiring the MCP
server; a command that errors on first use costs a debugging detour.
**Priority**: Medium
**Status**: Implemented

### 2026-12-08 — UpstreamDrift — Re-Check of the 2026-10-11 CodeMap Entries

**Current state**: `codemap_tools.py` still defines both
`_try_tools_api()` and `_try_local_api()`, and both import the same
`shared.python.codemap.api`, so the "local" fallback is dead weight. The
module docstring that claimed a live in-tree shadow copy is stale; the fix
is deferred to `D-sorganization/Tools` because this file is a Tools-owned
child copy.
**Suggested improvement**: Unchanged — remove the duplicate resolver once
callers are audited. The source change is out of scope for a docs pass.
**Rationale**: Two resolvers over one import path imply a distinction that
no longer exists after #9406.
**Priority**: Low
**Status**: Logged (docstring fix deferred to D-sorganization/Tools; code unchanged)
