# CodeMap Indexer

The CodeMap indexer is a high-performance, tree-sitter based syntax indexer backed by SQLite FTS5.

The canonical implementation lives in [Tools](https://github.com/D-sorganization/Tools)
under `src/shared/python/codemap/`. The former UpstreamDrift child copy at
`src/shared/python/codemap/` was retired ([#9406](https://github.com/D-sorganization/UpstreamDrift/issues/9406));
the CLI, watcher and MCP server now resolve from the pinned Tools tree
(`vendor/ud-tools/`, see [`docs/agent_context/USAGE.md`](../agent_context/USAGE.md)
for the `PYTHONPATH` setup). This repo keeps a thin consumer-side adapter at
`src/shared/python/ai/tools/codemap_tools.py` that wires the canonical
six-function API into the in-app chat `ToolRegistry`. Bug fixes to the
indexer/api/parsers belong in Tools; downstream tests covering the
chat-tool wiring live here.

## Features

- **Fast Rebuilds**: Cold rebuilds use a `BLAKE3` hash cache to skip unmodified files.
- **In-App Integration**: Wired directly into `GasificationToolExecutor` and `UpstreamDrift` Chat backends.
- **Agent Integration**: Exposes an [MCP Server](agents.md) for external agents (Claude Code, Codex).
- **JSONL Export**: Allows exporting the full semantic index for batch ingestion.

## CLI Usage

```bash
# Rebuild the index
codemap rebuild

# Search for a symbol
codemap search "Solver"

# Find callers
codemap who-calls "calculate_entropy"

# Index statistics
codemap info

# Export the index as JSONL
codemap export
```

The canonical console-script entry points are `codemap` (CLI) and
`codemap-mcp` (MCP server). The equivalent module-form invocations are
`python -m codemap.cli ...` and `python -m codemap.mcp_server`.

The `vendor/ud-tools/` submodule is a gitlink and must be initialized
(`git submodule update --init vendor/ud-tools`) before the `PYTHONPATH`
form below resolves; otherwise the `codemap` / `codemap-mcp` console scripts
come from an installed `ud-tools` package on `PATH`.

## Optional Rust binary (`upstream-codemap`)

The Rust crate at `rust_core/upstream-codemap/` produces the same
`.codemap/index.db` schema and is a drop-in for the rebuild step. Build it
with `cargo build --release -p upstream-codemap`, then either invoke it
directly:

```bash
./target/release/upstream-codemap rebuild
./target/release/upstream-codemap search "Solver" -k 10
./target/release/upstream-codemap watch --debounce-ms 500
```

There is no `--rust` flag on the Python CLI; the Rust binary is a separate
executable and is opted into by invoking it directly (or by putting it on
`PATH` under a distinct name and calling it from your own wrapper).

On a clean checkout the cold rebuild walks the entire repo in ~30s vs the
Python implementation's minutes. Tracked under
[issue #5217](https://github.com/D-sorganization/UpstreamDrift/issues/5217).

See [Agent Integration](agents.md) for using this with AI tools.
