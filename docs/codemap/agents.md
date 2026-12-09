# Agent Integration (MCP)

The CodeMap index is exposed to external coding agents via the Model Context Protocol (MCP).
This allows agents like Claude Code or Codex to query the SQLite FTS5 index directly, bypassing standard file-system searching, resulting in significantly faster workspace navigation.

## Usage with Claude Code (FastMCP)

To expose the MCP server to Claude, you can configure it via `~/.mcp.json` or through the Claude Desktop configuration:

The repo ships a `.mcp.json` at the root that Claude Code auto-discovers; it
invokes the `codemap-mcp` console-script entry point (which resolves to
`codemap.mcp_server:main`):

```json
{
  "mcpServers": {
    "codemap": {
      "command": "codemap-mcp",
      "args": [],
      "env": {
        "CODEMAP_REPO_ROOT": "${workspaceFolder}"
      }
    }
  }
}
```

If `codemap-mcp` is not on `PATH`, the equivalent module-form invocation
resolves the implementation from the pinned Tools tree (the former in-tree
copy under `src/shared/python/codemap/` was retired in
[#9406](https://github.com/D-sorganization/UpstreamDrift/issues/9406)):

```json
{
  "mcpServers": {
    "CodeMap": {
      "command": "python",
      "args": ["-m", "shared.python.codemap.mcp_server"],
      "env": {
        "PYTHONPATH": "vendor/ud-tools/src"
      }
    }
  }
}
```

## Usage with Codex / AI Tools

For AI platforms supporting JSONL ingestion, you can perform a full export of the codebase index:

```bash
# Initialize the submodule once, then export. `--jsonl` takes a path, so the
# default (`.codemap/exports/code_map.jsonl.gz`) is used when it is omitted.
git submodule update --init vendor/ud-tools
PYTHONPATH=vendor/ud-tools/src python -m shared.python.codemap.cli export
```

This generates `.codemap/exports/code_map.jsonl.gz`, which includes all indexed functions, classes, and docstrings. Pass `--jsonl <path>` to write elsewhere.

```toml
# Example ~/.codex/config.toml
[workspace]
index_path = ".codemap/exports/code_map.jsonl.gz"
```
