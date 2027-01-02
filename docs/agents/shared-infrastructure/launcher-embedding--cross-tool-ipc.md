### Launcher Embedding + Cross-Tool IPC

`src/shared/python/launcher_embed/`

- `EmbedCapabilities`, `EmbeddableTool` Protocol, registry.
- See [ADR-0013](../../adr/0013-launcher-composability.md) for design
  rationale and
  [`docs/development/embedding_a_tool.md`](../../development/embedding_a_tool.md)
  for the tool-author guide.

`src/shared/python/realtime/`

- File + WebSocket pub-sub behind one `subscribe`/`publish` facade.
- Channel registry in `channels.py` chooses transport per channel.
- See [`docs/development/realtime_ipc.md`](../../development/realtime_ipc.md).

`src/shared/python/upstream_drift_tools/ui/tools_sidebar/`

- **Sidekick (UnifiedToolsSidebar)**: The right-hand collapsible dock that provides Chat Assistant, Reporting/Summarization, and context-aware utilities.
- Exposes `create_tools_sidebar()` to act as the universal in-repo fallback.

`src/launchers/embedded_host.py`

- `EmbeddedHostWidget` — central QTabWidget + QDockWidget area for
  in-launcher tool hosting.

`src/launchers/launch_routing.py`

- `LaunchMode` enum + `resolve_launch_mode()` for per-tile routing
  (AUTO / NEW_WINDOW / TAB / DOCK / EXTERNAL).
