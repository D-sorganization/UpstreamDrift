### Sidekick (AI Chat / Agentic Assistant)

Sidekick is the cross-shell AI chat surface. Two host implementations
consume one shared design-token contract:

- **React/Tauri shell:** [`ui/src/pages/Chat.tsx`](../../../ui/src/pages/Chat.tsx)
  routes at `/chat`; the panel itself is
  [`ui/src/components/ui/ChatPanel.tsx`](../../../ui/src/components/ui/ChatPanel.tsx)
  and binds its surface palette to `var(--sidekick-color-*)` /
  `var(--sidekick-space-*)` CSS variables (declared in
  [`ui/src/index.css`](../../../ui/src/index.css)).
- **PyQt launcher panel:**
  [`src/shared/python/ai/gui/assistant_panel.py`](../../../src/shared/python/ai/gui/assistant_panel.py)
  (`AIAssistantPanel`, window title "Sidekick"). The launcher
  embeds it both as a splitter pane
  (`src/launchers/launcher_ui_setup.py`) and as a registered
  [embeddable tool](launcher-embedding--cross-tool-ipc.md#launcher-embedding--cross-tool-ipc) so users can
  open it via right-click → "Launch in Tab" / "Launch in Dock".

Shared infrastructure:

- **Design tokens:**
  [`src/shared/python/theme/sidekick_tokens.py`](../../../src/shared/python/theme/sidekick_tokens.py)
  maps active launcher theme colors onto canonical `sidekick.color.*` /
  `sidekick.space.*` / `sidekick.radius.*` / `sidekick.font.*` keys. The
  TypeScript mirror is
  [`ui/src/api/themeClient.ts`](../../../ui/src/api/themeClient.ts); both maps are
  pinned in lock-step by
  [`tests/unit/theme/test_sidekick_parity.py`](../../../tests/unit/theme/test_sidekick_parity.py).
- **Embeddable adapter:**
  [`src/tools/sidekick/_embed_adapter.py`](../../../src/tools/sidekick/_embed_adapter.py).
  Self-registers via
  [`src/launchers/embedded_tool_bootstrap.py`](../../../src/launchers/embedded_tool_bootstrap.py)
  and exposes the tile through
  [`src/config/models.yaml`](../../../src/config/models.yaml).
- **Chat context bridge:**
  [`src/shared/python/ai/chat_context.py`](../../../src/shared/python/ai/chat_context.py)
  — thread-safe ring buffer (`record_event`, `get_chat_context`) with
  redaction of `password` / `token` / `secret` / `api_key` / `/home/` /
  `C:\` patterns and a 4 KB dump cap. The WebSocket handler in
  [`src/api/routes/chat_ws.py`](../../../src/api/routes/chat_ws.py) injects the
  payload as a `system` message when populated; gate with
  `UPSTREAMDRIFT_SIDEKICK_CONTEXT=0` to disable.
- **Agentic tools:** new analytical surfaces register through the existing
  AI tool registry. The current cross-engine example is
  [`src/shared/python/ai/tools/sidekick_analytics.py`](../../../src/shared/python/ai/tools/sidekick_analytics.py)
  (`summarize_simulation_run`). The system prompt in
  [`src/shared/python/ai/system_prompts.py`](../../../src/shared/python/ai/system_prompts.py)
  advertises registered tools to the assistant.
- **Agent action layer (epic [#5967](https://github.com/D-sorganization/UpstreamDrift/issues/5967), ADR-0017):**
  [`src/shared/python/sidekick/agent/`](../../../src/shared/python/sidekick/agent)
  — the single audited choke-point for every agentic action. New
  Sidekick actions register through `SidekickActionService`; the
  planner translates LLM tool calls into validated `PlannedStep`s; an
  access policy gates writes and destructive actions; an audit sink
  records every call. Host integrations (launcher, Pose Studio, ...)
  implement `HostActionPort` — sidekick never imports them. See
  [`docs/sidekick/agent.md`](../../sidekick/agent.md) for the worked
  example of adding a new action.

When extending Sidekick — adding a tool the assistant can call,
extending the chat context bridge, or restyling the panel — reuse these
surfaces rather than forking new color/spacing constants or new event
buses. For anything the assistant should _do_ (not just compute),
register a new `ActionDescriptor` via `SidekickActionService` rather
than wiring a one-off `ai.tools.*` module.

**If you need a standalone Sidekick app, use `sidekick.standalone.*`; do not
write a new shell.** The standalone package
([`vendor/ud-tools/src/shared/python/sidekick/standalone/`](../../../vendor/ud-tools/src/shared/python/sidekick/standalone))
provides:

- `sidekick.standalone.runner` — headless `sidekick run --calculator <name>`
  dispatcher (no GUI or display required).
- `sidekick.standalone.preferences` — typed preference surface backed by an
  injectable `SessionStore`.
- `sidekick.standalone.onboarding` — first-run sentinel + 3-step state machine.
- `sidekick.standalone.session_store` — `InMemorySessionStore` (tests) and
  `FileSessionStore` (production).

These modules are canonically owned by Tools. Never recreate or edit them under
`src/shared/python/sidekick/`; make changes in Tools, merge them, and repin the
exact `vendor/ud-tools` gitlink. UpstreamDrift-only Sidekick extensions must be
classified in
[`scripts/config/shared_python_ownership_exceptions.yaml`](../../../scripts/config/shared_python_ownership_exceptions.yaml);
startup exposes only those exact module names and fails closed on unclassified,
unresolved, or newly conflicting files.

See [`docs/sidekick/standalone.md`](../../sidekick/standalone.md) for the user-
facing guide and [ADR-0018](../../adr/0018-standalone-sidekick.md) for design
rationale (issues #5984, #5985, #5986, #5987).
