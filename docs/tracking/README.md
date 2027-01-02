# Capability Tracking

This directory holds the UpstreamDrift capability registry, the single
maintained view of every user-facing capability across the four product
surfaces: REST API, MCP tools, the PyQt6 desktop launcher, and the React web
app. It is part of epic [#18332](https://github.com/D-sorganization/UpstreamDrift/issues/18332).

## Registry Layout

- One input-only YAML file per area at `docs/tracking/capabilities/<area>.yaml`.
- Areas: `capture`, `matching`, `engines`, `kinetics`, `render`, `report`,
  `flight`, `platform`.
- GitHub Issues carry `cap:<id>` labels; a GitHub Project is a one-way view of
  the registry. There is no database and no bidirectional sync.

## Row Contract

One row per **user outcome**, not per file or route. The machine-readable
schema is `schemas/capability-registry-v1.json`; the validator is
`scripts/check_capability_registry.py`.

| Key | Contract |
| --- | --- |
| `id` | Unique across the registry; `CAP-<area>-NNN`, prefix matches the file area. |
| `outcome` | Non-empty user outcome sentence. |
| `area` | Must equal the file's area. |
| `owner` | Accountable owner, or `unassigned`. |
| `tier` | `unset`, `tier-1`, `tier-2` or `tier-3`; the owner sets `tier-1`. |
| `milestone` | `unset`, `M0`, `M1`, `M2`, `M3` or `M4`. |
| `surfaces` | Exactly `api` (`"METHOD /path"`), `mcp` (tool name), `pyqt` (launcher entry or widget id), `react` (router path). Lists may be empty. |
| `tests` | Test node ids that exercise the outcome through a surface. |
| `science_refs` | Documents or citations that define the expected result. |
| `waivers` | Owner-approved waiver issue numbers for a surface that is not applicable. |
| `issues` | Related GitHub issue numbers. |

Files also carry an `internal` list of `{surface, entry, reason}` entries for
discovered entry points that are deliberately not mapped to a user outcome.
Every internal entry must state a reason and must not duplicate a mapped
entry.

## No Status Field

There is deliberately no `status` key. Humans declare intent and mappings; CI
computes status, commit SHA, date and parity. The computed status ladder is
`absent`, `declared`, `wired` (runtime introspection: mounted OpenAPI, MCP
tool list, launching launcher entry, React router), `verified` (a test through
that surface with a golden result, recorded engine, not skipped, mocked or a
fallback) and `released`; a surface that cannot be introspected in CI is
reported as `unverifiable-in-CI`, never as present.

## Runtime Inventory

The non-gating four-surface inventory lists every entry point discovered by
runtime introspection and the entries not yet mapped in the registry:

```bash
python3 -m scripts.capability_registry.inventory --out-dir DIR
```

It writes `capability_inventory.json` and `capability_inventory.md`, each
carrying the commit SHA and the run date. Probes read the mounted FastAPI
OpenAPI schema, the `ud-sim-mcp` runtime tool list, the launcher manifest tile
ids and the React `KNOWN_APP_ROUTES` table. An entry is unmapped when the
registry neither maps it to a capability row nor marks it internal. A surface
that cannot be introspected in the current environment is reported as
`unverifiable-in-CI` with zero entries, never as present. Unmapped entries
never fail the command. Pass `--fail-on-missing-surface` to exit 1, after
still writing both reports, when any surface is `unverifiable-in-CI` or was
introspected with zero entries. `.github/workflows/api-parity-matrix-artifact.yml`
runs the command with that flag on pushes to `main`: a missing surface fails
the report step visibly, while `continue-on-error: true` keeps the workflow
non-gating, publishes the summary and uploads both files inside the
`api-parity-matrix` artifact.

## Validation

Run the validator locally with:

```bash
python3 scripts/check_capability_registry.py
```

CI runs the same command in the `repo-structure-gates` job of
`.github/workflows/ci-standard.yml`. A malformed row, a duplicate id, an
unknown surface, a `status` key or an internal entry without a reason fails
the check.

Example row:

```yaml
capabilities:
  - id: CAP-capture-001
    outcome: "Compare two swings"
    area: capture
    owner: unassigned
    tier: unset
    milestone: unset
    surfaces:
      api: ["GET /api/v1/swings/compare"]
      mcp: ["compare_swings"]
      pyqt: ["capture.comparison"]
      react: ["/capture/compare"]
    tests: []
    science_refs: []
    waivers: []
    issues: []
internal:
  - surface: api
    entry: "GET /api/v1/health"
    reason: "Operational health probe with no user-facing outcome"
```
