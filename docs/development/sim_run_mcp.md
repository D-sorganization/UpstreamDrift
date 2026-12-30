# Simulation Run MCP Adapter (Headless Engine Service)

Child task of Epic [#14085](https://github.com/D-sorganization/UpstreamDrift/issues/14085) (Refs [#14092](https://github.com/D-sorganization/UpstreamDrift/issues/14092)).

## Overview

The `src.sim_run.mcp` module provides a thin **stdio Model Context Protocol (MCP)** server (FastMCP
transport via `src.sim_run.mcp_fastmcp`) for local agents (Grok Bot, Claude Desktop, Antigravity) to query physics simulation engines, execute runs, poll results, and inspect artifacts.

- **No network sockets**: Communicates strictly over stdio; zero listeners bound (ADR-0007).
- **Service boundary enforcement**: Auth tokens and Private Mode restrictions enforced at service boundary.
- **Durable isolated execution**: Isolated worker subprocesses via `SimulationWorkerPool` and durable records via `SimulationRunStore`.

## Tool Surface

1. `describe_engines`: Lists registered engines, capabilities, and JSON Schema definitions for `RunRequest`.
2. `submit_run`: Validates schema, executes solver in isolated subprocess, validates numerical integrity, and returns record.
3. `get_run`: Retrieves durable record, status, timestamps, and result envelope by `run_id`.
4. `fetch_artifact`: Safely reads simulation artifacts with strict path traversal defenses.
5. `run_counterfactual_ztcf_golden` / `run_golf_simulator_golden_shot` (Refs #15021): pinned golden
   cases routed through :mod:`src.sim_run.agent_capabilities`, with v1 capability run records,
   qualification banners, and 64 KiB inline payload limits (larger results spill to artifacts).
   REST mirrors the same handlers under `/tools/agent-sim-run/`.
6. `native_export_describe` / `native_export_validate` (Refs #15150): the native viewer
   exporter's request schema derived from its parser (groups, maturity, defaults) and a
   request check returning the equivalent command line; REST
   `/tools/agent-sim-run/native-export/{describe,validate}` requires a Bearer token in
   remote mode.
7. `native_export_run` / `native_export_status` (Refs #15150): queue a validated export and
   return a job id at once; status is queued, running, succeeded with the clip manifest or
   failed with the error. REST `/tools/agent-sim-run/native-export/{run,status}`.
8. `kinetic_match` (Refs #15150 D10): the command line's `run_kinetic_match` for a saved
   bundle, `{bundle, out, shaft_source?}` below the allowed roots, run synchronously. REST
   `/tools/agent-sim-run/kinetic-match` (Bearer token in remote mode).
   A failed allocation returns the run's receipt, with `failed_frames`, as `error.receipt`
   beside `error.message`; non-finite numbers in it are null (Refs #17121).
9. `predict_intervention` (Refs #17189): an experimental prediction receipt for a declared
   equipment change, `{plant, intervention, estimate?, noise_model?, samples?, seed?,
population?, club?, flight_model?}`, run synchronously with at most 5000 `samples`.
   `noise_model` is `{shots_baseline, shots_intervention, repeatability_sd}` and adds
   predictive intervals. Only the `manufactured` plant is simulated in a request; another
   plant returns its `blocked` receipt while a prerequisite is open and is otherwise
   refused in favour of `ud-sim predict run`. A `blocked` receipt (reasons, no numbers) is
   a succeeded run; invalid input or a broken server file is a failed run, the latter
   without detail. Over MCP, a succeeded run also carries `prediction.status` and
   `prediction.blockers` outside `delivery`, also when the receipt is delivered as an
   artifact; `prediction.blockers_truncated` says when that copy was shortened. REST `POST /api/prediction/receipts` takes the same document (invalid
   input is 422, a broken server file 500).

The paired-study commands `ud-sim predict study plan-status`, `plan-sign`, `seal` and
`score` (Refs #17187) are command line only, with no MCP tool or REST route: they are
owner-run, file-based and long-running operations, and signing must never be reachable
remotely. See the
[paired study runbook](../prediction_validation/paired_study_runbook.md).

## Host Configuration

From the checkout root, the [`.mcp.json`](../../.mcp.json) entry runs
`python -m src.sim_run.mcp` using the Python environment on the host's PATH.
That environment needs the project dependencies and MCP SDK. Install them with
`python -m pip install -e ".[sim-mcp]"` if needed. The checkout launch does
not require the installed `ud-sim-mcp` console script. Hosts running outside
the checkout can use that script after installation.

```json
{
  "mcpServers": {
    "ud-sim-mcp": {
      "command": "python",
      "args": ["-m", "src.sim_run.mcp"],
      "env": {
        "UPSTREAMDRIFT_PRIVATE_MODE": "0",
        "UPSTREAMDRIFT_AGENT_API_TOKEN": "optional-token"
      }
    }
  }
}
```

Legacy `UD_PRIVATE_MODE` and `UD_SIM_AUTH_TOKEN` remain accepted aliases.

Regenerate the committed capability inventory with
`python3 -m scripts.generate_sim_run_mcp_inventory` (see
[`sim_run_mcp_capability_inventory.md`](sim_run_mcp_capability_inventory.md)).

## Security Model & Boundary Gates

- **Private Mode**: When `UPSTREAMDRIFT_PRIVATE_MODE=1` (or legacy `UD_PRIVATE_MODE=1`) is active, calling `submit_run` raises `PermissionError("Private Mode active: simulation execution denied")` (code `-32000`).
- **Traversal Guard**: Artifact requests with `..` or absolute paths are rejected with `ValueError`.
