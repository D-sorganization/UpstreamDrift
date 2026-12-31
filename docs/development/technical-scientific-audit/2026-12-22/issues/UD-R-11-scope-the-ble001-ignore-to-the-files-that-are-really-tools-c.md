# UD-R-11: Scope the `BLE001` Ignore to the Files That Are Really Tools Child Copies

| Field                    | Value                                                                       |
| ------------------------ | --------------------------------------------------------------------------- |
| Audit ID                 | `UD-R-11`                                                                   |
| Severity                 | Medium                                                                      |
| Category                 | docs-vs-code                                                                |
| Auditor Confidence       | Confirmed-Reproduced                                                        |
| Independent Verification | Not independently re-verified                                               |
| Domain                   | [UD-R](../domains/UD-R.md) — Findings Still Open From the 2026-10-16 Review |
| Suggested Issue Template | Bug                                                                         |
| Suggested Labels         | `bug`, `needs-triage`                                                       |
| Size                     | M                                                                           |
| Suggested Assignee       | Low-level agent                                                             |
| Wave                     | 2                                                                           |
| Depends On               | None                                                                        |
| Related                  | None                                                                        |
| Shares Files With        | `UD-G-12`, `UD-P-05`, `UD-R-10`, `UD-R-15`                                  |
| Owner Decision Needed    | No                                                                          |
| Prior Coverage           | F-UD-005 (High) — **still present** (63 → 60 sites)                         |
| Baseline Commit          | `06eb3654b6e3`                                                              |

## Locations

- `pyproject.toml` (lines 624-630)
- `scripts/config/error_handling_baseline.json`
- `src/shared/python/ai/adapters/cline_adapter.py`
- `src/shared/python/ai/adapters/ollama_adapter.py`
- `src/shared/python/ai/mcp/pool.py`
- `src/shared/python/ai/tools/agent_control.py`
- `src/shared/python/config/model_variant_grouping.py`
- `src/shared/python/config/tools_vendor_authority.py`
- `src/shared/python/estimation/dime_dynamics_window.py`
- `src/shared/python/golf_simulator/adapters/gspro/codec.py`
- `src/shared/python/golf_simulator/adapters/gspro/transport.py`
- `src/shared/python/golf_simulator/journal.py`
- `src/shared/python/golf_simulator/logging_redaction.py`
- `src/shared/python/golf_simulator/remote_bridge.py`
- `src/shared/python/golf_simulator/replay.py`
- `src/shared/python/humanoid_character_builder/__main__.py`
- `src/shared/python/import_aliases.py`
- `src/shared/python/model_generation/converters/mjcf_converter.py`
- `src/shared/python/model_generation/converters/urdf_parser.py`
- `src/shared/python/motion_matching/address_position_audit.py`
- `src/shared/python/motion_matching/c3d_privacy_metadata_schema.py`
- `src/shared/python/motion_matching/contact_identification.py`
- `src/shared/python/motion_matching/ledger.py`
- `src/shared/python/motion_matching/matching_strategy.py`
- `src/shared/python/motion_matching/native_release_gate.py`
- `src/shared/python/motion_matching/parity_report.py`
- `src/shared/python/motion_matching/pinocchio_g2_g3.py`
- `src/shared/python/motion_matching/solver_status.py`
- `src/shared/python/motion_matching/tour_capture_contract.py`
- `src/shared/python/motion_matching/viewer_lifecycle.py`
- `src/shared/python/motion_pipeline/matching/inverse_dyn_pinocchio.py`
- `src/shared/python/neural_motion/audit.py`
- `src/shared/python/neural_motion/inference/orchestration.py`
- `src/shared/python/neural_motion/turnover/reproduce.py`
- `src/shared/python/physics/impact_interval_handoff.py`
- `src/shared/python/plot_style/registry.py`
- `src/shared/python/reporting/generator.py`
- `src/shared/python/sidekick/latex_renderer.py`
- `src/shared/python/sidekick/tests/process_calculators/test_multi_param_analysis.py`
- `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py`
- `src/shared/python/sidekick/ui/tools_sidebar/visibility_persistence.py`
- `src/shared/python/tour_baselines/discovery.py`
- `src/shared/python/ui/preferences_dialog.py`
- `src/shared/python/ui/units.py`
- `src/shared/python/workspace/results_workspace.py`

## Problem

`BLE001` (blind `except Exception`) is switched off for the whole `src/shared/python/**` tree because, the
comment says, "all of src/shared/python/ is a Tools-owned child copy tree". It is not: of 3,123 Python files
under that tree only 592 have a same-path file in Tools. The exemption covers 2,531 UpstreamDrift-owned
files, including the physics, motion-matching and estimation packages.

## Evidence

`pyproject.toml:624-630`:

```
# Deferred: all of src/shared/python/ is a Tools-owned child copy tree
# (mirrored 1:1 from D-sorganization/Tools; see
# tests/unit/repo_hygiene/test_tools_child_copy_contract.py) -- this repo
# must not edit it directly. BLE001 grandfathering for its bare
# except-Exception sites has to land in Tools first, then flow here via
# a vendor/ud-tools pin bump. Issue #8813.
"src/shared/python/**" = ["BLE001"]
```

Measured: `ruff check --isolated --no-cache --select BLE001 --output-format concise src/shared/python` → 60
sites in 43 files. Split by whether `<checkouts>/Tools/src/shared/python/<same path>` exists (Tools HEAD
`fe44f27a`): **43 sites in 31 UpstreamDrift-owned files**, 17 sites in 12 Tools-counterpart files.

UpstreamDrift-owned (sites): `motion_pipeline/matching/inverse_dyn_pinocchio.py` (3);
`config/tools_vendor_authority.py`, `estimation/dime_dynamics_window.py`, `golf_simulator/replay.py`,
`humanoid_character_builder/__main__.py`, `motion_matching/c3d_privacy_metadata_schema.py`,
`motion_matching/ledger.py`, `motion_matching/matching_strategy.py`, `motion_matching/parity_report.py`,
`neural_motion/turnover/reproduce.py`, `ui/units.py` (2 each); `config/model_variant_grouping.py`,
`golf_simulator/adapters/gspro/codec.py`, `golf_simulator/adapters/gspro/transport.py`,
`golf_simulator/journal.py`, `golf_simulator/logging_redaction.py`, `golf_simulator/remote_bridge.py`,
`motion_matching/address_position_audit.py`, `motion_matching/contact_identification.py`,
`motion_matching/native_release_gate.py`, `motion_matching/pinocchio_g2_g3.py`,
`motion_matching/solver_status.py`, `motion_matching/tour_capture_contract.py`,
`motion_matching/viewer_lifecycle.py`, `neural_motion/audit.py`, `neural_motion/inference/orchestration.py`,
`physics/impact_interval_handoff.py`, `plot_style/registry.py`, `tour_baselines/discovery.py`,
`ui/preferences_dialog.py`, `workspace/results_workspace.py` (1 each).

Tools-counterpart (sites): `ai/mcp/pool.py` (5), `ai/tools/agent_control.py` (2), `ai/adapters/cline_adapter.py`,
`ai/adapters/ollama_adapter.py`, `import_aliases.py`, `model_generation/converters/mjcf_converter.py`,
`model_generation/converters/urdf_parser.py`, `reporting/generator.py`, `sidekick/latex_renderer.py`,
`sidekick/tests/process_calculators/test_multi_param_analysis.py`, `sidekick/ui/tools_sidebar/os_terminal.py`,
`sidekick/ui/tools_sidebar/visibility_persistence.py` (1 each).

## Why It Is Wrong

The stated reason for the exemption is false for 81 % of the files it covers, so the rule `CLAUDE.md` lists
as enforced cannot fire on a new blind `except` in UpstreamDrift's own numerical code.

## Impact

A new `except Exception:` that turns a solver failure into a default value in, say,
`src/shared/python/physics/` passes lint.

## Fix Specification

1. In `pyproject.toml`, delete the line `"src/shared/python/**" = ["BLE001"]` and replace the comment with an
   accurate one ("only the files listed below are Tools child copies with grandfathered sites").
2. Add one per-file-ignore entry for each of the 12 Tools-counterpart files listed above
   (`"src/shared/python/ai/mcp/pool.py" = ["BLE001"]`, …). Regenerate the list at implementation time against
   the **pinned** Tools tree (`vendor/ud-tools`), not Tools HEAD.
3. For the 31 UpstreamDrift-owned files: read each site. Where the handler can name the exceptions, narrow it
   (or use `core.process_safety.narrow_catch`). Where a broad catch is intended (top-level CLI guard, plugin
   boundary), add `# noqa: BLE001 - <reason>`. Do not add a bare `# noqa: BLE001`.
4. Update `noqa_BLE001` in `scripts/config/error_handling_baseline.json` to the new measured count in the same
   PR (it will rise by the number of justified `noqa` comments added; this is the one-time true-up — record
   the before/after numbers in the PR body).
5. `ruff check .` must be clean with the tree-wide ignore removed.

## Tests to Add

`tests/unit/repo_hygiene/test_ble001_scope.py`: parse `pyproject.toml`; assert no `per-file-ignores` key that
contains `**` maps to `BLE001`; assert every single-file key under `src/shared/python/` that ignores `BLE001`
has a counterpart in the pinned Tools tree (skip when the submodule is not initialised).

## Acceptance Criteria

- [ ] `grep -n '"src/shared/python/\*\*" = \["BLE001"\]' pyproject.toml` returns nothing.
- [ ] `ruff check src/shared/python --select BLE001` (project config) reports 0.
- [ ] The new hygiene test passes.

## Size and Dependencies

M (43 sites to read). Split by package if it exceeds ~500 lines: `motion_matching` (13 sites) first.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
