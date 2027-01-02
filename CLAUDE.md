# CLAUDE.md — UpstreamDrift

@AGENTS.md

<!-- Claude Code reads CLAUDE.md; the line above imports AGENTS.md, the single source of agent guidance. Edit AGENTS.md (or its fleet-rules sources), not this file. -->

`CLAUDE.md` is the authoritative contributor and agent policy file.

> PRs target `main`. Use focused topic branches such as `fix/...`, `feat/...`, `chore/...`, or `claude/...`.

## Engineering Design Manual Authority

`manuals/upstreamdrift` QMD is the only editable engineering design-manual
source. Generated LaTeX, PDF, DOCX, and HTML are non-editable artifacts. Read
`scripts/config/design_manual_governance.json`, update the calculation registry/SPEC/
handoff when their governed pathways change, and run
`python3 -m scripts.check_design_manual_governance`. A successful render is not
scientific, semantic, visual, accessibility, or publication approval.

> **Before writing new code, read [`AGENTS.md`](AGENTS.md)** — it lists the
> shared infrastructure (FK, reference poses, mocap loaders, theme,
> rendering helpers) you should reuse instead of reinventing.

## ⚠️ Multi-agent coordination — read before opening any PR

This repo is part of the D-sorganization fleet. Multiple agents
(`claude`, `codex`, `jules`, `local`, `gaai`, `maxwell-daemon`) and the
repo owner all touch this codebase. **Coordination is mandatory** to
avoid the kind of duplicate-work collisions that have happened in the
past.

The full protocol lives in
[`Repository_Management/docs/agent-lease-protocol.md`](https://github.com/D-sorganization/Repository_Management/blob/main/docs/agent-lease-protocol.md)
and
[`Repository_Management/docs/agent-coordination-strategy.md`](https://github.com/D-sorganization/Repository_Management/blob/main/docs/agent-coordination-strategy.md).
Short version:

1. **Before starting work on an issue**, run from a clone of `Repository_Management`:

   ```bash
   python -m scripts.check_agent_claim --repo UpstreamDrift --issue <N>
   ```

   If the result is `{"held": true, ...}` and the agent is not you, **pick a different issue.**

2. **If the issue is free**, post a lease before creating a branch:

   ```bash
   python -m scripts.post_agent_lease \
       --agent claude \
       --session <session-id> \
       --repo UpstreamDrift \
       --issue <N>
   ```

   This adds a `claim:claude` label and posts a `<!-- agent-lease v1 -->`
   comment. Default TTL is 2 h; an open `Fixes #N` PR implicitly extends
   it to 24 h.

3. **Do not modify or delete lease comments left by other agents.**

4. **Priority order** (see `Repository_Management/shared_scripts/agent_identity.py`):
   `user > maxwell-daemon > claude > codex > jules > local > gaai`. The
   Fleet agent identity policy defines the order; duplicate PR handling is
   managed by the Repository_Management tooling.

5. **The `Agent-Lease-Reaper` runs every 30 minutes from `Repository_Management`** and sweeps stale claims fleet-wide. Manual release via a `<!-- agent-lease v1 release -->` comment is welcome but not required.

6. **Fail-open** — if the claim/lease scripts error, proceed but accept the risk of duplication. Coordination is best-effort, not a hard gate.

## What This Is

A unified platform for golf swing analysis across multiple physics engines and
biomechanical modeling approaches.
Optional Rust extensions built via Maturin for performance-critical paths.

## Key Directories

- `src/` — core library: physics wrappers, URDF loaders, simulation runner
- `src/shared/python/pose_interchange/` — engine-agnostic canonical pose + per-engine adapters / services
- `src/shared/python/launcher_embed/` — embeddable-tool contract + registry (see [ADR-0013](docs/adr/0013-launcher-composability.md))
- `src/shared/python/realtime/` — file + WebSocket pub-sub IPC
- `src/launchers/embedded_host.py` — in-launcher tool host (tabs + docks)
- `src/tools/pose_studio/` — interactive cross-engine pose editor (launcher tile: `pose_studio`)
- `src/shared/python/model_appearance/body_meshes.py` — engine-neutral body meshes, the one shared appearance and anthropometry spec every engine emitter translates (see [Model Appearance → Body meshes](docs/agents/shared-infrastructure/model-appearance-engine-agnostic-visuals.md#model-appearance-engine-agnostic-visuals))
- `tests/` — pytest suite (unit, integration, live simulation)
- `scripts/` — CI helpers including `check_file_size_budget.py`
- `scripts/config/file_size_budget.json` — per-file size exceptions
- `scripts/config/module_size_budget_baseline.json` — modules exceeding default size limits
- `rust_core/` — optional Rust features built with Maturin

## Motion Pipeline

- **User Guide**: [`docs/motion_pipeline/README.md`](docs/motion_pipeline/README.md) — From mocap input (e.g., C3D) to tracked motion via the FastAPI REST service
- **Format Matrix**: [`docs/motion_pipeline/formats.md`](docs/motion_pipeline/formats.md) — Supported mocap formats and quirks
- **Troubleshooting**: [`docs/motion_pipeline/troubleshooting.md`](docs/motion_pipeline/troubleshooting.md) — Common failure modes and fixes
- **Architecture**: [`docs/adr/0007-motion-pipeline-architecture.md`](docs/adr/0007-motion-pipeline-architecture.md) — CIR design and module boundaries

## Showcase Videos

Read the [rendering guide](docs/rendering/README.md) before making any
showcase video.

## Python and Tooling

- **Python 3.11+** is the supported minimum from `pyproject.toml` and
  `install.sh`.
- **Python 3.11 and 3.12** are tested in the standard CI matrix; the
  production Docker image and `requirements.lock` are generated on Python 3.12.
- Always `python3`, never `python`.

- **Formatter:** Ruff format. 88-char line limit.
- **Linter:** Ruff check. These are **separate CI steps** — both must pass independently.

## Development Commands

```bash
python3 -m ruff check .                          # lint
python3 -m ruff format --check .                  # format check
python3 -m ruff format .                          # auto-format
python3 -m pytest -n auto --timeout=60            # full test suite
python3 -m pytest -m unit -n auto --timeout=60    # unit tests only
python3 -m pytest -m "not slow and not live_simulation" -n auto --timeout=60
python3 scripts/ci/check_file_size_budget.py      # file size check
maturin develop                                   # build Rust extensions locally
```

## CI Requirements (All Must Pass)

1. `ruff check` — zero violations
2. `ruff format --check` — zero diffs (separate step from lint)
3. File size budget: **1200 lines max** per file. Exceptions in `scripts/config/file_size_budget.json`
4. Module size budget: checked against `module_size_budget_baseline.json`

5. No TODO/FIXME unless tied to a tracked GitHub issue
6. pytest with `-n auto`, 60s timeout, and the coverage threshold defined by `fail_under` in `pyproject.toml [tool.coverage.report]`
7. No `print()` in `src/` — use logging. **Exceptions**: CLI entry-points that intentionally write to stdout must be added to `[tool.ruff.lint.per-file-ignores]` in `pyproject.toml` with a `T201` exemption and a comment explaining why stdout is intentional. Current exception: `src/shared/python/humanoid_character_builder/__main__.py`. The codemap CLI, watcher and MCP server (stdout is the wire protocol) and the generate-pid CLI were UpstreamDrift child copies and are retired (#9406); they now resolve from the pinned Tools tree, so their exemptions belong in Tools. Canonical Sidekick CLI exceptions belong in Tools too, not in copied UpstreamDrift paths. `scripts/`, `tests/`, and `examples/` are also excepted.

## Test Markers

`unit`, `integration`, `slow`, `live_simulation`, `requires_gl`, `headless_safe`,
`benchmark`, `scientific`

## Physics Engine Gotchas

- **Pinocchio:** NO `computeTotalEnergy`. Use `computeKineticEnergy` + `computePotentialEnergy` separately.
- **Drake:** Must use explicit imports: `from pydrake.X import Y`. Attribute access on `pydrake` namespace does not work. Use `body.body_frame()` directly, NOT `FixedOffsetFrame`.
- **Test pollution:** Never `sys.modules["pydrake"] = MagicMock()` at module level. Use `patch.dict("sys.modules", ...)` which auto-cleans after the test.

## Known Constraints

- **Branch naming:** use focused topic branches such as `fix/...`, `feat/...`, `chore/...`, or `claude/...`
- **Remote:** `D-sorganization/UpstreamDrift`
- Rust builds: `maturin develop` for local dev; CI handles wheel builds

## Coding Standards (Enforced by CI and QA)

- **DRY:** No duplicated logic blocks >5 lines.
- **DbC:** Public functions validate preconditions, raise `ValueError`/`TypeError` with descriptive messages. Document postconditions in docstrings.
- **LOD:** No method chains >2 levels (`a.b.c.d()` violates). Add delegating methods instead.
- **TDD:** Tests in same PR as implementation. Coverage must not decrease.
- **File size:** If approaching 1200 lines, refactor before adding more.

## Feature parity registry (issue #7445 / epic #7462)

The PyQt6 desktop app is the canonical model; the Tauri/React web app must
match it. `src/config/feature_parity.json` is the machine-readable ledger of
every user-facing feature (`parity`, `gap` + open issue number, or `exempt` +
reason). **PRs adding user-facing PyQt6 features must add or update a registry
entry.** CI enforces this via `tests/config/feature_parity/` (gap entries need
an issue, referenced paths must exist, every launcher tile must be covered)
and a freshness gate on the generated matrix doc. After editing the JSON,
regenerate the human-readable matrix:

```bash
python3 -m scripts.generate_feature_parity_matrix
```

[ADR-0066](docs/adr/0066-api-first-parity-reference.md) (2026-12-24, epic
#17252) makes the versioned headless API the parity reference instead of
PyQt6. This registry still gates CI as written until slice B1 of #17252
replaces it. No new PyQt6 widgets; see the
[freeze amendment](docs/governance/gui-freeze-amendment-2026-12-24.md) and the
[tailnet freeze amendment](docs/project/ROADMAP.md#tailnet-access-and-the-gui-freeze)
(epic #17251).

## Industrial Readiness Ledger (Epic #9539)

`src/config/industrial_readiness.json` is the machine-readable execution index
for the 2026-09-04 industrial readiness review. It records, per priority child,
whether the slice landed and what proves it — merge SHA, tests, user-visible
acceptance evidence — or, when it is still open, an owner, a dependency and an
ordered narrow-PR plan. **PRs that land or reopen a priority child must update
the entry.** CI enforces the contract via `tests/config/industrial_readiness/`
(no completion claim without a 40-char merge SHA, a test and acceptance
evidence; no open entry without an owner and plan; every referenced path must
exist; no open issue may be missing from the acceptance blocker lists; and
`release_status` cannot read `ready` while anything is outstanding). After
editing the JSON, regenerate the index:

```bash
python3 -m scripts.generate_industrial_readiness_index
```

`src/config/impact_zone_readiness.json` is the sibling ledger for the Impact
Zone and Impact Explorer epic (#9546, children #9547–#9550 plus reused #9484
and #9349); it is held to the same contract, validated by the same tests and
rendered to `docs/operations/impact-zone-readiness-index.md` by the same
command. Tools owns the impact/flight runtime, so a child there is `merged`
only once the reviewed pin is consumed and a UpstreamDrift test exercises it.

An issue closure, a mock-only success, a changed golden file or a raised
tolerance is not acceptance evidence. The ledger records software correctness
only — scientific qualification stays in the design-manual governance pathway.

## BunkerShot3D Product Acceptance Matrix (Epic #9541)

`src/config/bunkershot3d_qualification.json` is the product acceptance matrix
for the BunkerShot3D qualification epic, in the same fail-closed schema as the
industrial readiness ledger (it reuses `industrial_readiness_loader.py`
unchanged). It tracks every child on the epic's delivery checklist with its
dependency order and the acceptance criteria from the epic's prediction
protocol. **PRs that land or reopen a #9541 child must update the entry.** CI
enforces it via `tests/config/bunkershot3d_qualification/`: every checklist
child must be tracked, every dependency must resolve to a tracked child, the
exact Tools pin must be recorded, and `release_status` cannot read `ready`
while `bunkershot3d.vandv.shipped_register()` is empty or any assessed
credibility factor sits below its threshold. Validation levels are derived by
`credibility_assessment()`, never hand-entered here.

## Prediction Validation Ledger (Epic #17175)

`src/config/prediction_validation_readiness.json` is the readiness ledger for the
Measured Prediction Loop, in the same fail-closed schema as the industrial
readiness ledger. It tracks the sixteen work packages (#17176–#17191) as
`M1`–`M16`, plus a `prerequisites` block naming the audit findings on the
prediction path. **PRs that land or reopen a child, or resolve or reopen a
prerequisite finding, must update the entry.** CI enforces it via
`tests/config/prediction_validation_readiness/`: every work package must be
tracked, every dependency must resolve to a tracked child or the epic, every
required finding must be listed once, a `resolved` finding needs a merge SHA and
a regression test, and `release_status` cannot read `ready` while a finding, a
child or a criterion is outstanding. A plant whose path crosses an open finding
returns `blocked` with no numbers. After editing the JSON, regenerate
`docs/operations/prediction-validation-readiness-index.md` with the same
`generate_industrial_readiness_index` command as the industrial ledger.

A passing ledger records software correctness only; it is not scientific or
physical validation of any prediction.

## Error handling (issue #5911 / ADR-0016)

Three anti-patterns are blocked by `scripts/ci/check_error_handling_ratchet.py` from growing beyond the baseline in `scripts/config/error_handling_baseline.json`. Pre-existing instances are grandfathered with `# noqa: <code>`; **new code must use the helpers**.

| Don't                                              | Do                                                                                                    | Helper                              |
| -------------------------------------------------- | ----------------------------------------------------------------------------------------------------- | ----------------------------------- |
| `try: ... except Exception: pass`                  | `with narrow_catch(ValueError, OSError, log_message="op"): ...`                                       | `core.process_safety.narrow_catch`  |
| `subprocess.Popen(cmd, ...)` for short-lived spawn | `with managed_popen(cmd, timeout=T) as proc: ...`                                                     | `core.process_safety.managed_popen` |
| `await asyncio.gather(*tasks)`                     | `await safe_gather(*tasks)` (or `raise_on_all_failed=True`)                                           | `core.process_safety.safe_gather`   |
| `raise RuntimeError("X is closed")`                | `raise StateError(...)` from `core.contracts.exceptions` or a domain subclass from `core.error_utils` | existing hierarchy                  |
| `logger.error("...: %s", e)` in `except`           | `logger.exception("...")`                                                                             | stdlib (preserves traceback)        |
| `for line in open(path):`                          | `with open(path) as f: for line in f:`                                                                | stdlib (no helper needed)           |

Lint rules enforced (no longer in `extend-ignore`):

- `BLE001` — blind `except Exception`
- `F841` — unused local variable
- `F401` — unused import (use `__all__` or redundant-alias `import X as X`)

If you genuinely need to break one of these rules, add `# noqa: <CODE> - <reason>` and explain in the PR description. The ratchet allows the count to stay equal, so swap one in for one out.

## Cross-Repo Dependencies

- **Tools integration surface:** shared Python utilities are vendored in `vendor/ud-tools/`, and optional editable sibling wiring lives behind `scripts/setup_tools_workspace.sh` plus the pytest `--tools-mode` fixtures in `tests/conftest.py`.
- Breaking changes to Tools public API require a coordinated PR here.
- Gasification_Model also depends on Tools — avoid transitive breakage.

## Where to edit shared code

Tools is the source of truth for the shared utilities vendored here as
`vendor/ud-tools/`. Within this repo those modules live at
`src/shared/python/chat/`, `src/shared/python/ai/`, and the sidekick package
(canonical name as of Stage 2, #5619) is provided by `vendor/ud-tools/`.
**Never edit these inside `vendor/ud-tools/`**; vendor changes are erased on the
next `git submodule update` or vendor bump.

### Package naming — sidekick is canonical

`sidekick` is the canonical package name for the shared tools utility library.
`upstream_drift_tools` is a **deprecated alias** (compat shim provided by Tools
PR #2885 / Stage 1). New code in `src/` and `tests/` must import from `sidekick`:

```python
# Correct (Stage 2+)
from sidekick.theme import CatppuccinTheme
import sidekick

# Deprecated — do not use in new code
from upstream_drift_tools.theme import CatppuccinTheme  # noqa: removed in Stage 2
```

The compat shim in `vendor/ud-tools` keeps `upstream_drift_tools` importable
during the transition period, but the hygiene test
`tests/unit/repo_hygiene/test_no_deprecated_imports.py` enforces that no
`src/` or `tests/` file uses the old name.

Repository-hygiene tests at `tests/unit/repo_hygiene/` enforce this:

- `test_no_shadow_of_tools_shared.py` — fails if a UD module shadows a Tools shared module without an allow-list entry
- `test_vendor_submodule_clean.py` — fails if the vendor submodule has uncommitted edits in its working tree
- `test_no_deprecated_imports.py` — fails if any `src/` or `tests/` file imports `upstream_drift_tools` (Stage 2+)

See issue #5623, #5619.

## Closing issues — non-negotiable rule

NEVER close a feature or bug issue without one of:

1. A merged PR that demonstrably implements the acceptance criteria (use `Closes #N` in the PR description), OR
2. An explicit `wontfix`, `roadmap`, `duplicate`, or `invalid` label.

The Verify-Issue-Closure workflow will automatically reopen any issue closed without evidence. Do not work around it.

When implementing an issue:

- Write or update tests FIRST (TDD: red → green → refactor)
- Add Design-by-Contract preconditions/postconditions where it clarifies invariants
- Respect Law of Demeter — don't reach through three layers of objects
- Don't duplicate code (DRY)
- Run the tests locally before pushing; don't rely on CI to find basic breakage
- If you can't fully implement, leave the issue open and post a status comment instead of closing

## SPEC.md change-log rows are keyed by pull request

Since [Repository_Management#1520](https://github.com/D-sorganization/Repository_Management/issues/1520)
a Section 12 row is `| YYYY-MM-DD | #<your PR or issue> | one-line summary |`.

- Prefer a change fragment over editing the table (see
  [`changes/README.md`](changes/README.md)):
  `python3 shared_scripts/changes_fragment.py new --issue N --summary "..."`.
  The post-merge collator writes the row keyed by the real PR number
  (Repository_Management#1976). Until the collate-changes workflow is on
  `main`, edit the table instead.
- Otherwise add **exactly one** row, for your own pull request, at the top of
  the table.
- **Never** put a serial spec version in a row and **never** bump the
  `Spec Version` field. (`Current Version` is the release field and is guarded
  separately by `scripts/ci/check_version_consistency.py` — do not confuse the
  two.)
- **Never** renumber, reorder, or reword another contributor's row, including
  while resolving a rebase. If a rebase conflicts inside the table, keep both
  rows; that is always the correct resolution.
- Verify with `python3 scripts/ci/check_spec_changelog_duplicates.py`.
- Optional, per clone: `python3 scripts/install_spec_merge_driver.py` registers
  a merge driver that resolves table conflicts by keeping both rows.

Why: a serial version is a global counter, so two concurrent pull requests
always claimed the same next value and edited the same line. Every second merge
conflicted and the only resolution was a mechanical renumber — this repository's
own change log contains entries whose entire content is a record of doing that.
A pull request number cannot collide.

The binding fleet text is the `spec-changelog-rows` block in `AGENTS.md`.

## Hook bypass policy

**Never use `git commit --no-verify` or `git push --no-verify` unless the hook itself is broken** (tooling not installed, hook script crashes). It is _not_ an acceptable workaround for a hook that flags real issues.

### When a hook fails on something you didn't touch

The hook is scoped to _your diff_. If `fleet-fast-guardrails` or any other guardrail reports a violation in a file you didn't change, that's a regression — file an issue against `Repository_Management`. Bypassing locally doesn't help: the same checks run in CI's `quality-gate` and will block the PR.

### When the hook is legitimately broken

Open an issue in `Repository_Management`. If you must bypass once to land an urgent fix, include the hook error in the commit body and link the tracking issue. **Do not normalize `--no-verify` as a workaround.**

### Enforcement

Branch protection requires the CI `quality-gate` check on every PR. That check runs the same lint, format, type, and security gates as the hooks. `--no-verify` only delays feedback — it cannot land code that would have failed the hook.

### Windows Hook Environment — Resolved (#9494)

The pre-commit environment runs on Windows; the `--no-verify` prohibition
stands there with no blanket exception. `.pre-commit-config.yaml` sets
`default_language_version: python: python`, which resolves to the interpreter
on `PATH` (Python 3.13.3 on the current workstation), and no hook pins an
older version — the historical `python3.11` pin was removed by #1792/#2720.
Pinning a specific minor version here would recreate the original failure
(a workstation without that exact interpreter cannot build the hook
virtualenvs), so the top-level resolution stays deliberately unpinned.

Verified 2026-09-08 on Windows with pre-commit 4.6.2 after a from-scratch
environment build: every commit-stage hook passes (`ruff`, `ruff format`,
formatter-guidance-consistency, the pygrep hooks, document title
capitalization, design-manual governance, prettier), and the pre-push
`mypy` and `bandit` gates pass on their scoped files. The pre-push
`pytest-unit` hook runs the bounded unit subset and is slow locally
(exceeded an 8-minute local time-box); the full suite is CI's job.

If a hook still fails on Windows for an environmental reason, follow
“When the hook is legitimately broken” above — file/consult the tracking
issue and record the hook error. Do not reintroduce a Windows-wide
`--no-verify` rule.

For the canonical hook contract, see [`Repository_Management/docs/FLEET_HOOK_STANDARDS.md`](https://github.com/D-sorganization/Repository_Management/blob/main/docs/FLEET_HOOK_STANDARDS.md).

## Where to edit

- **Tools (chat/sidekick/shared)**: Edit in the upstream Tools repository. Do NOT edit in
  `vendor/ud-tools/` or shadow it in `src/shared/python/`.
- **UpstreamDrift core**: Edit in `src/`.
