# Agent Guidance Reference

`CLAUDE.md` is authoritative. This page is reference-only background for
contributors and agents and preserves the non-binding operational context that
used to be duplicated in `AGENTS.md`.

## Canonical Sources

- `CLAUDE.md` defines contributor policy, quality gates, and repo conventions.
- `CONTRIBUTING.md` covers the local contributor workflow and minimum PR steps.
- `SPEC.md` documents the repository's current functionality and architecture.

## Working Notes

- PRs target `main`, but contributors may use focused topic branches such as
  `fix/...`, `feat/...`, `chore/...`, or `claude/...`.
- Python support starts at 3.11 from `pyproject.toml` and `install.sh`; the
  standard CI matrix tests Python 3.11 and 3.12.
- Run `python3 -m ruff check .`, `python3 -m ruff format --check .`,
  `python3 -m mypy .`, and `python3 -m pytest` before opening a PR when the
  affected surface makes those checks relevant.
- The optional Rust workspace lives under `rust_core/`; local development uses
  `maturin develop` from that tree when Rust-backed extensions are involved.
- Shared Tools code is primarily consumed through `vendor/ud-tools/`. Use
  `scripts/setup_tools_workspace.sh` only when you need an editable sibling
  checkout for coordinated work.

## Documentation Hygiene

- Store development notes, plans, and migration write-ups under
  `docs/development/` rather than the repository root.
- Treat this page as a background reference. When policy changes, update
  `CLAUDE.md` first and then adjust this page only if extra context is still
  useful.

## Model Reference Paths

- Exploratory GS3DX matching reference:
  `docs/research/simscape_matching_reference/simscape_matching_reference.tex`.
- MOSAIC estimator (model-aware multi-trial forward-dynamics matching)
  research record: `docs/research/model_aware_matching/model_aware_matching.tex`.
- Human-realistic golfer record (HRG, epic #13160: coordinate sign map, ISB
  basis map, human-range baseline):
  `docs/research/human_realistic_golfer/human_realistic_golfer.tex`.
- Deprecation-shim worked example: the `starting_pose_*.py` shims under
  `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/apps/golf_gui/Motion Capture Plotter/`
  redirect to the `src/tools/starting_pose_matcher/` package.
- Record compilation and evidence checks truthfully; unresolved modeling
  gates stay open even when documentation or video export completes.
- Keep private captures anonymous in repository artifacts and retain their
  input hashes and detailed provenance in private execution receipts.

## MATLAB R2025b Operating Notes

- Launch the R2025b binary explicitly (for example
  `C:/Program Files/MATLAB/R2025b/bin/matlab.exe`) instead of picking MATLAB
  from PATH; successful R2026a probes are never R2025b acceptance evidence
  (epic #9921).
- Preserve historical reports with the release they actually ran on; run
  acceptance checks in R2025b. The full forward-dynamics matching goal
  remains active under this constraint.
- Future swing-matching outputs use the refined Human ellipsoid model with
  the actual capture-specific geometry and pose-driving mode recorded; legacy
  cylinder-model outputs are historical baselines, not the standard for new
  shareable matches. Separate research and experiment references may use
  editable standalone `.tex` sources when identified as such and linked from
  the relevant model README and handoff.

## Lessons Learned

- **Wiffle xlsx is in CM, not inches.** The "Definitions" tab of the
  workbook is wrong; trust `load_club_target_excel.m` (line 53:
  `CM_TO_METRES = 0.01`).
- **The Simscape body chain has a `torso` joint** between spine and hub that
  hosts the revolute Z (twist) joint. Don't collapse to
  `hip → spine → hub` directly — you'll lose the visible torso coil. See the
  `GolfSwing3D_Kinetic.mdl` block "Torso Kinetically Driven" (SID 8331).
- **Don't subclass `BaseLauncher` for single-purpose tools.**
  `BaseLauncher` is for grid-of-tiles launcher windows. Standalone tools
  should be plain `QMainWindow` subclasses registered as tiles.
- **Test-environment pip vs. interpreter mismatch.** If pytest under
  `C:\Python314\python.exe -m pytest` fails to load PyQt6 with
  `DLL load failed`, it is because pytest resolves from
  `AppData\Roaming\Python\Python314` (user-site). Tests should skip
  gracefully — never assume PyQt6 imports. Pattern: try the imports inside a
  loader helper and `pytest.skip` on `ImportError`/`OSError`.
- **The shared FK has known asymmetry** in hand height with the reference
  Address pose. When deriving fallback skeletons, use FK for the body shape
  (torso, shoulders) but treat hand heights as potentially needing
  hand-tuning.
- **Touching any file under `src/shared/python/motion_matching/` may surface
  pre-existing mypy/bandit debt.** PR #4924 cleared the worst of it
  (engine_init_profiler md5/sha1 → `usedforsecurity=False`; precondition
  lambdas wrapped in `bool()`; excel loader pandas-cell type ignores). If a
  hook fails on a file you didn't author, follow the same sidecar pattern.
- **Two-tool live coupling.** When a tool publishes high-frequency state
  (e.g. Pose Studio's canonical pose at 30 Hz), use the WebSocket transport —
  file pub-sub adds 100+ ms of disk latency. The `realtime` façade picks
  automatically via the channel registry; don't hard-code. See
  [`realtime_ipc.md`](realtime_ipc.md).
- **Embed adapters keep PyQt6 imports lazy.** The `EmbeddableTool` Protocol
  module deliberately does not import PyQt6 (widget types are spelled
  `typing.Any`) so headless CI and the docs builder can introspect adapters
  without the GUI extras. `_embed_adapter.py` should import PyQt6 inside
  `create_main_widget()`, not at module top.
- **`cleanup()` must be idempotent.** The host calls it on tab close, on
  parent shutdown, and on `closeEvent` — sometimes more than once during
  teardown. Drop the widget reference first, then tear down resources, and
  guard with `if widget is None: return` at the top.
- **A kinematic best match has zero efforts.** Its forces and torques come
  from the kinetic match, not from a replay; follow
  [Forces and Torques for a New Best Match](../motion_pipeline/kinetic_match.md)
  (#15685).
- **Local listener authentication hardening** is tracked in private
  Repository_Management records; public documentation does not describe that
  surface beyond this pointer.
