# Sanitation Report — 2026-12-06

Filed by the Sanitation Engineer role per
[`docs/fleet-sanitation.md`](https://github.com/D-sorganization/Repository_Management/blob/main/docs/fleet-sanitation.md).
Tracking issue: #16319.

## Scope

A scheduled docs IA and root-clutter sweep of `UpstreamDrift`, run from an
isolated worktree. No worktrees, branches, or PRs belonging to other
sessions were touched.

## Preserved (Fail-Closed)

- Repository root: every tracked root file is intentional project metadata,
  config, or a launcher entry point. Nothing was archived.
- `candidates/*.json`: still referenced by
  `tests/unit/motion_matching/test_committed_evidence_validator.py` and
  `test_evidence_recompute_and_ratchets_14935.py`, so they are evidence, not
  clutter (same conclusion as the 2026-10-11 report).
- `docs/research/shot_pattern_analysis/phase2/` reports (about 150 links):
  they point at generated figure and CSV outputs that are deliberately left
  untracked. Not a path bug.
- Simscape `3D_Golf_Model/matlab/motion_matching/` README, `CLUB_IK_SPEC.md`
  and `PROJECT_SPEC.md` links to a `Motion Capture Plotter` tree and
  `python/src/c3d_reader.py`: those targets are gone from this repo. Whether
  to re-point or delete them is a content decision, so they were left alone.

## Cleaned

Fixed about 30 broken relative links in 16 tracked Markdown files. In each
case the `../` depth was wrong or the target had moved:

- `docs/engine_selection_guide.md` → `docs/engines/engine_selection_guide.md`
- `docs/OPENSIM_INTEGRATION.md` → `docs/development/OPENSIM_INTEGRATION.md`
- `docs/MYOSUITE_INTEGRATION.md` → `docs/development/MYOSUITE_INTEGRATION.md`
- `docs/assessments/project_design_guidelines.qmd` →
  `docs/project_design_guidelines.qmd`
- `docs/tutorials/same_swing_three_engines.md` →
  `docs/tutorials/content/05_same_swing_three_engines.md`
- `pendulum_models/{python,matlab}/README.md` → the `python/` and `matlab/`
  directories (neither has a README)

The rest (`LICENSE`, `CLAUDE.md`, `AGENTS.md`, `CROSS_ENGINE_PARITY_SPEC.md`,
`PROJECT_SPEC.md`, `MATLAB_GOLF_MODEL_GUIDE.md`, the design-manual chapter 37
QMD) were depth-only fixes. Every relative link in the touched files was
re-checked and now resolves to a tracked path.

## Numbers

- Tracked Markdown files scanned: all, excluding archives and `vendor/`
- Files with broken relative links found: 35
- Files fixed this sweep: 16
- Temp artifacts archived: 0

## Handoff

- Open question for the document owner: should the legacy Simscape
  motion_matching docs that reference the missing `Motion Capture Plotter`
  tree be re-pointed or trimmed?
