# #16066 PR 4 — Decoded-Pixel ROI Flicker Gate (Recalibrated After Review)

- Pull request: https://github.com/D-sorganization/UpstreamDrift/pull/16101
- Issue: https://github.com/D-sorganization/UpstreamDrift/issues/16101
- Epic: https://github.com/D-sorganization/UpstreamDrift/issues/16066
- Affected components:
  - `src/tools/qc_gates/pixel_flicker_gate.py`
  - `src/config/qc_gates/pixel_flicker_roi.json`
  - `tests/unit/tools/qc_gates/`

## What Changed

Reworked the decoded-pixel flicker gate after review found both detectors inert on
real rendered output.

- **Glyph isolation.** Foreground is now keyed on the governed ADR-0052 kind colour
  (read from `src/shared/python/force_overlay/palette.py`, never a duplicated hex)
  instead of "differs from the ROI border median". The old mask measured the scene:
  on `mujoco_pendulum_320x240.png` deleting the 57 px arrow left the ROI foreground
  count at 192/192 (ratio 1.000) while the gate's threshold was 0.25, so a missing
  overlay passed.
- **Orientation from the glyph's mirror, not its axis.** A principal axis is
  sign-free, so an arrow and its own reversal share one axis. Extent-midpoint offset
  (the previous rule), along-axis mass skew, centroid displacement and head/tail
  width were each measured on real pixels and all four failed — the offset read
  -0.111 normal and -0.040 reversed, i.e. the same sign. Each frame is now
  correlated against a template taken from the clip's fullest glyph and against that
  template turned 180 degrees; the sign of the difference decides, and a margin under
  `min_mirror_margin` is reported unresolvable rather than guessed. Because the
  margin holds its sign through a magnitude ramp, a genuine zero crossing cannot
  produce an antiparallel consecutive pair.
- **Fail-closed certification.** New `RoiObservability` record and `status` field.
  No colour key, a ROI that never isolates a glyph, a key that matches more than
  `max_key_fraction` of the ROI, and clips under three frames all now return
  `passed=False`; each previously returned a silent pass.
- **Calibration shipped as data.** `src/config/qc_gates/pixel_flicker_roi.json`
  records every threshold with its measurement, the golden hashes, four rejected
  cue designs, and the limitations. `load_calibration()` reads it and refuses unknown
  keys, so a stale calibration fails loudly.
- **Contracts tested.** Empty ROIs, malformed boxes, frame-shape mismatch, all nine
  threshold ranges, glyph-colour validity and chromaticity now have tests, and
  `src/tools/qc_gates/__init__.py` was added to match every other `src/tools/*`
  package.

## Verification (All Measured on Real Decoded Pixels)

| clip                                    | head `d15fff2153`        | this head                          |
| --------------------------------------- | ------------------------ | ---------------------------------- |
| 1-frame dropout, MuJoCo golden          | `passed=True`, no events | `passed=False`, `coverage_dropout` |
| 1-frame 180 deg reversal, MuJoCo golden | `passed=True`, no events | `passed=False`, `direction_flip`   |
| 1-frame dropout, OpenCV golden          | `passed=True`, no events | `passed=False`, `coverage_dropout` |
| 1-frame 180 deg reversal, OpenCV golden | `passed=True`, no events | `passed=False`, `direction_flip`   |
| real zero-crossing ramp, both goldens   | `passed=True`            | no defect event (still clean)      |

- `python -m pytest tests/unit/tools/qc_gates -q` → 36 passed, 0 skipped.
- `ruff check`, `ruff format --check`, mypy with the hook's arguments, and
  `python scripts/ci/check_architecture_budget.py` → clean.
- `python scripts/shared_tools/divergence_inventory.py --check` → current.
- Mutation harness: 13 guards broken one at a time (colour-key requirement, dilution
  guard, mirror floor, fade suppression, crossing clause, snap-back requirement,
  inverted dot test, reliable-neighbour clause, template choice, frame/ROI/colour/
  threshold preconditions, strict calibration loading) — 12 fail the suite. The one
  survivor is a tie-break inside the template rule that no tested behaviour depends
  on, and the redundant orientation short-circuit was deleted rather than tested.

## Notes

- The previous PR body claimed this gate extends `src/tools/qc_gates/video_frame_qc.py`
  and is "zero production impact". Neither is true and both are corrected here: no such
  file exists anywhere in the repository, and the module still has **no production
  caller** — it is a library awaiting the native-export QC hook. This PR does not wire
  the gate into any render path.
- Diff is ~1.4k lines against the 500-line guidance. Replacing an inert metric means
  replacing its module and adding the acceptance evidence that was missing; the
  alternative was a partial fix that could still report PASS on a missing overlay.
  UD's PR-size gate is advisory by owner order, so this is flagged rather than split.
