---
issue: 16066
summary: "recalibrated the decoded-pixel ROI flicker gate on real renders: colour-keyed glyph isolation, mirror-template orientation, fail-closed certification"
dl_state: "in_review"
next_step: "Independent non-Qwen exact-head review of the current PR head, then an author-model label."
title: "#16066 PR 4 — Decoded-Pixel ROI Flicker Gate (Recalibrated After Review)"
branch: "ag/16066-pr4-pixel-flicker-gate"
---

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
  cue designs, and the limitations. `load_calibration()` reads it, refuses unknown
  threshold keys, and rejects any declared glyph kind the governed palette cannot
  key, so a stale calibration fails loudly.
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

- `python -m pytest tests/unit/tools/qc_gates -q` → 48 passed, 0 skipped.
- `ruff check`, `ruff format --check`, mypy with the hook's arguments, and
  `python scripts/ci/check_architecture_budget.py` → clean.
- `python scripts/shared_tools/divergence_inventory.py --check` → current.
- Mutation harness: 13 guards broken one at a time (colour-key requirement, dilution
  guard, mirror floor, fade suppression, crossing clause, snap-back requirement,
  inverted dot test, reliable-neighbour clause, template choice, frame/ROI/colour/
  threshold preconditions, strict calibration loading) — 12 fail the suite. The one
  survivor is a tie-break inside the template rule that no tested behaviour depends
  on, and the redundant orientation short-circuit was deleted rather than tested.

## Round 4 — The Calibration Record Contradicted the Code It Ships Beside

Rounds 2 and 3 fixed the detector algebra; this round audited the artifact that
records it. Per-field validation cannot see a contradiction _between_ fields, and the
file had three, each measured before being changed.

- **Six of eleven declared kinds could not be keyed.** `glyph_key.kinds` listed
  `lift`, `aerodynamic`, `friction`, `segment_weight`, `moment` and `marker`, which are
  not `WrenchKind` members — `contracts.py` enumerates exactly seven origins and
  `GlyphKey.for_kind` raises on each of the six. The file's own `purpose` claims the
  gate "is only certified for the kinds ... listed here", so it certified glyphs the
  renderer cannot draw and a caller looping the calibrated kinds crashed on the sixth.
  The list now holds the five kinds that actually key; the six names moved to
  `excluded_kinds` with the reason, and `GateCalibration.__post_init__` refuses an
  unkeyable kind at load instead of at first use.
- **Every threshold in the file was dead data.** `audit_decoded_roi_flicker` fell back
  to `FlickerThresholds()` and never read the calibration, while the JSON restated the
  same seven numbers, so re-measuring one changed nothing. The default path now calls
  `default_thresholds()`, which reads the file. Proved by a test that sets
  `fade_ratio=1.0` in a temporary calibration and shows the same one-frame dropout that
  the shipped 0.6 reports is excused: the previous code ignored the file and still
  failed the clip.
- **Two recorded measurements did not reproduce.** `limitations` and
  `rejected_cues.head_tail_mean_width` both cited a "27 px MuJoCo arrow" whose
  orientation the gate reports as unresolvable. No 27 px render is committed; the
  MuJoCo arrow measures 57 px (largest keyed component; 67 px in the audited ROI), and
  a constant clip reports `orientation_observable=True` on all three goldens (57, 165
  and 36 px). The head/tail widths themselves do reproduce exactly, so only the
  attributed size and verdict were wrong. `zero_crossing_suppressed_by` still cited the
  pre-round-3 rule ("0.5 x median 110") after the reference became the peak, and the
  `reproduce` list told callers to run `scripts/check_architecture_budget.py`, which
  does not exist — the script is under `scripts/ci/`.
- **New guards, all with negative controls.**
  `test_calibration_counts_reproduce_from_the_committed_png` recomputes `glyph_px`,
  `keyed_px_in_roi` and `orientation_observable` from the PNG rather than trusting the
  record; the threshold test above is the positive half of the load guard. Suite 38 → 48.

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

## Round 5 — Local Fade Reference

Independent review at `4bf00258` (FIX-NEEDED) showed the fade exemption compared a
dropout's neighbours with the whole-clip peak. Force arrows scale with magnitude, so
a steady arrow that blanked for one frame was excused whenever the force grew later:
`[136, 136, 0, 136, 136, 450, 450]` reported PASS. The reference is now the local
peak over frames i-2..i+2, the nearest frames that can show a ramp into the blank
one. The local peak never exceeds the clip peak, so the rule only reports dropouts
the old rule excused. Red-first regressions: a synthetic mid-size dropout and the
same injection on both real goldens (neighbours 34 / 38 px under a later 67 / 166 px
arrow); a guard keeps a genuine trough excused inside a clip that peaks elsewhere.
Re-measured `fade_ratio` evidence: crossings and troughs at most 0.570 local, flickers
1.000 in all seven dropout cases, so 0.6 still sits in the gap.
