---
issue: 16066
summary: "recalibrated the decoded-pixel ROI flicker gate on real renders: colour-keyed glyph isolation, mirror-template orientation, fail-closed certification"
title: "#16066 PR 4 — Decoded-Pixel ROI Flicker Gate (Recalibrated After Review)"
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

## Round 6 — The Two Silent Passes the Review Flagged as "Address Alongside"

The changes-requested review at `4bf00258` blocked one finding (fixed in Round 5) and
listed two more under "Non-blocking (should be addressed alongside)". Both were still
open at `aefb7086`, and both were reachable on the committed real renders:

- **A pass that never flip-tested was prose-only.** `_verdict` returned `pass` for a clip
  whose every ROI had `orientation_observable=False`, disclosing it only in the summary
  sentence, so a consumer branching on `passed` treated a clip as flip-certified when
  `direction_flip` detection had never run on it. Measured: the committed OpenCV crossing
  ramp returns `passed=True` with `orientation_observable=False`, while the same ramp on
  the MuJoCo render resolves it. `FlickerAuditResult.direction_certified` now carries that
  as data, derived from the same predicate the summary note uses rather than restated.
  The verdict taxonomy is deliberately unchanged — promoting it to a distinct status or to
  `passed=False` flips the outcome for every legitimately ramping arrow, which is an owner
  call, not a threshold this lane may pick.
- **A two-frame hole in a steady arrow certified as clean.** Each blank frame was measured
  against its own neighbour, so `[67, 67, 0, 0, 67, 67]` (MuJoCo) and
  `[166, 166, 0, 0, 166, 166]` (OpenCV) read `min(67, 0) == 0`, fell under `min_glyph_px`
  and reported nothing. Consecutive fully absent frames are now one run judged against the
  frames flanking the run; the run is reported once, at its first blank frame. A blank run
  that never returns is still not reported — with no returning frame there is nothing to
  compare, and an overlay that stopped being drawn is the visibility check's business, not
  this gate's.
- **Measured separation, both directions.** Reported: MuJoCo `[67, 67, 0, 0, 67, 67]`,
  OpenCV `[166, 166, 0, 0, 166, 166]`, synthetic `[141, 141, 0, 0, 141, 141]` — flank over
  local peak 1.000 in every case, outside `fade_ratio` 0.6. Excused: MuJoCo
  `[67, 34, 14, 0, 0, 14, 34, 67]` at 0.412, OpenCV `[166, 38, 15, 0, 0, 15, 38, 166]` at
  0.395, synthetic trough `[141, 69, 0, 0, 69, 141]` at 0.489 — all inside it, so a genuine
  sustained crossing still certifies clean. For a single blank the run start and end
  coincide, so the rule is identical to Round 5's there; it only ever adds reports.
- **Residual, recorded not fixed.** A blank run is still excused when a materially larger
  glyph sits inside the same plus-two-frame window: synthetic `[97, 97, 0, 0, 97, 235, 235]`
  measures 0.413 and passes. Closing that needs the ramp-shape test the review also offered
  (`counts[i-2] > counts[i-1]`), which changes what existing clean clips report and is the
  same owner decision as the status question above.
- **Guards added.** 19 tests — 11 on synthetic arrows, 8 on the committed renders —
  including negative controls that would fail if the run rule widened into a veto
  (`test_trough_to_zero_over_two_blank_frames_stays_clean`,
  `test_long_genuine_collapse_stays_clean`,
  `test_run_that_never_returns_has_no_evidence_of_a_dropout`,
  `test_run_that_starts_on_the_first_frame_has_no_left_flank`) and a calibration test
  that regenerates every newly recorded count from the PNG rather than trusting the
  record. Mutation control: disabling run extension, removing the never-returns
  guard, reverting the fade reference to the whole-clip peak or to a median, making
  `direction_certified` ignore the orientation records, dropping the reliable-flank
  floor, and starting the scan at frame 0 each fail the suite. Suite
  `tests/unit/tools/qc_gates` 87 → 106 passed, 0 skipped; ruff lint and format clean;
  architecture budget and divergence inventory unchanged (`--check` current, no new
  module).

## Round 7 — A Smaller Fade Window Still Excused a Steady Arrow That Blanked

Round 5 narrowed the fade reference to a plus-two-frame window and Round 6 recorded that a
materially larger glyph _inside_ that window still excused a flat-sided blank. That clause of
the same blocking finding was verifiably open at `a388e29f218`, on the committed renders:
`[34, 34, 0, 34, 67, 67]` (MuJoCo) and `[38, 38, 0, 38, 166, 166]` (OpenCV) — a real arrow at
half size that blanks for one frame and returns at full size two frames later — certified
`passed=True`, as did the two-frame hole `[34, 34, 0, 0, 34, 67]`.

No reference statistic can close it, which is why narrowing the window did not. A genuine
trough `[67, 34, 0, 34, 67]` and a steady arrow that blanks `[34, 34, 0, 34, 67]` both read
0.507, and on the synthetic fixture `[141, 69, 0, 69, 141]` and `[69, 69, 0, 69, 141]` share the
flank ratio 0.489 _exactly_. Direction is the only thing that separates them — the review named
it beside the local peak ("the exemption also never checks that the neighbours are actually
ramping toward the blank frame"), so this is the review's own second remedy rather than a new
owner decision. Round 6's claim that closing it "changes what existing clean clips report" was
never measured and is wrong: no committed clean clip changed verdict.

`_fading_into_run` now needs both clauses — the flank ratio inside `fade_ratio` **and**
`_tapering_into_run`, the frame behind each flank being larger than the flank itself. A flank
with no frame behind it has no taper to show, so a run against the clip edge stays excused, the
same reasoning that already leaves a blank tail and a blank head unreported. The change only
removes excuses, so nothing that failed before can now pass. No threshold moved.

- **Reported now:** the three real shapes above, plus synthetic `[141, 69, 0, 69, 69]`,
  `[97, 97, 0, 0, 97, 235, 235]` and `[69, 69, 0, 0, 69, 141]`.
- **Still clean:** `[67, 34, 0, 34, 67, 67]`, `[141, 69, 0, 69, 141]`, `[141, 69, 0, 0, 69, 141]`,
  `[137, 93, 53, 0, 48, 92, 136]` and all three committed zero-crossing clips.
- **Calibration.** `fade_ratio` now states both clauses with these measurements and the
  "Residual, measured" paragraph is gone, because it no longer describes the shipped rule.
- **The calibration-integrity test needed a new shape.** It proved `fade_ratio` was operative on
  a steady arrow, which the direction clause now reports whatever the file says, so it runs on a
  tapering clip (`[317, 257, 0, 257, 317]`, flank 0.811 of the peak) where that threshold alone
  decides, plus a leg asserting that no calibration value re-excuses a flat-sided blank.
- **8 tests** — 6 synthetic shapes, 2 real renders. Mutation control, 8 mutants all killed:
  ignoring direction, treating a plateau as a taper on the left or the right, deleting the right
  clause, dropping either index bound, turning the exemption off, and narrowing the window to
  the run. The left bound survived the first pass: unguarded, `counts[start - 2]` reads the
  clip's _last_ frame through negative indexing, so a fade starting on frame 1 was reported —
  that mutant is what `test_missing_left_taper_evidence_is_not_read_from_the_clip_end` pins.
  Suite `tests/unit/tools/qc_gates` 113 → 121 passed, 0 skipped; ruff lint and format clean;
  `pre-commit run mypy --hook-stage pre-push` on the gate Passed; architecture budget and
  divergence inventory unchanged.

## Round 8 — The Remaining Blindness Is Recorded in the Calibration, Not Tuned

Every item the changes-requested review at `4bf00258` raised is closed at
`5ce25e711f8` and was re-derived by replaying `_dropout_events` on the pushed blob:
the whole-clip-peak repro `[136, 136, 0, 136, 136, 450, 450]`, the flat-sided
`[34, 34, 0, 34, 34, 67]`, both two-frame holes, both unequal-partial shapes and the
`taper` clause all report, while every committed clean shape stays silent. What the
review did not name, and what Rounds 5-7 each narrowed rather than closed, is still a
silent pass and had been recorded nowhere a reader of the gate's contract would look:
Round 7 deleted the residual paragraph because it no longer described the shipped rule,
and the new boundary was admitted only inside a docstring.

The class is **a flank that belongs to the same collapse**. The run stops on the first
rise and the reference then becomes `min(before_px, after_px)`, so the collapse supplies
its own excuse. Measured on the committed renders through the public
`audit_decoded_roi_flicker`, in both directions:

| keyed counts                      | render                            | verdict       |
| --------------------------------- | --------------------------------- | ------------- |
| `[67, 67, 14, 16, 67, 67]`        | MuJoCo, scales 0.17 / 0.22        | `passed=True` |
| `[166, 166, 15, 17, 166, 166]`    | OpenCV, scales 0.19 / 0.24        | `passed=True` |
| `[67, 67, 14, 14, 67, 67]`        | MuJoCo, equal pair                | reports       |
| `[67, 67, 14, 67, 67, 67]`        | MuJoCo, one frame at 14 px        | reports       |
| `[67, 67, 67, 0, 10, 67, 67]`     | MuJoCo, sub-`min_glyph_px` return | `passed=True` |
| `[166, 166, 166, 0, 9, 166, 166]` | OpenCV, sub-`min_glyph_px` return | `passed=True` |

So a 14 px glyph is caught for one frame and for two equal frames and missed the moment
the second frame ticks up by one pixel — the gate is blind precisely when the flicker
lasts longer. The second row pair is the same mechanism through the depletion floor:
`_is_depleted` is False for `0 < count < min_glyph_px`, which is deliberate (it is what
keeps 9 px of anti-aliasing beside a blank from becoming a second flank) but leaves a
blank that returns too small to measure unreported.

This round records that rather than tuning it away, because closing it is a
re-calibration and not a fix. Extending a run across a depleted flank was already
measured in Round 6 and reports a defect on all three committed zero-crossing clips: the
OpenCV crossing is `[166, 38, 15, 0, 0, 15, 38, 166]`, whose 38 px shoulder is 0.229 of
the peak — inside `dropout_ratio` 0.25 — so that golden is clean today **because** its
flank counts as part of the collapse. Any rule that treats the flank differently needs
`dropout_ratio` and `fade_ratio` re-measured on real clips, which the file's last
limitation defers to the video QC pass. Picking a constant to make one committed clip
pass would repeat the defect Round 4 was raised to remove.

- **Calibration.** Two `limitations` entries now name both classes with their measured
  vectors, and `measured.<clip>` carries the six new `blind_*` keys (scales, resulting
  counts, contrast scales) so the claim is regenerable rather than asserted.
- **Guard.** `test_calibration_discloses_each_blind_shape_on_real_pixels`
  (2 clips x 2 shapes) recomputes each vector from the committed PNG, asserts the blind
  clip really passes with no event, asserts the contrast clip reports
  `coverage_dropout`, and asserts the prose carries both the anchor phrase and the exact
  vector. If a later re-calibration closes a class the pass assertion fails, so a stale
  limitation cannot survive it. Red before the JSON changed (4 failed), green after.
- **No behaviour change.** `src/tools/qc_gates/pixel_flicker_gate.py` is untouched and
  still 870 lines, so the monolith register row from `ff215f07e00` stands. No threshold,
  no verdict and no status moved; `load_calibration` ignores `limitations`, which is why
  nothing pinned it before this round.
- Suite `tests/unit/tools/qc_gates` 121 → 125 passed, 0 skipped; ruff lint and format
  clean; `pre-commit run prettier` on the calibration Passed;
  `pre-commit run mypy --hook-stage pre-push` reports "no files to check" because this
  diff touches no `src/` Python; `tests/scripts/test_monolith_register.py` Passed.

## Round 9 — Round 7's Seed Floor Inverted Severity and Hid the Deepest Collapses

Round 8 recorded two blind shapes and changed no code. Round 7's run-bounding commits
(`a388e29f218`, `5ce25e711f8`) had meanwhile introduced a third one, and it was a
regression against `ff215f07e00` — the last head an independent review approved.

`_is_depleted` refused to let a frame below `min_glyph_px` start a run. That applies the
floor to the **dropout** rather than to the **reference**, and `min_glyph_px` lives in
`_is_dropout` precisely because a _flank_ has to prove the glyph was there. The absent
frame is what the gate looks for; flooring it inverts severity. Measured on the shipped
rule by replaying `_dropout_events` against 67 keyed px with full-size flanks: a
one-frame dip reported at 0 px, certified clean at 1, 4, 5, 9 and 11 px, then reported
again from 12 px. An arrow that lost 93% of its pixels for a frame passed while the
milder 14 px collapse Round 7 added the rule to catch failed — the same "blind when the
flicker is worse" shape the changes-requested review blocked at `4bf00258`. On the
reviewed head the same sweep reported every depth from 0 to 16 px.

Nothing in the 125-test suite could see it: on the synthetic arrow fixture the smallest
non-zero glyph is 21 px (`length=2`), so no committed test produced a count inside
1-11 px. That is the third consecutive round a green suite sat over an unpinned branch of
this one predicate.

- **Fix.** The seed predicate is now one monotone test — `count < dropout_ratio` times
  the peak within `_FADE_WINDOW` frames — with no floor on the dropout. The seed floor is
  deleted, not narrowed, and no threshold moved.
- **No false positives.** Every committed clean shape stays clean, because the reference
  floor alone refuses the unmeasurable flank: the sustained crossings
  `[67, 34, 14, 0, 0, 14, 34, 67]` and `[166, 38, 15, 0, 0, 15, 38, 166]`, the troughs,
  the ramps and both Round 8 blind shapes still report nothing. A 9 px compression speck
  beside a blank frame stays clean for the reason its own test docstring already gave —
  the speck is the flank, so `min(141, 9) = 9` falls under the floor.
- **One fixture relocated.** `test_dropout_needs_a_reliable_neighbour` put the speck
  _before_ the blank, where it is the dropout rather than the reference, so the fix makes
  it report. That is the right verdict for a glyph that spends two frames at 9 px of 141
  and comes back, so the fixture now places the speck on the return flank — the position
  the test's docstring describes — and its assertion is unchanged.
- **Detection is monotone again:** depths 0-16 px report against a 67 px glyph and 17 px
  (0.254) does not, for both the one-frame and two-frame spans.
- **Calibration.** `dropout_runs` and `min_glyph_px` now state that the floor gates the
  reference and not the seed, with these measurements; the `speck_flank` limitation keeps
  its vectors and anchor phrase but names the reference floor as the mechanism, which is
  what actually holds it. Four new `sub_floor_*` keys per clip carry the dip and pair
  vectors so the claim regenerates from the PNG.
- **Guards, red first.** 14 tests: 10 synthetic (sides 1-5 × spans 1-2, asserting the
  reported metric) and 4 on the committed renders through
  `audit_decoded_roi_flicker` (`[67, 67, 10, 67, 67]`, `[67, 67, 10, 10, 67, 67]`,
  `[166, 166, 9, 166, 166]`, `[166, 166, 9, 9, 166, 166]`), each regenerating its counts
  from the tracked PNG. 10 failed before the fix — exactly the sub-floor band, with sides
  4 and 5 (16, 25 px) already passing, which pins the boundary at the floor rather than
  at the ratio.
- Suite `tests/unit/tools/qc_gates` 125 → 139 passed, 0 skipped; ruff lint and format
  clean; mypy with the hook's arguments clean on the gate module;
  `scripts/ci/check_architecture_budget.py` OK; `scripts/gen_monolith_register` in sync.

## Round 10 — The Calibration's Schema Field Was Decorative

Independent exact-head review at `8a91ee8c3ffd` (FIX-NEEDED) blocked one defect and listed
four nits. The defect was stated as `schema.startswith(...)` accepting a v2 document; the
shipped loader was in fact worse than that — it never read the field at all, so there was no
version pin to loosen.

- **Reproduced at the head before changing anything.** Three documents loaded through
  `load_calibration`: `"schema": "...v2"`, `"schema": "...v1-evil"` and one with the key
  removed. All three returned a `GateCalibration`. The consequence is silent rather than
  loud: a v2 file that renames the threshold block loads every field the layout no longer
  supplies as a `FlickerThresholds` default — measured, a document carrying only
  `thresholds={"fade_ratio": 1.0}` came back with `dropout_ratio=0.25`,
  `min_glyph_px=12` and the rest at defaults, i.e. the gate audits with numbers nobody
  measured, which is the defect Round 4 was raised to remove.
- **Fix.** `CALIBRATION_SCHEMA` is now the single pinned string and `_check_schema` compares
  it exactly (missing field and non-string included), naming the path it rejected so a stale
  copy is findable from the message. Exact rather than prefix because `...v10` and
  `...v1-rc2` both satisfy a `startswith` pin while describing different documents.
- **GlyphKey precondition.** The review's `glyph_key="unset"` nit had a source-side half:
  `audit_decoded_roi_flicker` accepted any object as `glyph` and died on `glyph.rgb` inside
  the pixel arithmetic. The public entry now raises `TypeError` for anything that is not a
  `GlyphKey` or `None`. Verified safe: the module has no production caller, so no existing
  call site can see the new failure.
- **Fixture guard that could fail.** `_clip_setup` compared `glyph.sum()` with
  `keyed[roi].sum()` — and `glyph` is assigned _from_ `keyed[roi]`, so it held for every
  box. Measured against an ROI deliberately clipped through the glyph: the old assertion
  still returned True (MuJoCo and OpenCV both), while the new `_roi_integrity` reports
  cut=2 and cut=1. It also returns the fringe the docstring claims (10 px MuJoCo, 1 px
  OpenCV). The review's suggested `keyed.sum() == keyed[roi].sum()` is **not** satisfiable:
  the OpenCV golden keys 217 further pixels of scene geometry outside the box (76
  components), so that invariant is recorded in the docstring instead of asserted falsely.
- **Nits documented where they were silent.** `_morph` now states that integer rounding makes
  the map many-to-one below unit scale — measured, the 57 px MuJoCo arrow keeps 36 distinct
  destinations at scale 0.6 and 12 at 0.2, which is why the suite pins measured counts — and
  `FlickerAuditResult.direction_certified` states that it is an audit-wide conjunction, so one
  unobservable ROI un-certifies the whole result and per-ROI evidence lives in
  `observability[i].orientation_observable`.
- **Guards, red first.** 10 tests: 5 calibration-schema refusals plus the constant-vs-data
  cross-check, the `GlyphKey` precondition at the public boundary, two fixture-ROI integrity
  tests, and a sentinel test that the helper rejects a string key. 8 failed before the fix;
  mutation control afterwards kills exactly the 4 schema refusals when the guard call is
  deleted and exactly the boundary test when the precondition is deleted.
- Suite `tests/unit/tools/qc_gates` 139 → 149 passed, 0 skipped; ruff lint and format clean;
  `pre-commit run mypy --hook-stage pre-push` Passed on the gate module;
  `scripts/ci/check_architecture_budget.py` OK; `tests/scripts/test_monolith_register.py`
  Passed (the register compares file sets, not counts). No threshold, verdict or status
  moved; the shipped calibration is unchanged because it already declares the pinned schema.
