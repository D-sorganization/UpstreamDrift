# Tiger Woods 2000 Five-Keyframe Visual QC Review

**Capture:** `9i7ok4rVkVM` (private; `D:/historical-capture/receipt-9i7ok4rVkVM-live-20261128`,
`observations_sha256 1c72e205…e9ec`, 421 frames)
**Rendered at:** `b7ce2cebef58a585541897a92bf4533b6c615ec7` on base main `e1a5859436`
**Machine-readable receipt:** [`tiger-9i7ok4rvkvm-visual-qc-16073.json`](tiger-9i7ok4rvkvm-visual-qc-16073.json)
**Refs:** [#16073](https://github.com/D-sorganization/UpstreamDrift/issues/16073),
[#15837](https://github.com/D-sorganization/UpstreamDrift/issues/15837)

## Verdict

**The five-keyframe visual QC delivery gate is NOT satisfied.** #15837 stays open and must not
be closed on this evidence. The facing half of the gate now genuinely passes — the rest does not.

## What Was Run

```
py -3.12 scripts/render_tiger_2000_comparison.py \
  --capture D:/historical-capture/receipt-9i7ok4rVkVM-live-20261128 \
  --out     D:/historical-capture/tiger-visualqc-16073-r2
```

Interpreter 3.12.10, MuJoCo 3.4.0, NumPy 2.4.1, pinned model
`assets/player_models/player-models.zip:sized/tiger_woods/`. The run produced five overlay and
five side-by-side stills plus its own receipt (`cff1b9df…cea10`); each PNG is identified by
SHA-256 in the JSON record. Stills stay out of git because the capture is private.

Before this change the render path extracted only **four** representative frames — address, top,
impact, finish — so the mandated early-downswing cell did not exist and the five-keyframe check
could not be run from the shipped path at all.

## Facing Gate: Passes, Measured Live

At the requested `+90` profile azimuth the model faced **left** while the broadcast faces
**right** (`raw_dot = -1`). The gate required a 180-degree flip, applied `-180`, and
re-measured facing **after** the flip: `gate_consistent = true`, `post_gate_dot = +1`,
`post_gate_verified = true`. This is #16073 blocker 2 working on real data rather than in a
unit fixture: measurement precedes correction, and the correction is checked against its own
output. Orientation is visibly correct in all five stills.

## Checks Against the Delivery Gate

| Check                                            | Verdict               | Basis                                                                                                                                                                               |
| ------------------------------------------------ | --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Golfer orientation / facing                      | **Pass**              | Measured gate evidence above; consistent in all five stills                                                                                                                         |
| Clean hand grip on shaft                         | **Pass, with limits** | Hands on the grip end in all five stills, no detachment or interpenetration. The model wrist does not coincide with the broadcast hands — a fit error, not a grip error             |
| Real face-ball contact and plausible ball flight | **Not evaluable**     | `ball_bodies` and `ball_geoms` are empty in the pinned scene; there is no ball to strike and no flight in a kinematic build                                                         |
| Lead-side GRF / CoP shift                        | **Not evaluable**     | `nu = 0`: no actuators, no contact-force path                                                                                                                                       |
| Non-flickering arrows, clean HUD                 | **Pass**              | This path draws no 3D force arrows; the caption band is legible and never overlaps the figure                                                                                       |
| Strict kinematics, nothing fudged                | **Pass on honesty**   | `claim_label = below_gate`, `qualification = image_observations_only`, `timebase = unverified` are recorded in the receipt. No forward-dynamics or ZTCF/ZVCF result is claimed here |
| Five keyframes witness the swing                 | **Fail**              | Blockers A and B below                                                                                                                                                              |

## Blockers

### A — The Pelvis Never Moves (`observable_contract`)

`hip_xyz_mm` is `(1174.2, 38.2, 925.0)` at **all five** keyframes; the spread across the swing is
`0.000 mm` on every axis. Root cause is upstream of the renderer: `build_targets` deliberately
pins lateral lean and axial rotation (target columns 1–2) at zero because they are unobservable
in this near-profile view — already disclosed in the render receipt — and the foot-travel
columns 7–10 come out zero for this clip. A real 2000 swing transfers weight and rotates the
pelvis, so a frozen pelvis cannot support the weight-transfer or follow-through checks.

### B — Five Keyframes, About Three Poses (`named_gate`)

Measured on the fitted trajectory:

| Transition               | Δ‖q‖ (rad norm) |
| ------------------------ | --------------- |
| address → top            | 4.736           |
| top → early downswing    | **0.0395**      |
| early downswing → impact | 4.914           |
| impact → follow-through  | 4.921           |
| top → follow-through     | **0.279**       |

Early downswing and follow-through are near-copies of the top: their clubheads agree with the
top clubhead to within about 76 mm, and side-by-side inspection confirms the model's top and
follow-through poses are visually indistinguishable while the broadcast's are plainly different
(the broadcast finish is upright, rotated, club wrapped behind the neck). The arm-elevation
columns saturate at their `-2.2` rad box bounds at all three frames, and the axial-rotation DOF
that separates top from finish is blocker A's zeroed pair. The gate inspects these two cells
precisely to confirm the transition and the release, so two near-copies certify the frame count
and not the coverage.

### C — Overlay Alignment Is Weak Where It Matters (`named_gate`)

Similarity-fit residuals are reported honestly by the shared seam: mean 42.4 px (max 124.4) at
top, 45.0 px (max 120.2) at early downswing, 62.0 px (max 116.6) at follow-through, against
24.1 px at address. At these magnitudes the projected skeleton sits visibly off the broadcast
golfer in the very phases the QC is meant to judge.

## What This Record Does **Not** Claim

It does not certify a matched swing, contact, ball flight, ground reaction or any physical
acceptance. The artifact is a kinematic 2D image match (`below_gate`), and three of the six
delivery checks cannot be evaluated from a build with no ball and no actuators. An animation,
a passing test suite or a completed process exit does not establish physical acceptance.

## Follow-Ups, Not Fixed Here

1. Blockers A and B are Track C fit/target-derivation work under #15837, not #16073's
   facing-guard scope: the swing needs an observable axial-rotation and root-travel source
   (a second view, or reviewed 3D annotation) before the follow-through cell can mean anything.
2. Face-ball contact and GRF/CoP need the actuated build (`nu > 0`, ball geom) — the known
   Track D blocker.
3. `src/tools/qc_gates/visual_contact_sheet.py`, the governed four-phase contact-sheet gate from
   #16066, still has **no production caller** — only its own unit test. Its keyframe names
   (`address, early_downswing, impact, follow_through`) also differ from the render path's
   phase labels. Wiring the render into that gate, and settling the facing-normal convention it
   expects, is a separate change; this PR deliberately leaves the gate untouched and unweakened.
