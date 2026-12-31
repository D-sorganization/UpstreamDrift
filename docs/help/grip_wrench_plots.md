---
title: Grip Wrench Plots
tile_id: grip_wrench_plots
status: active
---

# Grip Wrench Plots

## Purpose

Track the net force and equivalent couple at the grip midpoint over time. Individual hand forces depend on a load-sharing assumption. The same plots are available in the desktop dock, in the web Analysis Tools page and the matched-swing results view, and as 3D glyphs in every viewer and exported video.

## Inputs

| Input              | Units         | Description                                                                                                                  |
| ------------------ | ------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| Grip wrench series | N, N\*m       | Per-sample hand wrenches exerted by the hand on the club, world axes, from the engine's constraint multiplier or `efc_force` |
| Couple frame       | world or club | Frame of the equivalent couple panel; the club frame needs the club orientation                                              |
| Impact time        | s             | Optional event marker                                                                                                        |

## Outputs

| Output                              | Units | Description                                                                                                           |
| ----------------------------------- | ----- | --------------------------------------------------------------------------------------------------------------------- |
| Hand force magnitude                | N     | Left and right hand force on the club                                                                                 |
| Net force at midpoint               | N     | Sum of both hand forces, drawn at the grip midpoint                                                                   |
| Equivalent couple                   | N\*m  | Moment of the hand forces about the midpoint plus both free torques                                                   |
| Contact force moment vs free torque | N\*m  | The two parts of the couple                                                                                           |
| Split method                        | label | How the left/right split was obtained: `constraint_multiplier`, `efc_force`, `allocation`, `bushing` or `unavailable` |

Glyph colours: net `#56B4E9`; the left hand is lighter and the right hand darker. The couple is a curved arrow about the midpoint whose axis is the couple direction; each hand's free torque is a separate arc at its grip point. Use the `grip_per_hand`, `grip_net`, `grip_couple` and `grip_mof` toggles to show or hide each class.

## Interpreting Hand Loads

Motion alone cannot identify the load carried by each hand. For example,
adding equal and opposite forces along the line between the hands changes
neither the net force nor the couple. Read these two net quantities first.

The plot data labels split-dependent traces as model assumptions. A rigid
solver (`efc_force` or `constraint_multiplier`), a compliant grip model
(`bushing` or `contact`) or a chosen `loop_nullspace_family` member supplies
the split. None establishes that the grip was instrumented.

For plot data marked `logged`, `allocation`, `unavailable` or an unknown
method, the hand forces, their moments and the decomposition of the couple
are gaps. The net force and equivalent couple remain available when supplied.
A log alone gives no evidence of instrumentation, and a generic allocation
does not specify how the load was shared. The same rule applies when loading
saved JSON. Per-sample methods take precedence over a series summary.

## Signed Grip Components on the Web

In Analysis Tools or Matched Swings, expand **Signed Grip Components**.
Start with **Equivalent Couple**. Switch **Couple frame** between World
and Club while watching the three signed readings. A rotation can change
each component while leaving the magnitude unchanged. Check the model’s
local axes before interpreting a component as a twist about the shaft.
The force and split torque traces always use world axes.

- All three strips share one symmetric scale for the selected quantity.
  Above the centre line is positive. A gap means the model supplied no
  value. The chart never fills it with a zero.
- Drag along a strip to select by elapsed time. Use the slider's arrow
  keys to step by sample, including gaps. Spacing can be irregular.
- The amber line marks impact when it falls within the recording.
  **Nearest Impact** selects an actual sample. Read its offset to see
  how far it lies before or after the event.
- **Sample Split** shows how the hand loads were separated at this
  instant. An allocated split depends on the model assumptions. These
  vectors describe the load on the club and cannot determine finger
  pressure or how hard the golfer squeezed the handle.

## Null-Space Exploration Tabs

The window is tabbed. The grip wrench view above is the first tab. The Invariants, Envelopes, Hand Split and Diagnostics tabs show the closed-loop null-space analysis (NSX, #12575). They draw only the NSX plot model: every value, band, hatched or shaded segment, withheld quantity and reason is the display decision recorded in that model, and a quantity the model does not mark shown is listed with its reason and never plotted. Each tab carries an evidence badge (action, label, model and validation badges, hypothesis and conditioning chips). A representative allocation is drawn only as a dashed overlay on its band.

Pick a registry preset, a registered trajectory source and the frame indices, then press Run. The analysis runs on a worker thread with a progress bar; Cancel stops it at the next stage boundary. Nothing here is a swing measurement: the bands are static feasible-set envelopes under the declared hypotheses, and the representative is not an estimate of the true hand loads.

## Variability & Consistency Tab

The last tab (and the matching section of the web Loop Null-Space panel) shows how much the face angle varies under declared disturbances and which strategies reduce it. It draws the four sensitivity panels of the plot model: Kernel Heatmap, Variance Budget, Strategy Pareto and Face Dispersion. Tick "Run variability analysis", then choose:

- the disturbance: a name, a stage, a spectrum, units and the channels with their amplitudes typed as `channel=variance` pairs (the diagonal covariance entry, used as typed);
- the mechanisms and strategies to consider (all strategies by default);
- the primary outcome (face angle first, an order and not a weight);
- the engine. An engine that cannot supply derivatives is listed as UNAVAILABLE with its reason.

Every list of allowed values comes from the backend (`GET /api/analysis/loop-nullspace/sensitivity-options`). The tab does no math: each quantity carries its evidence badge, the UNVALIDATED badge and hypothesis chips come from the payload, and a withheld item shows its reason and no number. Amplitudes are declared hypotheses, not golfer measurements; a ranking is a ranking under the declared assumptions, not coaching advice. Read the [Variability Sensitivity Interpretation Guide](loop_nullspace_variability.md) before using any of these panels.

## Method

`biomechanics.grip_wrench.analyze_grip` reduces the two hand wrenches to the midpoint with the shared wrench-transport helper. `force_overlay.grip_frame` turns the analysis into an overlay frame, `biomechanics.grip_plot_model` into plot series. The API route is `GET /api/analysis/grip-wrench?run_id=...`. The video export draws the same glyphs and offers a `hands_closeup` camera that follows the grip midpoint.

## Background

Theory and notation for this surface are on [AffineDrift](https://affinedrift.com/articles/null-space-constraint-jacobian.html): *Null-Space Constraint Jacobian*.

## Limitations

The left/right split of two rigid welds is set by the solver, not by physics; read it together with the split method. A quantity that cannot be computed (OpenSim, a run with no grip data, an allocation that yields only the net wrench, an engine that supplies no free torque) is shown as "unavailable" with its reason, never as zero. Wrenches are software outputs, not measured hand forces.

## See Also

- [Impact Parameters](impact_parameters.md)
- [Analysis Tools](analysis_tools.md)
- [Loop Null-Space Exploration](loop_nullspace.md)
- [Variability Sensitivity Interpretation Guide](loop_nullspace_variability.md)
