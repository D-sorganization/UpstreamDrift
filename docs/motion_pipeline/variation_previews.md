# Flexible-Shaft Preview Movies

Call `render_previews(runs, project, output)` from
`src.shared.python.swing_comparison.variation_preview` with a v1
`SwingVariationSet`, a projection function and a new directory under an
existing parent. Install the analysis extra for OpenCV. The shared MP4
writer prefers H.264. Keep the four runs in baseline, 125 mph, longer and
shorter order. They must share a shaft model and request grip arc scales
of 1, 1, 1.12 and 0.88. The speed variant must achieve 124.9 to 125.1 mph
when solved.

## Geometry and Synchronization

Implement `project(bundle, sample) -> Pose` with the model's forward
kinematics. Use one orthographic camera for all runs, with right and up
positive in metres. Supply at least three shaft stations from grip to head,
a continuous body polyline and optionally the projected grip force in N.
Keep station order and count fixed. Use a common origin. Generalized
coordinates alone do not describe the model geometry. Never substitute a
straight shaft for missing samples.

Address, top, impact and finish fall on frames 0, 60, 96 and 120 at 30 fps.
The display interpolates projected coordinates and signed loads linearly
in phase between events. If impact is last, the final pose holds. Bars show
projected force magnitude and maximum absolute joint torque in N m, each
scaled across all displayed frames and runs. Use the source data for
physical timing and peak measurements. A failed solve has no geometry or
load overlays. All five clips must decode completely before publication.

## Acceptance

Any fixture marks the entire set `FIXTURE DATA`. Other previews carry
`PREVIEW ONLY`. For live delivery, pass an `approve` callback that checks
the exact bundle content digest against independently verified solver
evidence for all six physics gates. Only a literal true result for each
loaded solver bundle removes the mark. The caller owns that evidence and
the model projection. The renderer cannot verify either independently.

Run `python -m pytest tests/unit/swing_comparison/test_variation_preview.py`
to check timing, shared scales, failed solves, signed torque reversal and
composite quadrants. These synthetic tests do not validate a live swing.
