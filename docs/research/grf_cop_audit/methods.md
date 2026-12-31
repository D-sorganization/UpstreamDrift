# Auditing a Paired Swing

Run `python -m scripts.audit_grf_cop swing.npz --output grf_audit` from the repository root.
For a recorded input the CSV includes every sample. Use an output directory dedicated to the report.

## Recording Contract

Save one NumPy archive with these four numeric arrays. Calibrate and synchronize the
instruments before export. Use a right-handed, Z-up frame with a fixed common
origin on the plate plane. Transport each moment to that origin before summing.
The audit assumes the same sensing plane and clock for both streams.

| Key | Shape | Meaning |
| --- | --- | --- |
| time_s | (T,) | Increasing seconds, uniform to one part per million |
| body_weight_n | scalar | Positive golfer weight in newtons |
| plate | (T, 2, 6) | Ground-on-golfer measured wrenches, left then right |
| model | (T, 2, 6) | Model predictions in the same order |

Each wrench stores Fx, Fy, Fz in N followed by Mx, My, Mz in N m.
Use finite values and nonnegative vertical loads. Represent flight by zero wrenches.
Vertical-only hardware cannot supply all six channels.

## Reading the Comparison

The shared raw contact gate engages at the greater of 20 N and 3% of body weight,
releases at the greater of 10 N and 1.5%, and uses 15 ms dwell. Low raw loads
break filtering immediately. The second-order Butterworth runs forward and backward
on all six components within each stance (about 22.4 Hz design for an 18 Hz target).
Use a sample rate of at least 50 Hz. Short spans retain raw values and carry a
fallback reason. Filtered CoP also requires filtered load above the release floor.

CoP is (−My/Fz, Mx/Fz). The total uses summed moments and loads, so each foot
contributes in proportion to its load. RMS force error includes flight. Planar RMS
uses paired positions only. No absolute pass threshold or hull clipping is applied.

The [example](README.md) uses the [driver bundle](../../development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz)
and its calibrated support height. It compares two state histories under the same
contact law. Agreement cannot establish hardware accuracy or open-loop stability.
The repository's public driver and iron C3Ds contain no plate channels.
Hardware comparison remains deferred under #13082 (DV-13061).

Run `python -m pytest tests/unit/force_plates/test_swing_audit.py` to check
hand-calculated residuals and verify that smoothing preserves a 17-sample shift
by both cross-correlation and peak location while attenuating 80 Hz noise.
