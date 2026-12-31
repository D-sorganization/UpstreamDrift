# Swing Capture Conventions

How a swing capture becomes [capture manifest v1](../../schemas/swing-report-manifest-v1.json)
(#17824, epic #17822). These are kinematic measurements. They do not qualify a
forward-dynamics model or score a swing.

## Usage

```python
from src.shared.python.reporting.swing_report.capture import load_capture
from src.shared.python.reporting.swing_report.capture_manifest import analyze_capture

capture = load_capture(path, landmarks, context)
analysis = analyze_capture(capture)
analysis.manifest.to_dict()
```

| Source              | Entry Point                                             | Provenance |
| ------------------- | ------------------------------------------------------- | ---------- |
| `.c3d`, `.trc`      | `load_capture` or `capture_from_markers`                | `measured` |
| 3-D video keypoints | `load_capture` or `capture_from_keypoints`              | `fitted`   |
| MuJoCo best fit     | `mujoco/python/swing_capture.py`, `capture_from_mujoco` | `fitted`   |
| `.rw3`              | `load_capture` raises `UnverifiedRW3SchemaError`        | none       |

The caller declares landmark names, Address, Impact, the plane window and the
largest orientation error. None of these is guessed. The club must be tracked,
because Top and P6 come from the shaft.

## Frames and Units

The world is Z-up, in metres and seconds. Segment axes are X anterior or volar,
Y proximal or up, Z toward the subject's right in the anatomical position. The
club has Y from head to grip. The manifest reports degrees, deg/s, mm and ms.

## Calculations

- **Angular velocity:** one world vector per segment from rotation increments,
  `omega_hat = R_dot R^T`. Euler angles are never differentiated.
- **Sequence:** `norm`, `global_z`, `axial_roll` and `fsp_normal` are projections
  of that one vector. Axial roll is not a sequence measure. Peaks are searched in
  the downswing direction between Top and Impact.
- **Swing plane:** least-squares plane through the clubhead path in the declared
  window, with its normal along the club's downswing rotation.
- **Top:** last reversal of the club's `fsp_normal` rate before Impact.
- **P6:** last downward pass of the shaft through horizontal after Top.
- **Wrist and forearm:** ISB (Wu et al. 2005) intrinsic `ZXY`. Wrist rates
  resolve the relative angular velocity on the joint axes. The helical rate is
  its magnitude, so it is unsigned.
- **X-Factor:** `horizontal_projection` compares lateral axes in the horizontal
  plane; `cardan_axial` is the ISB axial angle of the thorax in the pelvis.
  Stretch is the peak from Top to P6 minus the value at Top, in one convention.
- **Shaft:** flexible-shaft tip deflection at Impact in the club frame, always
  `fitted`. Lead is positive with the head ahead; toe-up is positive.

## Bounds

Bounds are first-order limits for a segment orientation error of at most `u`:

| Quantity                       | Limit                                                                |
| ------------------------------ | -------------------------------------------------------------------- |
| Middle Cardan angle            | `2u`                                                                 |
| Outer Cardan angles            | `2u / cos(middle angle)`                                             |
| Horizontal X-Factor            | `u` over each lateral axis's horizontal length                       |
| Segment rate, uniform sampling | `u / dt`                                                             |
| Peak timing                    | every frame within the rate error of the peak, never below one frame |

Unfiltered captures give wide rate and timing bounds. Filter first and declare
the error of the filtered orientations.

## Limitations

- Top and Impact are treated as exact. Their error is not in the bounds.
- Soft-tissue movement and landmark calibration count only through the declared
  orientation error.
- Peak order, its three-way check and deceleration are in `analysis.sequence`.
  Manifest v1 has no field for them; the
  [swing report](swing_report_comparison.md) carries the order.
- Validation uses synthetic motion only. No real capture has been assessed.

## Reproduction

```bash
python3 -m pytest tests/shared/reporting/swing_report/test_capture.py
python3 -m pytest tests/shared/reporting/swing_report/test_capture_manifest.py
python3 -m pytest tests/unit/biomechanics/test_conventions.py
python3 -m pytest tests/unit/biomechanics/test_x_factor_conventions.py
python3 -m pytest tests/unit/anatomical_angles/test_wrist_release.py
```
