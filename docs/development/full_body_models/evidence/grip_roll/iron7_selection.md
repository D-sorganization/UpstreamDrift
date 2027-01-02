# 7-Iron Grip Selection

Issue #13758 closed before both clubs had the selected grip. For #13757
the lead hand uses `hand_to_euler(HandAngles(15, 40, 0))` in degrees.
The trail hand uses `trail_grip_euler(lead, 15)`, including its sagittal
mirror. Reading the mirrored triple as a left hand gives misleading angles.
These are owner inputs. The setter's standard "refitted per capture"
provenance suffix denotes receipt application here. No capture was fitted.

For each side compare extrinsic xyz rotations by the magnitude of the
rotation vector of the recorded transpose times the target. The 3° limit
is unchanged. The original driver errors were 0.00147° and 0.00003°.
The 7-iron errors fell from 43.235° and 76.976° to zero within rounding.

![Synthetic Grip Comparison](iron7_grip_comparison.png)

The four panels project the parent specs' MuJoCo shorts-preset grip,
shaft and hand mesh triangles along local +X onto YZ at the same scale,
centered on the grip. The synthetic address comparison fixes the wrist
frame. It does not solve a world-space address or verify contact.

## Wrist Limits and Prior Sensitivity

The synthetic receipt uses 101 equally spaced samples from 0 to 2π.
Forearm, cock and flexion coordinates in degrees are 45 sin(t),
20 sin(2t) and 35 sin(3t). Hold physical hand orientation fixed using
`refit_wrist_zero` and count samples outside any committed coordinate
range. Lead violations rose from 0 to 20, trail from 0 to 64.
Peak flexion-axis excess reached 9.1545° and 43.6534° respectively.
These results do not qualify a captured swing or forward dynamics.

For the two synthetic limit poses in `test_synthetic_prior_tradeoff`,
the unpenalized RMS range excess and geodesic distance to anatomical
neutral trade off as follows. The fitted set spans 0.895°.

| Prior Weight | RMS Excess (°) | Neutral Distance (°) | Set (°) |
| ---: | ---: | ---: | ---: |
| 0 | 0.0965 | 7.800 | −0.0005 |
| 0.001 | 0.0967 | 7.782 | −0.0006 |
| 0.1 | 0.9821 | 2.263 | 0.8945 |

Flat residuals give no basis to select a weight. The sweep rejects that
case. Production defaults and set tolerance remain undecided.

## Reproduction

From the repository root with the pinned Tools tree initialized, run

```sh
models=docs/development/full_body_models
python -m scripts.set_spec_grip_rotation apply "$models/evidence/grip_roll/iron7_owner_grip.json" "$models/full_body_spec_anthro_iron7.json"
python scripts/generate_golfer_reference_specs.py
python -m pytest -qs tests/unit/motion_matching/test_grip_neutral_regression.py tests/unit/motion_matching/test_grip_fit_dbc_13757.py
```

## Clubface Replay

A joint vector is relative to the wrist frames of its fitted model. Changing
the lead grip changes the club orientation at fixed wrist coordinates. The
OSV-8 and OSV-10 checks therefore use the scaled model stored beside each
swing, verified against its recorded SHA-256. The 2° address and 5° tracking
limits still apply. This replay does not qualify a new grip against a capture.

Run the synthetic face checks with
`python -m pytest tests/unit/model_appearance/test_clubface_square_at_address.py -k "current_grip or face_fk_uses"`.
With all coordinates zero except lead wrist X and Y inputs of 0.12 and
−0.18 rad, the rendered normal must agree with the current model's world
clubface vector within 1°. This checks mesh alignment, not swing tracking.
