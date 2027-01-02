# Forward Swing Demo

Drive the full-body MuJoCo model through a swing with joint torques, then repeat
it with one change (#18585).

```sh
python -m src.shared.python.motion_matching.forward_demo BUNDLE.npz IMPACT_STEP OUT --strength 1 --intervene RWInputX,RWInputY=0.5
```

Inputs are a same-input bundle with a target motion and the impact step, as in
[the shooting audit](SHOOTING_AUDIT.md). `--strength` multiplies every torque
limit and `--intervene` scales named joints on top (0 switches one off). `OUT`,
outside this public repository, receives `summary.json` and one trace per case.
Exit code 1 means a case stopped before impact; its impact metrics stay empty.

Each 1 ms step, the tracker's requested accelerations become torques (N m) that
minimize `|A tau + b - wanted|² + (0.01)² |tau / strength|²` inside hard bounds
(`A tau + b` is the plant's affine response), held for eight RK4 substeps. There
is no pelvis actuator, helper force, grip projection or ball. Ground forces stay
`unverified`.

- Results are `feedback_tracked_dynamics`: an intervention is corrected as the
  swing unfolds, so its effect is closed-loop, not open-loop.
- Limits are fixed population values, some assumed; a strength above 1 is a
  stated modelling assumption. Joint ranges are reported, not enforced.
