# Forward Swing Demo

Drive the full-body MuJoCo model through a swing with joint torques, then repeat
it with one change (#18585).

```sh
python -m src.shared.python.motion_matching.forward_demo BUNDLE.npz IMPACT_STEP OUT --strength 1 --intervene RWInputX,RWInputY=0.5
```

Inputs are a same-input bundle with a target motion and the impact step, as in
[the shooting audit](SHOOTING_AUDIT.md). `--strength` multiplies every torque
limit. `--intervene` scales the strength of named joints on top; 0 switches a
joint off. `OUT` receives `summary.json`, `baseline.npz` and
`intervention.npz`, and must be outside this public repository. Exit code 1 means a
case stopped before impact. That case keeps its completed part and its impact
metrics stay empty.

## What Already Existed

- #18050 has a contact-only plant and an audit of fixed torque schedules, which
  diverge before impact because nothing corrects them.
- #17904 has range and strength gates and a one-step solver, not a full swing.
- `kinetic_match` tracks a full swing but projects the state onto the grip each
  step and does not bound torque.

The shortest honest path joins the plant, the tracker and hard torque bounds.

## Method

The tracker requests actuated accelerations once per 1 ms bundle step. With the
plant's affine response `A tau + b`, the torque minimizes
`|A tau + b - wanted|² + (0.01)² |tau / strength|²` inside hard bounds (SciPy
BVLS). Torque is in N m and acceleration in rad/s². It is held for eight RK4
substeps. There is no pelvis actuator, helper force, grip projection or ball.

## Reading the Result

`summary.json` reports tracking error, impact speed, torque against the
unmodified limit, range excess beside the reference's own, and residuals. The
root residual only checks the solver. Ground forces stay `unverified`.

## Limits

- Feedback corrects an intervention as the swing unfolds, so the difference from
  baseline is a closed-loop effect, not an open-loop one.
- Limits are fixed population values and some are assumed. A strength above 1
  is a modelling assumption and must be stated with any result.
- Torques are one least-effort choice among many that the closed arm loop allows.
- Joint ranges are reported, not enforced.

Next: an animation, then limits that depend on speed and posture (#18030).
