# Whole-Swing Torque Optimisation

Improve the joint torques of the [forward swing demo](FORWARD_DEMO.md) over a
whole window of the swing, with the same model and the same hard torque limits
(#18585).

```sh
python -m src.shared.python.motion_matching.torque_optimisation BUNDLE.npz IMPACT_STEP OUT --strength 1 --start 700 --seeds 0 1 2 --iterations 12 --workers 16 --intervene RWInputX,RWInputY=0.5
```

`--start` is the first step that may change; earlier torques keep their
starting values. Seed 0 starts from the greedy demo torques and every other
seed from a smooth random disturbance of them. `--warm FILE.npz` continues from
an earlier schedule. `OUT` must be outside this public repository. It receives
`summary.json`, `optimised.npz`, `intervention.npz` and one `seed_N.npz` per
start, rewritten after each accepted iteration, so a stopped run can go on.
Exit code 1 means a reported swing stopped before impact.

## Why It Helps

The demo chooses each torque for the acceleration wanted at that moment. When
strength runs out late in the downswing, it is too late to recover. The
optimiser sees the whole window, so it can move earlier and use other joints.

## Method

States are 47 coordinates and 47 rates (rad, m, s). Controls are the 41
actuated torques (N m), held for one 1 ms bundle step of eight RK4 substeps.

The cost is the mean over the window of squared scaled errors, plus the same
errors once more at impact with two extra clubhead terms:

| Term | Error that costs one unit |
| --- | --- |
| Joint and pelvis rotation | 0.035 rad |
| Pelvis translation | 0.035 m |
| Coordinate rate | 5 rad/s or m/s |
| Clubhead position | 0.03 m |
| Joint range excess | 0.0175 rad |
| Clubhead position at impact | 0.03 m |
| Clubhead velocity at impact | 1 m/s |
| Torque, as a fraction of strength | 2 |

Range excess counts from the declared range or the target's own extreme,
whichever is wider. These scales are choices, not measurements.

Each iteration is control-limited differential dynamic programming:

1. Difference the constrained acceleration at every step and integrate the
   linear model exactly over the step (matrix exponential).
2. Sweep backward with a Gauss-Newton cost. A projected Newton solve keeps every
   torque inside its limits and gives a feedback gain for the free joints.
3. Integrate 16 trial swings (four dampings, four step sizes) and keep the
   cheapest if it lowers the cost.

The search uses a faster copy of the plant's equations, and a test holds it to
the plant. The result is then followed with feedback on the plant itself, and
the torques used are replayed there as a fixed schedule. `optimised` in
`summary.json` is that replay: nothing corrects it. `start` is the same replay
of the starting schedule. `intervention` keeps the feedback, so its difference
from `optimised` is a closed-loop effect. The report fields are those of the
demo; `method` names the kind of replay, and unmet acceleration is empty because
no acceleration is demanded.

## Limits

- The fixed schedule reproduces the motion only for this model, start state,
  integrator and arithmetic. The open-loop swing is unstable, so a small
  difference in any of them makes it diverge.
- The solver finds a local optimum. Several starts agreeing is evidence, not
  proof, that no better swing exists.
- The torques are one answer among many and do not identify what a golfer did.
- Limits stay fixed population values, some assumed, and do not depend on speed
  or posture. Torque may change fully from one step to the next, which muscle
  cannot do.
- Joint ranges carry a cost and are not hard limits.
- Ground forces are not checked against measurements. There is no ball.
