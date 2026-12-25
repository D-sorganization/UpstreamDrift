# Forces and Torques for a New Best Match

A kinematic best match has joint angles but no kinetics. Run the kinetic match
whenever a new best match is produced, so its joint torques, ground forces and
hand-on-club force are available for renders, the ZTCF/ZVCF split and club
fitting (#15685).

## The Command

```bash
MUJOCO_GL=egl python3 -m src.shared.python.motion_matching.kinetic_match \
    <kinematic_bundle.npz> <kinetic_bundle.npz>
```

The output bundle is the input with its efforts filled in. Next to it,
`<kinetic_bundle>.kinetic_receipt.json` records the settings, the peaks, the
root-residual window and a plausibility verdict. Settings live in
`src/config/kinetic_match.json`; pass `--settings <file>` to try others. Keep
private bundles and their outputs outside the repository.

## Feedback Tracking Through Impact

For a forward run on the model embedded in the fit, use the same command
with `--method feedback_tracked_dynamics`. Use a Stiff-chain bundle to
simulate shaft deflection. A rigid input remains rigid. The computed-torque
controller tracks the filtered target and records the simulated states,
including passive coordinates. The settings and gains identify one choice
in the closed-loop null space. This run does not minimize effort.

The full-run tracking series compares the simulation with the filtered
target. For a fit carrying `impact_time_s` in seconds from its first frame,
`tracking_error.through_impact` separately compares the simulated states
with the **unfiltered** fit in spec order. It includes the exact impact
errors and maxima from time zero through impact. Both trajectories are
linearly interpolated at the union of their sample times and impact.
Between knots the joint and translation errors are linear, so their norms
reach a maximum at an endpoint; the pelvis rotation error is sampled at the
knots. The configured bands are 0.20 rad for the largest absolute joint
error over the actuated joints, 0.10 m for the Euclidean pelvis
translation error and 0.20 rad for the pelvis rotation error, the geodesic
angle between the two pelvis orientations. Missing impact yields a null window. An impact
outside either trajectory is invalid.

Passive coordinates (a flexible shaft, listed in `shaft_coordinates`) have no
actuator, so the controller cannot track them and their bend is a result of
the run. They are left out of the joint band. `passive_max_abs_rad` reports
their largest departure from the target beside each joint error, and is null
for a rigid model. It has no limit and does not affect the verdict: check it
before using the shaft deflection.

`closure_residual_m` is the largest hand-on-club pose drift that one step
left before the integrator projected it away; it is not the gap in the shown
motion. The largest absolute row of the weld residual is used, which mixes
metres and radians. The projection applies no force, so motion it removes is
not produced by the reported efforts. A drift over `max_closure_drift_m`
(1 mm) is implausible. This is a plausibility limit, not a qualified
tolerance, and the energy the projection changes is not reported yet.

A missed band makes the receipt implausible. Later drift can still fail
the full-run verdict. Peak effort includes every controller hold, timed
from the start of the hold. Passing these checks alone does not establish
that contact and grip forces are physically plausible.

## Inverse Dynamics Allocation

1. Maps the bundle's coordinates to the engine's native order by name. The
   MuJoCo adapter orders coordinates differently from the bundle, and feeding
   bundle order scrambles every result.
2. Low-passes the reference (`cutoff_hz`), projects every pose onto the
   hand-on-club closure (`closure_tolerance_m`) and differentiates it. An open
   weld gives the loop Jacobian root columns as large as the gap, so the grip
   force becomes a fake external moment: the allocator buys root moment with
   grip force instead of reporting a root residual. The receipt's
   `closure_gap_max_m` is the largest gap closed.
3. Projects the velocities and accelerations onto the hand-on-club closure,
   mass-weighted, so that the relative hand-club velocity and acceleration are
   zero. Matched angles do not satisfy the weld exactly; without this step the
   closure force absorbs the inconsistency.
4. Allocates joint torques, ground forces and the closure force by the conic
   allocator: minimum effort, with `regularisation_grip` penalising the
   internal loop force, and any root force it cannot close reported as the
   root residual.
5. Writes the torques back as efforts, in the bundle's order.

## One Solution, Not the Solution

The arms and club form a closed loop, so infinitely many force sets produce
the same motion. The result is one solution in that null space, chosen by the
objective and its weights in the settings. It is not unique and it is not
measured. State the objective with any figure that shows these forces.

## Reading the Receipt

| Field                      | Meaning                                                                                                   |
| -------------------------- | --------------------------------------------------------------------------------------------------------- |
| `verdict`                  | `plausible` when the allocation solved and every peak and residual is within its limit                   |
| `reasons`                  | Each limit exceeded, each failed allocation, with its value                                               |
| `root_residual_window_s`   | Time span from the start where the root residual stays under its limit                                    |
| `peaks`                    | Peak grip force, peak joint torque and its coordinate, peak root residual                                 |
| `closure_gap_max_m`        | Largest hand-on-club pose gap closed before inverse dynamics                                              |
| `max_equilibrium_residual` | Consistency of the allocation; must stay under `max_equilibrium_residual`                                 |
| `allocation_success`       | The allocator's own flag; `false` makes the receipt implausible                                           |
| `failed_frames`            | Count of frames the solver did not solve, and the time of the first one                                  |

`allocation_success` and `failed_frames` belong to the inverse-dynamics
receipt only. A run with any unsolved frame writes no bundle and no receipt
file, because the allocator returns the zero iterate there, which is no
solution. `kinetic_match()` raises `AllocationFailedError` (a `ValueError`)
naming the count and the first failed time; its `receipt` attribute is the
`implausible` receipt. The CLI logs that verdict and its reasons. It exits
non-zero for any implausible receipt.

The allocator already fails a frame whose equilibrium residual reaches its own
`1e-4` bound, so `max_equilibrium_residual` is a cross-check on that flag: its
reason appears beside the failed-allocation reason.

Render forces only inside the root-residual window, and only from a plausible
result, unless the figure says otherwise.

## Earlier Tracking Trials

Computed-torque tracking of the matched angles in forward dynamics was tried
first (2026-11-23): full swing, downswing only, root regulation, a pelvis
residual and plain PD on the feet. Every variant diverged or drifted 10 to 30
degrees by impact. Inverse dynamics with allocation needs no integration and
reports where the motion cannot be balanced.

## Known Limits

On the current best driver match the pose gap at the weld reaches 28 mm.
Before the pose was closed, the allocation used that gap as a lever and
reported 5 to 14 kN at the grip and 1 to 4 kN m at the lead shoulder from
heel lift. With the pose closed the peaks are 74 N at the grip and 408 N m at
the hip, and the remaining reason for an implausible verdict is the root
residual: 40 to 270 N through impact and about 1.3 kN just after it. That is
support the matched motion asks of the feet that the contact model cannot
give, a kinematic-quality signal for the match rather than an allocation
artefact.
