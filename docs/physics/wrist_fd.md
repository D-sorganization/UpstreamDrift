# Bounded Wrist Tracking

Issue #18298. This is feedback-assisted FD. A held-effort replay tests the
integrator separately. Neither result establishes an FD advantage over ID.

## Inputs and Calibration

Pass a validated #18322 contract's time_s and channel("q").target in spec
order to same_input.reference.generate_tracked_bundle with
TrackingOptions(wrist_limits=limits). Preserve receipt_sha256 in provenance.
The existing KKT tracker derives rates from that spline. This path does
not yet optimize the full covariance-weighted q, qdot, COM and clubhead cost.
Use a continuous fitted clock across blur and occlusion. Never restart the
controller or insert a pose reset at impact.

WristLimits takes unique actuated wrist coordinate names, symmetric per-axis
motor torque (N m), motor slew (N m/s), passive torque (N m), internal
impulse (N m s) and a source identifying the calibration. These are caller
inputs. There are no physiological defaults. For #18323 supply a passive
callback selecting signed flexion, deviation and pronation triples from
the full state, calling passive_wrist_torque with the sourced envelope and
parameters on radians and rad/s and returning moments in the requested
coordinate order. Omission models zero additional tissue torque. Exclude
any tissue contribution already modeled by the plant.

## Calculation and Refusals

With hold duration h = 0.001 s / effort_holds, passive torque p, requested
total u and last motor command a (initially zero), project u − p onto the
intersection of [−T,T], [a − hS,a + hS] and [−J/h − p,J/h − p].
Reject an empty intersection or excessive passive torque. RK4 holds the
result plus p across the substeps. The bound J limits the internal joint
impulse, excluding external ball impulses, coupling and constraint reactions.
It does not certify whole-body angular momentum conservation.

Call wrist_report on plant.grip_analysis(q,v,tau) for a held sample.
Report world force (N) and moment (N m) about the grip midpoint first.
The #18294 linear programs minimize and maximize each hand free moment
subject to sum F = Fnet and sum (r cross F + M) = Mnet, with symmetric
component caps. These marginal intervals cannot be combined arbitrarily
or interpreted as measured anatomical torques.

## Synthetic Verification

Run python -m pytest tests/unit/motion_matching/test_wrist_fd.py.
For the 2 kg m² inertias, two 1 ms holds per step, 100 N m/s slew and
0.0006 N m s impulse cap, require a 0.6 N m peak and angular momentum
increments equal to summed impulses through a 50 ms observation gap.
The initial test failed on the missing module. Real swing stability,
calibrated tissue response and native impact validation remain open.
