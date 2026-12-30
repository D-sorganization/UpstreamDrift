# Frozen Grip Wrench Manifest

[grip_wrench_manifest](../../src/shared/python/biomechanics/grip_wrench_manifest.py)
validates one Preset 10 frame or still. The caller supplies the frame index,
a world-space grip origin O in metres, a signed release axis and four
independent net loads with proposed left and right hand allocations.
Each hand acts **on the club** at its own contact point. The points must
match across all four evaluations at the same achieved state.

## Gravity and Control

[The simulation backend](../../src/shared/python/simulation_backends/hand_force_split.py)
includes gravity in canonical ZTCF drift. For the three-term display, supply
the gravity-only contribution G and the remainder D = ZTCF − G at that
state. With control C = ZVCF, check both halves of the wrench equation
W_full = W_D + W_C + W_G. Passing the original drift as D counts G twice.
Gravity here denotes the hand-load contribution under the same sign
convention as the other terms. Integrated trajectories cannot be summed
this way.

## Reconstruction and Acceptance

Transport each net moment from P to O using M_O = M_P + (P − O) × F.
For each allocation, sum both forces and compare the net moment with
Σ (P_hand − O) × F_hand + Σ τ_hand. Transport the contact term separately
to preserve it even when a much larger free couple rounds it out of the
total. Project M_O onto the normalized release axis for the signed
release moment. Reversing the axis reverses this scalar.

The caller supplies finite, nonnegative absolute Euclidean limits in N
and N·m. Each allocation and the decomposition must pass both limits.
A missing free torque is unknown. Supply an explicit zero only when known.
Every record carries both limits, the residuals, each hand, the allocation
solver or measurement method, and the declared origin and axis.
Only the full load may be declared measured. Every counterfactual split
is modeled. The solver choice can change individual hand forces while
preserving their net load, so closure alone cannot identify the split.

## Reproduction and Limits

Run `python -m pytest tests/unit/biomechanics/test_grip_wrench_manifest.py`.
The synthetic example applies +4 and −1 N along y at x = 2 and 0 m.
At x = 0.5 m the force moment is +6.5 N·m about z. A +3 N·m couple
raises the total to +9.5 N·m. The negative z release axis yields −9.5 N·m.
The tests also reproduce double-counted gravity and loss of the contact
moment when subtracting a large couple from a rounded total.
The producer remains responsible for synchronized input and calibration.
These checks establish algebraic consistency only.
