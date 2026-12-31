# Passive Wrist Moment in the Hand-Path Plane

## Geometry and Inputs

The shallowing helper models the club as a point mass at its centre of
mass (CoM). Place the origin at the wrist and take the upward unit normal
$n$ from the hand-path plane. For a wrist-to-CoM vector $r$ in metres,
the signed moment arm is $h=r\cdot n$. The in-plane rotation radius is
$R=\lVert r-hn\rVert$. When the wrist lies on the fitted plane,
`compute_club_com_offset` gives $h$ directly. Otherwise subtract the
wrist's signed plane offset from the CoM's.

Pass $R$ as the required keyword `in_plane_radius_m`. The former three
arguments cannot establish this distance. Measure both lengths in the
same frame at the same instant. No fitted coefficient or assumed club
length enters the calculation.

## Moment About the Wrist

For $R>0$, let $e=(r-hn)/R$ point radially outward. In a frame rotating
about $n$ through the wrist at angular speed $\omega$ in rad/s, the
centrifugal force on mass $m$ in kg is $F=m\omega^2 R e$. Its line of
action passes a perpendicular distance $|h|$ from the wrist. Taking the
moment gives

$$
r\times F=(R e+h n)\times(m\omega^2 R e)
         =m\omega^2 R h\,(n\times e).
$$

The function returns the component along $n\times e$ in N·m. Reversing
the offset reverses this component. Reversing the angular velocity leaves
it unchanged. At zero radius the force vanishes and the helper returns
zero without constructing $e$.

This instantaneous estimate isolates one rotating-frame contribution.
It omits wrist translation, angular acceleration, gravity and distributed
club inertia. It cannot predict face closure or identify active wrist
torque. The swing-plane classifier uses the offset extrema and checks
the moment for finiteness.

## Reproduction and Acceptance

Issue #18172 identified that $m\omega^2 h$ has units of force. For the
synthetic case $m=0.3$ kg, $|\omega|=30$ rad/s, $R=0.6$ m and $h=0.1$ m,
the former calculation returned 27. The radial force is 162 N, giving
a moment of 16.2 N·m. Doubling both lengths must quadruple the moment.

Run `python -m pytest tests/unit/shared_python/test_passive_squaring.py tests/unit/shared_python/test_hand_path_plane.py`
to compare against the vector cross product, check both signs, and verify
classification and invalid-input handling. These synthetic checks establish
the arithmetic only. No experimental calibration or forward simulation
was performed.
