# Directional Torque Authority at a Fixed State

At fixed pose, velocity and contact mode, the engine supplies the point Jacobian
$J_{head}$ and torque response $HB$, with $H=M^{-1}P_c$ per AffineDrift
`NOTATION.md` at `8de819583`. The baseline $a_0$ includes the drift and
kinematic bias. The acceleration change is $G u$, where $G=J_{head}HB$.
Both the unit direction $d$ and the target $r=a_d-a_0$ use the Jacobian frame.
Supply metres, seconds and N m. The caller owns state consistency and calibration.

For column $g_j$, leverage $l_j=d^Tg_j$ is in m/s² per N m. Alignment is
$l_j/\|g_j\|$, reported as zero for a zero column. Independent torque intervals
must include zero. The sum of $\max(l_j u_j^-, l_j u_j^+)$ gives the support
of the reachable zonotope in m/s². For comparison, the unit torque ball maps
to an ellipsoid with radii given by the singular values of $G$ and support
$\|d^T G\|_2$. Orthogonal joint basis changes preserve block spectra.
An axis-aligned torque box generally changes under such a reparameterization.

Repeat a joint name for its axes. Selection ranks single-joint residual norms
with ordinary and box-bounded least squares. It searches joint subsets by size
and input order until the residual meets the supplied absolute tolerance in m/s².
A full-fit gap $v=r-Gu$ proves infeasibility only if the box support along
$v$ is below $v^T r-\mathrm{tolerance}\,\|v\|_2$. Otherwise check smaller fits.
An empty tuple means zero torque suffices. An unreachable target returns
`None`. Search is exponential and raises on budget exhaustion. The separate
effort fit minimizes $\|Gu-r\|^2 + \lambda\sum_j (u_j/s_j)^2$ by augmenting
the bounded least-squares system, where $s_j$ is the larger absolute limit.
Locked axes stay zero. The positive penalty has squared acceleration units.

Run `python -m pytest tests/unit/engines/test_directional_authority.py` to
check the signed two-link example, LP agreement, invariance and inverse fits.
These are synthetic checks. Contact feasibility, real-swing thresholds and
impact-speed effects require the separate engine and protocol work in #17553.

## Pinocchio Hard Contacts

Pinocchio's `contact_derivatives.contact_authority` (#17550) takes a normalized
pose, frame origin and `TorqueTask` (load columns $B$ in tangent order, joint
names, torque bounds and world direction). Use `ContactState` with `free` and
zero rows or `hard` for sticking contacts. Each block of $C$ maps velocity
to two orthogonal tangents and the outward normal (m/s). Supply consistent
baseline reactions (N) and one nonnegative Coulomb coefficient per contact.
Soft contact and mode switches are excluded.

For $M=LL^T$, take the thin SVD of $CL^{-T}=U D V^T$. With $Y=L^{-1}B$,
the retained directions give $HB=L^{-T}(Y-VV^TY)$ and the minimum-norm
reaction increments $R=-U D^{-1}V^TY$. Report retained rank and condition
(largest over smallest retained singular value, one for free motion).
For each column $j$, divide the maximum absolute error across $CHB$ and
$MHB-C^TR-B$ by $\max(1,\|B_j\|_\infty)$ in SI coordinates. Report the
largest ratio. The world translation Jacobian gives $G$.

Bound baseline plus $Ru$ over the torque box by componentwise intervals.
Require a nonnegative minimum normal force and a worst-case tangential norm
within its friction limit. This can reject feasible correlated loads or
alternative distributions of redundant reactions.

Pass the threshold file and its trusted SHA-256 separately. Under
`pinocchio_contact`, singular values relative to the largest are dropped
at or below `drop_relative` and kept at or above `retain_relative`.
Intermediate values, an all-zero hard constraint, or residuals above
`residual_relative` stop the calculation. The Stage 1 AffineDrift file
pinned at `426abe0d25c75b036a52dca319cd28859f1de847462e8a9070ecec42c76aaa91`
lacks these fields. Its pulse tolerances cannot authorize this calculation.

Run `python -m pytest tests/unit/engines/pinocchio/test_contact_authority.py`.
The adjacent JSON is synthetic. Compare against a direct block solve and
Pinocchio torque differences at ±0.5 N·m. A 2 N preload lost normal support
before testing friction, so the isolated friction check uses 4 N. MuJoCo
parity covers only the matched free hinge. No swing calibration is implied.

## Synthetic Swing Atlas

Use [export_atlas](../../src/engines/common/swing_atlas.py) once per fixed
pulse protocol. Supply verified hard-contact boxes or free motion and matching
world-frame axes at each normalized phase. For each swing and trunk variant
rank unit hinge Jacobian column lengths (perpendicular arm in m) in descending
order with average ties. Keep the signed [pulse sensitivity](torque_pulse_sensitivity.md)
and use paired valid axes for Spearman correlation with authority. Constant
or insufficient samples yield null. A failed pair retains its exclusion reason.

Supply the matched frozen velocity response per unit torque for the same pulse
width and functional. The contour field is $|S_j/S_{frozen}|-1$ (null for
zero denominator). Levels follow AffineDrift Stage 1 at `f1e7af2448`.
Support uses the certified box and unit torque ball above. The inverse map
uses the declared tolerance and penalty. Realized vectors are $g_j\tau_j$.
No empirical verdict, tracking validation or swing calibration follows.

Run `python3 -m pytest tests/unit/engines/test_swing_atlas.py` for exact
unit-inertia recovery and byte-identical replay under reordered frames.

## Stage-1 Thresholds and Rank Comparison

The [upstream pin](../../src/config/directional_torque_authority_preregistration.json)
matches AffineDrift's Stage-1 checker. The adjacent thresholds file is a
byte-for-byte copy of the [preregistered artifact](https://github.com/D-sorganization/AffineDrift/blob/f1e7af2448416c40e11af7810d1736dda1377850/data/research_protocols/directional_torque_authority/thresholds.json).
The loader verifies its SHA-256 before reading contour levels. Impulse bands
in N m s cannot calibrate acceleration residuals or contact tolerances.

Declare `data_kind` as `synthetic` or `recorded`. The latter requires a local
UpstreamDrift repository. Before consuming frames, the exporter checks Git
ancestry and reads the exact manifest at the declared protocol revision.
The earlier Stage-1 revision `6bdda4fac` lacks the manifest. AffineDrift must
register a revision containing it before empirical use. The check does not
grant publication approval.

Within each swing, trunk and phase, compare Spearman correlations of signed
sensitivity with authority and with geometric arm on identical paired axes.
The headline counts frames above, tied with or below the null, undefined
comparisons and negative authority correlations. These are descriptive
counts with no inference about significance. Reproduce with
`python3 -m pytest tests/unit/engines/test_torque_preregistration.py`.
