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
