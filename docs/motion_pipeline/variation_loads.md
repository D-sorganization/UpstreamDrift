# Swing Variation Loads

Call `swing_comparison.variation_loads.with_inverse_dynamics(bundle, spec_bytes, rates, accelerations)`
with a solved, unloaded fixture or solver bundle and its MuJoCo chain specification.
Use the solver's original SI derivatives in native DOF order, one row per sample.
Body positions follow specification order with passive joints removed. Shaft positions
follow the chain coordinate list. Callers must supply the same model and time grid.
The function preserves the input specification hash and fixture status.

## Allocation and Interpretation

For each pose the adapter computes `M a + b`, including shaft springs and dampers
in the bias. Clarabel solves `Sᵀ τ + Jwᵀ λ + Jfᵀ f = M a + b` without root slack
or shaft actuators. The grip weld must close in pose, rate and acceleration.
Only touching or penetrating heel, forefoot and toe spheres can carry force.
All six spheres must belong to the matching left or right calcaneus.
Each force at the sphere bottom lies inside the specification's static Coulomb
cone on horizontal ground. Maximum absolute balance and cone errors are 1e-6 in SI.

The `minimum_effort_coulomb_v1` objective minimizes squared native actuator
torques plus 1e-4 times the squared weld and contact components in SI.
These weights select one possible split. Both hands and both feet are
`model_dependent`. The ground vectors sum the forces in N under each foot.
Hand wrenches use world axes and [force in N, moment in N m] about the same
club-side weld point in metres. The closing hand applies the negative multiplier
less its welded solids' inertial and gravity load. The holding hand supplies the
remainder of the bare base and each moving link's Newton–Euler demand, including
the head. The model excludes ball impulses, sliding laws and strength checks.

## Reproduction and Limits

Run `python -m pytest tests/unit/swing_comparison/test_variation{,_loads}.py`
in Bash with MuJoCo and Clarabel. The synthetic driver at −1 m/s² balances both
whole-body and bare-club forces. At +1 m/s² the same stance cannot support
the load. Infeasible frames yield a failed bundle without samples, events or
speed. Previews retain null shaft and load channels. These fixtures establish
numerical behavior only. Full-swing realizability remains a separate check.

Using #17874 at `e661453b0e` with its synthetic translation and original
solver derivatives, all ten samples at 0.18× retained loads through a JSON
round trip. At 1.2×, frame zero failed force balance and no samples survived.
