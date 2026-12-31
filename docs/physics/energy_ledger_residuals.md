# Energy Ledger Residuals

The engine-independent `energy-ledger/1.0.0` audit compares each sample
with both its predecessor and the initial step. All scalar energy channels
are in joules. Work and dissipated energy are cumulative. A consistent
choice of potential datum cancels. The residual is

$$
R = \Delta K + \Delta U - \Delta W_{act} - \Delta W_{ext} + \Delta D .
$$

Compute each channel difference before summing with `math.fsum`. Forming
absolute mechanical energy first hid a 1 J change at a baseline of
$10^{20}$ J and could overflow even when the change was representable.
Compare the largest absolute step and cumulative residuals with the given
tolerance. A decrease in dissipation exceeding that tolerance also fails.

For momentum, the adapter must supply a consistent inertial frame and a
common moment reference. Integrate force (N) and torque (N·m) over each
interval in seconds using the half-weighted endpoints. Compare both step
and cumulative impulse with the corresponding momentum change. Use
`math.hypot` for the vector residual norm in N·s or N·m·s. Any non-finite
residual fails the audit and the affected metrics become `UNAVAILABLE`.
This conservative check can reject an overflowing intermediate even if
higher precision could recover the result.

Run `python3 -m pytest tests/unit/physics/test_energy_ledger_contract.py`.
The synthetic cases include analytic free fall, a driven pendulum,
constant large forces and isolated energy leaks. No fitted parameters or
measured trajectories are used. The default absolute thresholds remain
$10^{-9}$ in each quantity's units. The audit cannot recover variation
already rounded away within an input channel.
