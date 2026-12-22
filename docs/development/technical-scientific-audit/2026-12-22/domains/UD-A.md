# UD-A: Shared Physics Core: Ball Flight, Aerodynamics, Impact, Contact, GRF

Findings in this domain: 15 (1 High, 11 Medium, 3 Low).

## Auditor Summary

_Written before independent verification. Where a count or severity here differs from the findings table, the table governs._

This slice is the engine-independent physics kernel: the ball-flight simulators (Rust RK4 kernel, the Python
`EnhancedBallFlightSimulator`, the `flight_models.py` comparison models), the aerodynamic coefficient laws and
atmosphere, the club–ball impact models (legacy rigid/spring-damper, the coupled `rigid_contact` and incremental
kernels), ground-reaction-force analysis, the shaft finite-element model and the momentum/energy ledger.
The core numerics are in good shape: the drag/lift laws agree between Python and Rust to 9 digits, the Rust RK4
flight is converged to 3e-5 m and matches an independent DOP853 solve to 1e-6 m, ISA and moist-air density match
references to 0.05 %, the beam element matrices reproduce `PL³/3EI` exactly, and the legacy impact model conserves
momentum, realises the configured COR at the contact point and never created energy in 4,000 random strikes.
The risks are in the layers wrapped around that kernel. `EnhancedBallFlightSimulator` (used by `ud-sim-mcp` runs
and the golf-simulator adapter) records forces from a different aerodynamic model than it integrates and silently
ignores three configuration knobs; its Monte Carlo mode randomises nothing. The swing→flight pipeline's default
clubhead moment of inertia is ten times the physical value, so off-centre strikes lose a tenth of the ball speed
they should. The legacy impact lever arm uses the opposite horizontal sign from the gear-effect code that consumes
the same offset. Several validators (`validate_cor_behavior`, `PhysicsValidator.verify_energy_conservation`, the
ledger's "joint work closure") cannot distinguish a right model from a wrong one. None of the eight earlier
adversarial-review findings in this slice is fully fixed: two are partly fixed and six are still present.

## Coverage Ledger

- Read in full (≈9,300 LOC):
  `src/shared/python/physics/ball_properties.py` (72), `ball_flight_physics.py` (76),
  `ball_trajectory_analysis.py` (94), `ball_launch_conditions.py` (210), `ball_simulator.py` (476),
  `ball_enhanced_simulator.py` (577), `atmosphere.py` (393), `flight_models.py` (1,089),
  `ball_flight_validity.py` (179) + `ball_flight_validity_settings.json`, `flight_model_options.py` (88),
  `aerodynamics/{__init__,_config,_engine,_environment,_wind,_models,_rust_facade}.py` (≈1,230),
  `impact_model/{types,utils,contact_kinematics,rigid_gear,models,solver}.py` + `README.md` (≈1,640),
  `rigid_contact.py` (354), `incremental_contact.py` (135), `incremental_contact_kernel.py` (341),
  `_friction_laws.py` (81), `ground_reaction_forces.py` (644), `_shaft_fem.py` (494), `_shaft_model.py` (228),
  `_shaft_properties.py` (189), `_shaft_data.py` (109), `_shaft_utils.py` (89),
  `swing_ball_flight_pipeline.py` (633), `src/shared/python/core/physics_constants.py` (330);
  Rust `rust_core/upstream-physics/src/shaft_fem.rs` (250), `contact.rs` (1–380 of 733, the rest is tests),
  `aerodynamics.rs` (1–760 of 1,137), `ball_flight.rs` (1–470 of 834), `rk4.rs` (1–330 of 564),
  `aero_engine.rs` (1–260 of 386), `wind.rs` (1–200 of 411).
- Swept (search / structural read): `momentum_energy_ledger.py` (residual construction read in full, 84–240),
  `physics_validation.py` (93–300), `_terrain_physics.py` (120–232), `src/shared/python/impact/*` (headers),
  `impact_parameters/*` (offset conventions, `flight_report.py` 110–135), `swing_optimizer.py` (presets),
  `swing_state_providers.py` (180–256), `motion_matching/club_shaft_chain.py` (296–420, the FEM consumer),
  `src/api/routes/ball_flight.py` (wind fields), `ui/src/ux/fieldMetadata.ts` (wind help),
  `src/tools/ball_flight_gui/gui.py` (`build_wind_vector`), tests
  `tests/rust_bindings/test_rust_python_numeric_parity.py`, `tests/unit/physics/test_drag_crisis_fit_15443.py`,
  `wind_tunnel_drag_15443.json`, `tests/unit/analysis/test_momentum_energy_ledger_15688.py`,
  `tests/unit/test_enhanced_ball_flight.py` (320–395), `rust_core/upstream-physics/tests/parity_physics.rs`.
- Not examined: `energy_ledger_{contract,evaluator,nullspace_comparison,charts,viewer_linkage}.py`,
  `energy_monitor.py`, `physics_parameters.py`, `rust_kernel.py` (facade), `terrain_*`/`terrain_representation.py`,
  `divot_model`, `mud_ball`, `water_hazard`, `lie_interaction`, `dimple_geometry`, `impact_interval_*`,
  `contact_reaction_decomposition`, `induced_accel_gravity_audit`, `flight_trajectory_export.py`,
  `impact_optimization/**`, `golf_simulator/**` (only its use of `EnhancedBallFlightSimulator` was traced),
  Rust `fsp.rs`, `swing_plane.rs`, `lib.rs` bindings — time budget; none was reached by the defects below.
  Prior docs `docs/development/adversarial_review_remediation_9410.md` and
  `docs/assessments/adversarial_review_2026-04-22.md` were not read (only the 2026-10-16 review was).
- Environment caveats: `vendor/ud-tools` is not materialised in this checkout, so the Tools tree at
  `<checkouts>/Tools` was put on `PYTHONPATH`; the heavy `physics/__init__.py` import chain was bypassed with a
  package stub (`work/UD-A/ud_boot.py`) so submodules import individually; the `upstream_physics` wheel is not
  installed, so the Rust kernel was exercised through a standalone copy of the crate
  (`work/UD-A/rustprobe/`, built against Tools HEAD `tools-core`, not the pinned revision — only `Vector3` is used).
- Executed checks (all scripts in `<audit-workdir>/UD-A/`):
  - `t01_mc.py` — Monte Carlo with density/wind randomisation → 8 identical carries (FAIL, UD-A-03).
  - `t02_enh_consistency.py` — recorded acceleration vs d**v**/dt of the integrated path → up to 20.6 % mismatch (FAIL, UD-A-01).
  - `t03_gusts.py` — gust count over 1,000 s at three step sizes → 821 / 2,550 / 3,587 vs 100 documented (FAIL, UD-A-04).
  - `rustprobe` example `probe` — Rust kernel carry at dt = 0.01 and 0.001 s → 228.937676 / 228.937707 m (PASS).
  - `t04_indep.py` — DOP853 re-integration, Python/Rust coefficient and force parity, ISA and moist-air density vs CoolProp (PASS).
  - `t05_impact.py` — legacy impact: speed/spin sanity, lever sign, COR validator, 4,000-case energy audit (PASS for energy/COR; FAIL for UD-A-05, UD-A-08).
  - `t06_shaft.py` — FEM static and modal checks vs closed forms; load placement; realised damping; modal model (PASS for K/M; FAIL for UD-A-11, UD-A-13).
  - `t07_pipeline.py` — off-centre ball speed vs MOI default; class docstring example; loft parameter (FAIL, UD-A-02, UD-A-14).
  - `t08_flightmodels.py` — `flight_models.py` default vs tight `solve_ivp` tolerances (PASS, ≤ 1 mm).
  - `t09_misc.py` — GRF translation invariance, ledger joint work, energy validator, wind-direction sign (FAIL, UD-A-06/07/09/12).

## Verified Correct

- **Drag-crisis law, Python = Rust.** `cd_dimpled_sphere(1e5, 0.187)` = 0.20820237284771276 (Python) and
  0.208202373 (Rust); Choi et al. (2006) fixture value at Re 1e5 is 0.204 (digitising uncertainty ±0.005).
- **Launch-force parity.** `_python_fallback_total` at 70 m/s, 12°, 2,700 rpm gives
  `[-1.14289527, 0, 0.38898064]` N; Rust drag + Magnus gives `(-1.142895272, 0, 0.388980644)` N — 9 digits.
- **Rust RK4 flight is converged and correct for its ODE.** Carry 228.937676 m at dt = 0.01 s, 228.937707 m at
  dt = 0.001 s; an independent SciPy DOP853 solve (rtol = atol = 1e-12) of the same equations gives 228.937707 m,
  flight time 6.440880 s vs 6.440879 s. Landing is linearly interpolated to z = 0.
- **`flight_models.py` integration error is negligible.** Default `solve_ivp` tolerances vs rtol 1e-11:
  carry differs by ≤ 0.001 m, lateral by < 0.001 m, across driver / 7-iron / wedge / tilted-axis cases for both
  the Waterloo–Penner and MacDonald–Hanzely presets.
- **ISA density.** `air_density` at 0 / 1,000 / 2,000 / 3,000 m = 1.22501 / 1.11165 / 1.00650 / 0.90913 kg/m³
  against 1.22500 / 1.11170 / 1.00660 / 0.90925 (US Standard Atmosphere 1976): ≤ 1.3e-4 relative.
- **Moist air.** Density at 15 °C/50 %, 30 °C/80 %, 35 °C/100 % RH = 1.22112 / 1.14968 / 1.12150 against CoolProp
  `HAPropsSI` 1.22168 / 1.15006 / 1.12189 (≤ 0.05 %); saturation pressure within 0.25 %.
- **Ball constants.** Mass 0.04593 kg and diameter 0.04267 m are the R&A/USGA limits (1.620 oz, 1.680 in).
- **Legacy rigid impact model.** Centred driver strike (50 m/s, 10.5° loft, 200 g, e = 0.83): ball speed
  73.206 m/s (smash 1.464 = (1+e)·M/(M+m)·cos-loft plus the tangential term), backspin 2,734 rpm about −Y.
  Over 4,000 random oblique off-centre strikes with clubhead spin: zero cases of kinetic-energy gain and the
  realised normal restitution at the contact point equals 0.83 to 3 decimals.
- **`rigid_contact.solve_rigid_contact`.** Builds the standard two-body contact inverse-mass matrix
  `K = (1/m_c + 1/m_b)·I − [r_c]× I_c⁻¹ [r_c]× − [r_b]× I_b⁻¹ [r_b]×`, enforces Newton restitution and a passivity
  postcondition; toe strike gives clubhead opening (ω_z = −144 rad/s) and draw spin on the ball (+86 rad/s),
  i.e. correct counter-rotation.
- **Beam element matrices and assembly (Python and Rust).** Uniform cantilever, 10 elements: tip deflection
  0.048654497 m vs `PL³/3EI` = 0.048654497 m; first three frequencies 19.6978 / 123.448 / 345.735 Hz vs analytic
  19.6978 / 123.444 / 345.647 Hz. Rust `shaft_fem.rs` matrices are term-for-term identical to Python.
  `compute_static_solution(load_position=length)` lands on the tip node for all 2,807 length × mesh combinations tried.
- **Newmark-β update** in `_shaft_fem.py:386-419` is the standard average-acceleration form (β = ¼, γ = ½).
- **Rust ground-contact law** (`contact.rs:297-380`): normal COR, Coulomb-capped tangential impulse with the
  2/7 rolling effective mass, spin sign consistent (positive = topspin about n × t̂), energy safeguard.
- **Default-model plausibility.** 156.6 mph ball speed, 12°, 2,700 rpm carries 229–230 m (≈ 251 yd), in line with
  launch-monitor expectations for those inputs.

## Prior-Review Status

| Prior ID | Title                                                                                   | Status now                                                                                                                                             | Evidence                                                                                                                           |
| -------- | --------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------- |
| F-UD-002 | TrajectoryPoint forces from a different aero model than the trajectory                  | Partly fixed — fixed for `BallFlightSimulator` (`forces_model="rust_kernel_integrated"`), still present in `EnhancedBallFlightSimulator` (see UD-A-01) | `src/shared/python/physics/ball_simulator.py:283-313`; `ball_enhanced_simulator.py:246-256` vs `:153-211`                          |
| F-UD-012 | "Numeric parity" test checks clamp/lerp/`is not None`                                   | Still present (real parity fixtures exist elsewhere: `rust_core/upstream-physics/tests/parity_physics.rs`)                                             | `tests/rust_bindings/test_rust_python_numeric_parity.py:59-158`                                                                    |
| F-UD-018 | Two carry definitions (last sub-ground sample vs interpolated)                          | Partly fixed — Rust interpolates; Enhanced still breaks on the first below-ground sample (see UD-A-10)                                                 | `rust_core/upstream-physics/src/ball_flight.rs:193-253`; `ball_enhanced_simulator.py:350-352`; `ball_trajectory_analysis.py:21-28` |
| F-UD-019 | GRF angular impulse about world origin; free moment not integrated; silent COM fallback | Still present (re-reproduced, see UD-A-06)                                                                                                             | `src/shared/python/physics/ground_reaction_forces.py:401-402`, `:246-249`, `:455-460`                                              |
| F-UD-025 | Gravity / viscosity literals                                                            | Still present for viscosity (see UD-A-10)                                                                                                              | `ball_simulator.py:188-190` (1.81e-5) vs `aerodynamics/_models.py:158` and `ball_enhanced_simulator.py:198` (1.789e-5)             |
| F-UD-026 | Dead `BallProperties.cl0/cl1/cl2`                                                       | Still present, now documented as fixture-only                                                                                                          | `src/shared/python/physics/ball_properties.py:40-43`                                                                               |
| F-UD-038 | Enhanced vs Rust differ in termination and spin decay                                   | Still present (see UD-A-10)                                                                                                                            | `ball_enhanced_simulator.py:350-362`                                                                                               |
| F-UD-041 | `air_density` / `cd_dimpled_sphere` reject NumPy non-float64 scalars                    | Still present                                                                                                                                          | `src/shared/python/physics/atmosphere.py:84-91`, `:314-315`                                                                        |

## Findings

| ID                                                                                             | Severity | Category            | Confidence           | Size | Title                                                                                  |
| ---------------------------------------------------------------------------------------------- | -------- | ------------------- | -------------------- | ---- | -------------------------------------------------------------------------------------- |
| [`UD-A-01`](../issues/UD-A-01-record-enhanced-simulator-forces-from-the-model-that-is-inte.md) | Medium   | implementation-bug  | Confirmed-Reproduced | M    | Record Enhanced-Simulator Forces From the Model That Is Integrated                     |
| [`UD-A-02`](../issues/UD-A-02-correct-the-tenfold-clubhead-moment-of-inertia-defaults-in-t.md) | High     | units               | Confirmed-Reproduced | S    | Correct the Tenfold Clubhead Moment-of-Inertia Defaults in the Swing→Flight Pipeline   |
| [`UD-A-03`](../issues/UD-A-03-make-monte-carlo-simulation-actually-randomise-the-environme.md) | Medium   | implementation-bug  | Confirmed-Reproduced | S    | Make `monte_carlo_simulation` Actually Randomise the Environment                       |
| [`UD-A-04`](../issues/UD-A-04-replace-the-gust-accumulator-with-a-step-independent-poisson.md) | Medium   | numerical-method    | Confirmed-Reproduced | S    | Replace the Gust Accumulator With A Step-Independent Poisson Process                   |
| [`UD-A-05`](../issues/UD-A-05-use-one-toe-positive-convention-for-the-strike-offset-lever.md)  | Medium   | implementation-bug  | Confirmed-Reproduced | S    | Use One Toe-Positive Convention for the Strike Offset Lever Arm                        |
| [`UD-A-06`](../issues/UD-A-06-reference-grf-angular-impulse-to-the-centre-of-mass-and-inte.md) | Medium   | scientific-accuracy | Confirmed-Reproduced | S    | Reference GRF Angular Impulse to the Centre of Mass and Integrate the Free Moment      |
| [`UD-A-07`](../issues/UD-A-07-include-joint-work-in-the-momentum-energy-ledger-residual.md)    | Medium   | validation-gap      | Confirmed-Reproduced | S    | Include Joint Work in the Momentum/Energy Ledger Residual                              |
| [`UD-A-08`](../issues/UD-A-08-compute-the-realised-cor-from-normal-contact-point-velocitie.md) | Medium   | validation-gap      | Confirmed-Reproduced | S    | Compute the Realised COR From Normal Contact-Point Velocities                          |
| [`UD-A-09`](../issues/UD-A-09-reconcile-the-wind-direction-conventions-across-web-desktop.md)  | Medium   | docs-vs-code        | Confirmed-Reproduced | S    | Reconcile the Wind-Direction Conventions Across Web, Desktop and Help Text             |
| [`UD-A-10`](../issues/UD-A-10-make-the-two-default-ball-flight-simulators-agree-viscosity.md)  | Medium   | numerical-method    | Confirmed-Reproduced | M    | Make the Two Default Ball-Flight Simulators Agree (Viscosity, Landing, Spin Decay)     |
| [`UD-A-11`](../issues/UD-A-11-derive-shaft-fem-damping-from-damping-ratio-and-apply-loads.md)  | Medium   | numerical-method    | Confirmed-Reproduced | M    | Derive Shaft FEM Damping From `damping_ratio` and Apply Loads Consistently             |
| [`UD-A-12`](../issues/UD-A-12-make-physicsvalidator-verify-energy-conservation-able-to-fai.md) | Medium   | validation-gap      | Confirmed-Reproduced | S    | Make `PhysicsValidator.verify_energy_conservation` Able to Fail                        |
| [`UD-A-13`](../issues/UD-A-13-replace-the-ad-hoc-forcing-in-modalshaftmodel-with-signed-mo.md) | Low      | scientific-accuracy | Confirmed-Reproduced | S    | Replace the Ad Hoc Forcing in `ModalShaftModel` With Signed Modal Forces               |
| [`UD-A-14`](../issues/UD-A-14-remove-or-honour-swingstate-clubhead-loft-deg-and-fix-the-pi.md) | Low      | docs-vs-code        | Confirmed-Reproduced | S    | Remove or Honour `SwingState.clubhead_loft_deg` and Fix the Pipeline Docstring Example |
| [`UD-A-15`](../issues/UD-A-15-correct-the-stale-0-25-drag-coefficient-statements-and-regis.md) | Low      | docs-vs-code        | Confirmed-By-Reading | S    | Correct the Stale "0.25" Drag-Coefficient Statements and Registry Entry                |

## Open Questions

- **Digitised wind-tunnel data.** The drag law is fitted to points read from Choi, Jeon & Choi (2006) Fig. 1
  (`tests/unit/physics/wind_tunnel_drag_15443.json`). I could not check the digitised values against the paper.
  That figure is for a non-spinning sphere; whether its crisis location (Re ≈ 7.6e4, ≈ 26 m/s) is appropriate
  for a spinning production ball late in flight needs the held-out launch-monitor comparison
  (`reference_shots_15443.json`, not examined) to be reviewed by someone with the source data.
- **Lift cap.** `C_L = min(0.26, 0.70·S^0.645)` saturates at spin ratio ≈ 0.215, so most wedge shots fly on the
  cap. This is declared as a deliberate bound; whether it is calibrated against high-spin launch-monitor data was
  not established.
- **`EnvironmentalConditions.from_altitude` temperature semantics** (`ball_launch_conditions.py:128-135`):
  `temperature_c` is a sea-level reference temperature that is lapsed to altitude unless
  `temperature_is_local=True`. A caller passing a locally measured 25 °C at 1,600 m would get a density several
  per cent high. The only `src/` caller (`src/tools/ball_flight_gui/gui.py:368`) passes altitude alone, so no
  defect was confirmed; an owner decision on the default would settle it.
- **Launch-spin clamp.** `ball_flight_validity` clamps driver/wood launch spin to 3,500 rpm and falls back to the
  driver cap when `club` is `None`; `tools/swing_flight_pipeline/gui.py:342-343` calls `pipeline.run(swing)`
  without a club, so an iron swing entered there is clamped to 3,500 rpm (flagged only in metadata). Whether the
  GUI surfaces that flag was not checked.
- **Pinned `tools-core` revision.** The Rust probe was built against Tools HEAD rather than the pinned revision;
  the kernel uses only `Vector3` from it, so the numerical results should be unaffected, but a build against the
  pin (and the real PyO3 wheel) would confirm the `BallFlightSimulator` path end to end.
- **`rigid_contact` interior regime.** When the energy-minimising impulse lies strictly inside the friction cone
  the solver reports `cone_interior` with non-zero post-impact slip. That is the declared "maximum dissipation"
  law, but it differs from Coulomb stick/slip; whether it is the intended model for face–ball contact is a
  modelling decision for the owners.
- **Not examined modules** listed in the Coverage Ledger (energy-ledger family, terrain, divot, mud-ball,
  water-hazard, `impact_optimization`, `golf_simulator` session code, Rust `fsp.rs`/`swing_plane.rs`) need their
  own pass.

---

`<audit-workdir>` was a temporary directory. Only the scripts and output that an issue cites were kept; they are in [evidence/UD-A](../evidence/UD-A/).
