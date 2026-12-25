# UD-N: Analytics Tools: Shot Patterns, Launch Monitors, Putting, Strokes Gained, Reporting

Findings in this domain: 13 (2 High, 10 Medium, 1 Low).

## Auditor Summary

_Written before independent verification. Where a count or severity here differs from the findings table, the table governs._

The slice is the user-facing analytics layer: Monte Carlo shot-pattern studies, launch-monitor import and
dispersion/strokes-gained reporting, the shared putting physics core (`putting_dynamics`), the putting
analytics/strokes-gained services built on it, the hole-strategy MDP (`sg_optimizer`), tour-baseline
bookkeeping, two headless "AffineDrift parity" CLIs (drift/control ratio, contraction), and the dashboard,
plotting and reporting packages. The putting physics core itself is sound: the Stimpmeter friction law, the
skid-to-roll mode machine, the 5/7 rolling factor, the Holmes capture speed and the putter-ball collision
all check out against closed forms. The shot-pattern study is carefully built (ddof=1 statistics, Wilson
intervals, paired bootstrap, digest-checked Broadie 2011 Table 9 baseline) and honestly labelled.
The defects cluster in the layers _around_ the kernel: a pace-planning law that uses a different slope
factor from the integrator it feeds (so "1.5 ft past the hole" is wrong on every sloped green), an engine
adapter whose dynamics queries disagree with its own trajectory and with the engine contract, a dashboard
plot that labels the whole drift acceleration as "gravity", a "Broadie 2014 Table A.5" reference table that
the repository's own registry says it does not hold and that is internally inconsistent, a contraction
"verifier" that returns its own input, and several statistics labels (Hotelling T², calibrated residuals,
tour baseline provenance) that the code does not support. No Critical finding; four High.

## Coverage Ledger

- Read in full:
  - `src/shared/python/putting_dynamics/{solver,friction,stimpmeter,collision,surfaces,turf,utils,counter_torque}.py` (~2,650 LOC), `types.py` (first 240 lines), `green_reading.py` (header + API).
  - `src/engines/physics_engines/putting_green/python/shared_engine.py` (366), `turf_properties.py` (friction parts).
  - `src/shared/python/engine_core/_dynamics_interface.py` (lines 40–275, the contract this slice's engine implements).
  - `src/shared/python/putting_analytics/{expected_putts,optimize,roll_model,calibration,make_rate_reference,sg_curve,service_sg}.py` (~1,350), `data/make_rates.json`, `skill_roll_model.py` (pace law), `batch_roll.py` (ODE).
  - `src/shared/python/sg_optimizer/{shot_options,strategy}.py`, `shot_model/{distributions,baseline,baseline_model,putting,putting_provider,player_profile,shrinkage}.py`, `mdp/{value_iteration,transition,action}.py`, `course/conditions.py` (~1,900); `data/sg_optimizer/baselines/pga_tour.yaml`; `docs/sg_optimizer/data_sources.md`.
  - `src/tools/shot_pattern_analysis/{core,dispersion_stats,physics,scoring,uncertainty,delivery_geometry}.py` (~1,600), `rescored_statistics.py` (first 120 lines).
  - `src/tools/launch_monitor_model/{__init__,strokes_gained_baseline,multisense_golf}.py` (~1,000); `src/tools/launch_monitor_analytics/{reporting,_gui_analysis_compare}.py` (~500); Tools `shared/python/launch_monitor/dispersion.py` (104).
  - `src/tools/{drift_control,contraction,offline_validation}/**` (675), `src/tools/golf_environment/shots.py` (163), `src/tools/putting_analytics_gui/core.py` (172).
  - `src/shared/python/tour_baselines/{fit_metrics,canonical_targets}.py` (~540).
  - `src/shared/python/dashboard/_recorder_analysis.py` (280), `_recorder_recording.py` (induced-acceleration part), `src/shared/python/plotting/renderers/kinetics.py:643-730`, `plotting/energy.py:160-400`.
  - `SPEC.md` §4 (lines 67–80), `docs/help/analysis_tools_api.md` (analysis-tool sections).
- Swept (search/structural read): `src/tools/{ball_flight_gui,swing_flight_pipeline,golf_simulator,putting_green_gui,grip_wrench_plots,ground_reaction_plots,impact_parameters_panel,anatomical_event_table}/**` (unit conversions, formulas; these are view layers over shared kernels), `src/tools/{model_explorer,native_viewer_export}/**` (grep for inertia/mass/force computations; only `_fix_urdf_inertials`, `composition_validator`, `swing_plane_feed.mackenzie_net_force_n` read), `src/shared/python/{reporting,dashboard,plotting}/**` (numerics grep), remaining `shot_pattern_analysis` files (structure only), `tests/unit/{putting_dynamics,putting_analytics,engines/putting_green,tools}` (only the tests relevant to each finding).
- Not examined: `src/shared/python/sg_optimizer/shot_model/{dispersion_table,ground_runout,physics_simulator,skill_fit,skill_family,table_model}.py` and `course/{rasterize,geometry,library}.py` (time); `tour_baselines/{qualification*,baseline_package,audit,events,measurement_map,coverage}.py` (provenance bookkeeping, no formulas found by grep); `shot_pattern_analysis/matched_*` and figure/report modules (~10k LOC of orchestration/plotting; the statistical primitives they call were read); `putting_analytics/{variance,green,perceived_green,aggregate,service_variance,service_dispersion}.py`; `dashboard/advanced_analysis.py`; Qt layout code everywhere. The canonical launch-monitor analytics (`shared.python.launch_monitor.*`) live in the Tools repository, outside the three audited repositories; only `dispersion.py` was read because UpstreamDrift labels its output.
- Executed checks (all scripts in `<audit-workdir>/UD-N/`, run with `PYTHONPATH=<checkouts>/UpstreamDrift:<checkouts>/Tools/src` and a private venv that adds pydantic and matplotlib):
  - `t1.py` — import smoke test; `stimp_to_rolling_mu(10)=0.056019`, `capture_speed_mps(0)=1.637279`.
  - `t2_stimp_engine.py` — virtual Stimpmeter on 0–3 % slopes; engine drift acceleration vs trajectory; checkpoint/restore mid-roll.
  - `t3_contraction_dir.py` — contraction verifier output vs input; drift/control ratio force-space vs acceleration-space and zero-control sample.
  - `t4_engine_contract.py` — `SharedPuttingEngine` bias/gravity/inverse-dynamics vs the interface equations.
  - `t5_ellipse_coverage.py` — Monte Carlo coverage of the shipped "95 %" dispersion ellipse, n = 3…100.
  - `t6_calibration.py`, `t6b_broadie_consistency.py` — recomputed preset residuals; consistency of the two "Broadie 2014" tables.
  - `t7_dashboard_gravity.py` — post-hoc induced-acceleration series on a double pendulum.
  - `t8_fitmetrics_work.py` — zero-observation marker/phase metrics; cumulative-work integration rule.
  - `t9_pace_law.py`, `t9b_sg_downhill.py`, `t9c_pace_fix_check.py` — pace law vs integrator on slopes; effect on `sg_study`; corrected law.
  - `t10_baseline_implied.py` — implied dispersion of the "PGA Tour Average" bag.

## Verified Correct

- Stimpmeter friction law `mu = v_release² / (2 g S)` with `v_release = 1.83 m/s`: `stimp_to_rolling_mu(10) = 0.056019` (hand value 1.83² / (2·9.80665·3.048) = 0.05602); on a flat green `measure_stimp_ft` returns 10.000 for a stimp-10 surface (`t2`).
- Skid-to-roll ODE (`putting_dynamics/solver.py`): translational deceleration `mu g`, spin-up `2.5 mu g` in surface-speed units (slip closes at `3.5 mu g`), roll onset at `(5 v + 2 s)/7`; rolling slope acceleration `(5/7) g ∇h` — matches the rigid solid-sphere derivation (I = 2/5 m r²). Observed in `t2`: roll starts at 1.4286 m/s from a 2.0 m/s zero-spin start (= 5/7 · 2.0).
- Holmes centre-entry capture speed `2R·sqrt(g/(2r))`: 1.637 m/s for R = 54 mm, r = 21.35 mm (Holmes 1991 quotes 1.63 m/s).
- Putter–ball collision (`collision.py`): effective mass `1/m_eff = 1/M + d²/I`, normal impulse `(1+e) m_red V cos δ`, tangential 2/7 rolling cap, backspin sign and ≈2.5° launch for 3° loft — re-derived by hand.
- `shot_pattern_analysis/dispersion_stats.py`: ddof=1 covariance, principal-axis ordering, Wilson score interval; `uncertainty.py` paired bootstrap resamples matched indices (preserves pairing) and labels intervals "sampling only".
- `shot_pattern_analysis/scoring.py`: Table 9 tee/fairway/rough values are transcribed with a PDF digest and the putting fit reproduces its three stated anchors (hand check: 8 ft p₁ ≈ 0.504; 33 ft E ≈ 2.002; 40 ft p₃ ≈ 0.100). The approximation is labelled as such in code and output.
- `delivery_geometry.py`: shaft axis is unit length; Rodrigues rotation terms checked component by component.
- `sg_optimizer/shot_model/distributions.py` `confidence_ellipse` uses `k = −2 ln(1 − level)` (exact χ²₂ quantile; appropriate there because the covariance is a model parameter, not an estimate). Scalar and vectorized Bellman backups charge the same hazard cost. `strategy_view` reports `NOT CONVERGED` when the residual exceeds tolerance.
- `ball_flight_gui`: mph↔m/s factor 0.44704, ft→m 0.3048, spin-axis signs (backspin about −y gives lift; positive sidespin about −z curves right) checked with `ω × v`.
- `launch_monitor_model/multisense_golf.py`: units come from the header only; rpm→rad/s and deg→rad factors correct; missing cells become NaN with a status, never zero.
- `contraction.linear_system_floquet_multipliers` returns `exp(λ T)` (correct for an LTI system); `drift_control` norm arithmetic itself is correct (see UD-N-09 for what it is applied to).
- `model_explorer/_mujoco_viewer_backend._fix_urdf_inertials` clamps mass/inertia but the viewer only calls `mj_forward` (kinematics), so no dynamics result is affected.

## Prior-Review Status

| Prior ID              | Title                                                                                                                  | Status now                                                                                                                                                                               | Evidence                                                                 |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| F-UD-032 (2026-10-16) | File-size budget gaming (`shot_pattern_analysis/matched_lean_control.py` at the limit)                                 | Still present (file is exactly 1,200 lines) — not a scientific finding, not re-reported                                                                                                  | `src/tools/shot_pattern_analysis/matched_lean_control.py` (wc -l = 1200) |
| F-UD-033 (2026-10-16) | Invalid `noqa` markers in `grip_wrench_plots/gui.py`, `ground_reaction_plots/gui.py`, `impact_parameters_panel/gui.py` | Could not determine (lint hygiene, out of this audit's scope)                                                                                                                            | —                                                                        |
| F-UD-018 (2026-10-16) | Two carry-distance definitions                                                                                         | Could not determine for this slice (ball-flight kernel is in another slice); `ball_flight_gui/gui.py:414-415` still takes carry as the horizontal distance of the last trajectory sample | `src/tools/ball_flight_gui/gui.py:414-415`                               |
| F-UD-019 (2026-10-16) | GRF angular impulse                                                                                                    | Outside slice (`src/shared/python/physics/ground_reaction_forces.py`); the dashboard still forwards `angular_impulse_magnitude` unchanged                                                | `src/shared/python/dashboard/_recorder_analysis.py:265`                  |
| 2026-04-22 #13        | Putting-green router `/api/` prefix                                                                                    | Outside slice (API routing)                                                                                                                                                              | —                                                                        |

None of the findings below appears in the prior reviews.

## Findings

| ID                                                                                             | Severity | Category            | Confidence           | Size | Title                                                                                 |
| ---------------------------------------------------------------------------------------------- | -------- | ------------------- | -------------------- | ---- | ------------------------------------------------------------------------------------- |
| [`UD-N-01`](../issues/UD-N-01-make-the-putting-pace-law-use-the-same-slope-factor-as-the-r.md) | High     | scientific-accuracy | Confirmed-Reproduced | S    | Make the Putting Pace Law Use the Same Slope Factor as the Roll Integrator            |
| [`UD-N-02`](../issues/UD-N-02-remove-or-source-the-broadie-2014-table-a-5-putting-referenc.md) | Medium   | validation-gap      | Confirmed-Reproduced | S    | Remove or Source the "Broadie 2014 Table A.5" Putting Reference Tables                |
| [`UD-N-03`](../issues/UD-N-03-make-sharedputtingengine-state-restoration-reproduce-the-tra.md) | Medium   | implementation-bug  | Confirmed-Reproduced | M    | Make SharedPuttingEngine State Restoration Reproduce the Trajectory                   |
| [`UD-N-04`](../issues/UD-N-04-label-the-dashboard-gravity-induced-acceleration-correctly-a.md) | High     | implementation-bug  | Confirmed-Reproduced | S    | Label the Dashboard "Gravity" Induced Acceleration Correctly and Compute It           |
| [`UD-N-05`](../issues/UD-N-05-bring-sharedputtingengine-dynamics-queries-in-line-with-the.md)  | Medium   | scientific-accuracy | Confirmed-Reproduced | S    | Bring SharedPuttingEngine Dynamics Queries in Line With the Engine Contract           |
| [`UD-N-06`](../issues/UD-N-06-apply-the-slope-correction-in-the-virtual-stimpmeter.md)         | Medium   | scientific-accuracy | Confirmed-Reproduced | S    | Apply the Slope Correction in the Virtual Stimpmeter                                  |
| [`UD-N-07`](../issues/UD-N-07-stop-calling-the-chi-square-covariance-ellipse-a-hotelling-t.md) | Medium   | scientific-accuracy | Confirmed-Reproduced | S    | Stop Calling the Chi-Square Covariance Ellipse a "Hotelling T² Confidence Ellipse"    |
| [`UD-N-08`](../issues/UD-N-08-replace-the-tautological-contraction-verifier-with-an-estima.md) | Medium   | validation-gap      | Confirmed-Reproduced | M    | Replace the Tautological Contraction "Verifier" With an Estimator That Takes a System |
| [`UD-N-09`](../issues/UD-N-09-make-the-drift-control-ratio-tool-compute-what-its-formula-s.md) | Medium   | docs-vs-code        | Confirmed-Reproduced | M    | Make the Drift/Control Ratio Tool Compute What Its Formula States                     |
| [`UD-N-10`](../issues/UD-N-10-recompute-the-tour-putting-preset-residuals-and-test-the-fit.md) | Medium   | validation-gap      | Confirmed-Reproduced | S    | Recompute the Tour Putting Preset Residuals and Test the Fit, Not the Literals        |
| [`UD-N-11`](../issues/UD-N-11-give-the-pga-tour-average-strategy-baseline-verifiable-prove.md) | Medium   | validation-gap      | Confirmed-By-Reading | S    | Give the "PGA Tour Average" Strategy Baseline Verifiable Provenance                   |
| [`UD-N-12`](../issues/UD-N-12-return-nan-not-zero-for-markers-and-phases-with-no-valid-obs.md) | Medium   | implementation-bug  | Confirmed-Reproduced | S    | Return NaN, Not Zero, for Markers and Phases With No Valid Observations               |
| [`UD-N-13`](../issues/UD-N-13-integrate-cumulative-work-with-the-trapezoid-rule-the-commen.md) | Low      | numerical-method    | Confirmed-Reproduced | S    | Integrate Cumulative Work With the Trapezoid Rule the Comment Promises                |

## Open Questions

- **Broadie (2014) Table A.5 and the DOI in the Launch Monitor report.** Outbound access to publisher/DOI hosts is blocked here, so I could not compare the shipped "A.5" numbers with the book, nor confirm that `10.1287/inte.1110.0594` (`src/tools/launch_monitor_analytics/reporting.py:96`) is the DOI of Broadie's Interfaces paper (I believe that paper's DOI is `10.1287/inte.1120.0626`, unverified). Someone with library access should check both.
- **Pinned Tools commit.** `vendor/ud-tools` is empty in this checkout; executions used Tools HEAD `fe44f27a`. If the pinned commit's `launch_monitor/dispersion.py` differs, UD-N-07's Tools line numbers may shift (the UpstreamDrift label problem does not depend on it).
- **MultiSenseGolf cell formats.** `multisense_golf.py` treats only "Horizontal Launch Angle" as an `L/R`-prefixed directional channel. If the published `Clubface Angle (deg)` or `Sidespin (rpm)` columns also use `L 3.0`/`R 2.1`, every such cell becomes NaN with status "unparseable". The dataset file is not in the repository; one look at its header and first rows would settle it.
- **Turf condition multipliers.** `putting_dynamics/turf.py` and the legacy `putting_green/python/turf_properties.py` scale friction by condition and height of cut _on top of_ a stated Stimpmeter reading (a "stimp 10, dewy" green then rolls 8.7). Both are labelled provisional/uncited, so this is not reported as a finding; the team should decide whether `stimp_ft` means the measured speed (then no multiplier) or a nominal dry speed (then rename it).
- **Impact-time fallback.** `dashboard/_recorder_analysis.py:154-168` uses the time of peak vertical ground force as the impact time for fitting the functional swing plane when none is supplied. No caller of `compute_grf_and_wrench_analysis` was found in `src/`, so I did not pursue it; if it becomes reachable, peak vertical force is a downswing event, not impact, and the fallback should be removed.
- **`sg_optimizer` short game.** The default action set has full swings only (shortest club: lob wedge, 78 yd carry) and the README says the MDP measures strokes to reach the green. I did not quantify how badly cells inside ~60 yd are valued; a comparison of `V` at 30 yd against Table 9 (fairway 2.52) minus a putting allowance would show whether partial shots are needed before the tool's numbers are used.
- **Out-of-slice lead (not audited in depth): fabricated baseline in the native release gate.** While tracing consumers of `tour_baselines` types I read part of `src/shared/python/motion_matching/native_release_gate.py`. `_generate_synthetic_baseline` (`:161-254`, docstring "Generate verified baseline package conforming to contracts") builds a `BaselinePackage` with a hard-coded RMSE (`rmse = 0.012 if capture == "driver" else 0.009`, `:163`), all-zero `q`/`v`/`tau` trajectories, `scientific_qualification=ScientificQualificationStatus.QUALIFIED`, `product_promotion=ProductPromotionStatus.PROMOTED` and `is_synthetic=False` (`:253`). `run_clean_host_journey` uses it at step "5. Pipeline execution: calibrate & fit" (`:295-297`) and then reports "CLI and UI metrics agreement" by comparing that number with itself after an export/import round trip (`:311-314`). The module docstring describes the journey as "load -> calibrate -> fit -> cancel/resume -> independent replay -> compare -> export -> import -> reopen". No caller was found in `src/` or `scripts/` by grep; tests were not inspected. This looks like a validation gate that cannot fail and synthetic data marked non-synthetic and qualified; it belongs to whichever slice owns `motion_matching` and should be confirmed there.
- **Not covered:** the modules listed under "Not examined" — in particular `sg_optimizer/shot_model/{dispersion_table,ground_runout,physics_simulator,skill_fit}.py` and `putting_analytics/{variance,green,perceived_green}.py` — contain further estimators that deserve the same treatment as UD-N-01.

---

`<audit-workdir>` was a temporary directory. Only the scripts and output that an issue cites were kept; they are in [evidence/UD-N](../evidence/UD-N/).
