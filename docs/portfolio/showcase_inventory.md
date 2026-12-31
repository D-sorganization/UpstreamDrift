# Showcase Inventory: Computed but Unshown Modules

The [inventory source](../../scripts/config/showcase_inventory.json) tracks #18162. Regenerate with `python -m scripts.showcase_inventory --write-doc`.

0 of 27 candidates have validated output for the showcased swing (0 scheduled for production). Scheduling requires validated output. "Ready to video" means the code has tests and can use inputs from a fit.

Showcase videos already published (see `README.md` and `scripts/build_readme_showcase_assets.py`): 01 impact and club, 02 ball flight, 05 ground reaction, 06 torques and kinematic sequence, 07 tension/compression, 09 four shaft flexes.

| Candidate | Module | Computes | Validated for Showcase | Scheduled | Overlap | Verdict | Reason |
|---|---|---|---|---|---|---|---|
| Segment angular momentum | `src/shared/python/body_part_viz/mujoco_segment_angular_momentum.py` | Per-body and segment-group angular momentum about whole-body CoM | no | no | None listed among showcase videos 01, 02, 05, 06, 07, 09 | ready-to-video | Kinematics only and wired as a GUI overlay; needs a render path (no exporter flag). Not validated on the showcased swing. |
| | tests: `tests/unit/body_part_viz/test_mujoco_segment_angular_momentum.py` | callers: src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/angmom_glyph_overlay.py | | | | | |
| Grip wrench | `src/shared/python/biomechanics/grip_wrench.py` | Per-hand wrench, midhands net force and equivalent couple | no | no | No listed video; net grip force is already plotted by the grip-impulse generator, and net force and couple by the club_forces inset strip | ready-to-video | Net force and couple only; the per-hand split is a modelled allocation. Not validated on the showcased swing. |
| | tests: `tests/unit/biomechanics/test_grip_wrench.py`, `tests/unit/tools/native_viewer_export/test_midhands_15720.py` | callers: src/tools/native_viewer_export/midhands.py, src/tools/native_viewer_export/cli.py | | | | | |
| Coordination | `src/shared/python/analysis/coordination_metrics.py` | Vector-coding angle, relative phase, correlation, lag | no | no | Related to video 06 segment speeds; no coordination measure shown | needs-validation-or-wiring | Check pelvis/torso joint mapping on the fitted model first. |
| | tests: `tests/unit/analysis/test_coordination_metrics.py` | callers: src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/advanced_gui_methods.py | | | | | |
| Whole-system angular momentum | `src/shared/python/analysis/angular_momentum.py` | Peak, mean, variability of a supplied momentum series | no | no | None listed | needs-validation-or-wiring | Summary only and no writer found for the series; use the segment provider instead. |
| | tests: `tests/unit/analysis/test_angular_momentum.py` | callers: src/shared/python/analysis/reporting.py | | | | | |
| Shaft-flex player metrics | `src/shared/python/analysis/shaft_flex_player_metrics.py` | Impact speed, deflection, elastic power, hand work per rollout | no | no | Energy, hand-path work, four-flex video (09) | needs-validation-or-wiring | No producer calls it; tests only. |
| | tests: `tests/unit/analysis/test_shaft_flex_player_metrics_15824.py` | callers: none found | | | | | |
| Swing metrics | `src/shared/python/analysis/swing_metrics.py` | Range of motion, tempo, X-factor and rate | no | no | None listed among showcase videos 01, 02, 05, 06, 07, 09 | needs-validation-or-wiring | Not validated on the showcased swing; tempo finds transition by a speed heuristic. |
| | tests: `tests/unit/analysis/test_swing_metrics.py` | callers: src/shared/python/analysis/reporting.py, src/api/services/analysis_service.py | | | | | |
| Wrist lever angle | `src/shared/python/swing_comparison/metrics.py` | Lead forearm to shaft angle through the swing | no | no | None listed | needs-validation-or-wiring | Only reached via compare(); map fit points to marker names. |
| | tests: `tests/unit/swing_comparison/test_metrics.py` | callers: none found | | | | | |
| Trunk tilt and side bend | `src/shared/python/biomechanics/posture_impact_metrics.py` | Forward tilt and lateral bend at swing events | no | no | Translations part duplicates sway gap | needs-validation-or-wiring | The waist analysis uses translations. Only tests exercise the posture calculation. |
| | tests: `tests/unit/biomechanics/test_posture_impact_metrics.py` | callers: src/shared/python/motion_matching/waist_motion.py | | | | | |
| Swing posture | `src/shared/python/biomechanics/swing_posture_metrics.py` | Four pelvis and trunk geometry metrics at events | no | no | Sway gap, pelvis/thorax centres | needs-validation-or-wiring | No caller; partly duplicate. |
| | tests: `tests/unit/biomechanics/test_swing_posture_metrics.py` | callers: none found | | | | | |
| Rotation timing | `src/shared/python/biomechanics/rotation_timing.py` | When fractions of angular travel occur around an event | no | no | Kinematic-sequence video (06) | needs-validation-or-wiring | Report helper only; no swing entry point. |
| | tests: `tests/unit/biomechanics/test_rotation_timing.py` | callers: src/shared/python/biomechanics/rotation_timing_report.py | | | | | |
| Contact reaction | `src/shared/python/physics/contact_reaction_decomposition.py` | Pointwise attribution of constraint reaction by source | no | no | Drift share, ZTCF/ZVCF | needs-validation-or-wiring | The drift study evaluates reaction predictions. No production caller was found for decompose_contact_reaction. |
| | tests: `tests/unit/test_contact_reaction_decomposition.py` | callers: scripts/research/proximal_distal_energy/run_grf_drift_study.py | | | | | |
| Shot dispersion | `src/tools/native_viewer_export/shot_dispersion.py` | Flight spread from random grip roll and ball position | no | no | Ball-flight video (02) | needs-validation-or-wiring | Spreads are labelled illustrative, not measured. |
| | tests: `tests/unit/tools/native_viewer_export/test_shot_dispersion_15150.py` | callers: src/tools/native_viewer_export/cli.py | | | | | |
| Kinematic sequence | `src/shared/python/biomechanics/kinematic_sequence.py` | Order and timing of segment peak speeds | no | no | Video 06 (showcase sequence) | do-not-show | Already a showcase video. The API engine-driven path needs get_segment_angular_velocities, which no engine under src/ defines (guarded by hasattr in analysis_service.py). |
| | tests: `tests/unit/biomechanics/test_kinematic_sequence.py` | callers: src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/advanced_gui_methods.py, src/api/services/analysis_service.py | | | | | |
| Ball flight | `src/shared/python/physics/swing_ball_flight_pipeline.py` | Drag, lift and spin-decay trajectory | no | no | Video 02 (showcase swing) | do-not-show | Already a showcase video; model prediction, not measurement. |
| | tests: `tests/unit/physics/test_swing_ball_flight_pipeline_5337.py` | callers: src/tools/native_viewer_export/flight_tracer.py | | | | | |
| Impact | `src/shared/python/physics/impact_model` | Rigid-body club-ball launch conditions | no | no | Video 01 (showcase impact) | do-not-show | Already a showcase video, reached via the ball-flight pipeline. |
| | tests: `tests/unit/impact_model/test_impact_solver_a_p_i.py` | callers: src/shared/python/physics/swing_ball_flight_pipeline.py | | | | | |
| Shaft | `src/shared/python/physics/flexible_shaft.py` | Beam and finite-element shaft deflection | no | no | Videos 01 and 09 | do-not-show | Already in showcase videos. |
| | tests: `tests/unit/motion_matching/test_flexible_shaft_default_15684.py` | callers: src/shared/python/motion_matching/club_shaft_chain.py | | | | | |
| ISP force | `src/shared/python/biomechanics/isp_force_metrics.py` | MacKenzie net-force components; plane-motion rates | no | no | Net force and swing plane | do-not-show | Duplicate; the plane-motion rates part has no caller. |
| | tests: `tests/unit/biomechanics/test_isp_force_metrics_16017.py` | callers: src/tools/native_viewer_export/swing_plane_panels.py | | | | | |
| Interface power | `src/shared/python/biomechanics/robertson_winter_interface_power.py` | Force and moment power at each joint interface | no | no | Net intersegment forces (intersegment-forces generator), which are not power | needs-validation-or-wiring | No listed video shows joint power. Wired as a GUI glyph overlay with no showcase render path found; not validated on the showcased swing. |
| | tests: `tests/unit/biomechanics/test_robertson_winter_interface_power.py` | callers: src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/physics_engine.py | | | | | |
| Stability | `src/shared/python/analysis/stability_metrics.py` | Horizontal CoM-CoP distance and inclination | no | no | Ground-reaction video (05) with CoP and CoM | do-not-show | Duplicate; CoP is modelled (no force plates). |
| | tests: `tests/unit/analysis/test_stability_metrics.py` | callers: src/shared/python/analysis/reporting.py | | | | | |
| CoP trace | `src/shared/python/biomechanics/cop_trace_renderer.py` | CoP path segments and CoM ground symbol | no | no | Ground-reaction videos (05) | do-not-show | Duplicate; tests only. |
| | tests: `tests/unit/biomechanics/test_grf_cop_physics_and_cog_15776.py` | callers: none found | | | | | |
| Passive squaring | `src/shared/python/biomechanics/shallowing/passive_squaring.py` | m*r*omega^2 force times signed offset, returned as wrist moment | no | no | None listed | needs-validation-or-wiring | Earlier defect fixed on main: in_plane_radius_m now supplies the second length. Still tests only, with no caller. |
| | tests: `tests/unit/shared_python/test_passive_squaring.py` | callers: none found | | | | | |
| Force-source attribution | `src/shared/python/biomechanics/force_source_attribution.py` | Source attribution via a pinned external contract | no | no | Drift share, synthetic ratio | do-not-show | Double pendulum only; not the fitted body. |
| | tests: `tests/unit/biomechanics/test_force_source_attribution.py` | callers: scripts/research/proximal_distal_energy/run_force_source_optimization.py | | | | | |
| PCA | `src/shared/python/analysis/pca_analysis.py` | Principal components; joint peak order | no | no | Peak order duplicates video 06 | do-not-show | The mixin is composed into StatisticalAnalyzer but its methods are never invoked under src or scripts; little meaning from one swing. |
| | tests: `tests/unit/analysis/test_pca_analysis.py` | callers: none found | | | | | |
| Nonlinear dynamics | `src/shared/python/analysis/nonlinear_dynamics.py` | Divergence, recurrence, entropy, fractal measures | no | no | None listed | do-not-show | Not defensible on one short transient swing. The earlier missing compute_lyapunov_divergence defect is fixed on main (defined and tested). |
| | tests: `tests/unit/analysis/test_nonlinear_dynamics.py` | callers: src/shared/python/plotting/renderers/signal.py, src/shared/python/plotting/renderers/stability.py | | | | | |
| DTW comparison | `src/shared/python/biomechanics/swing_comparison.py` | Time-warped similarity of two swings | no | no | None listed | do-not-show | Needs a second swing. |
| | tests: `tests/unit/test_swing_comparison.py` | callers: none found | | | | | |
| Swing band | `src/shared/python/biomechanics/swing_band.py` | Spread of repeated attempts against a reference | no | no | None listed | do-not-show | Needs repeated swings; plot helper only. |
| | tests: `tests/unit/biomechanics/test_swing_band.py` | callers: none found | | | | | |
| Displacement | `src/shared/python/biomechanics/displacement.py` | Point displacement difference between two recordings | no | no | Sway gap | do-not-show | The handout compares positions across two recordings. |
| | tests: `tests/unit/biomechanics/test_displacement.py` | callers: src/shared/python/biomechanics/displacement_sheet.py | | | | | |

## Verified Defects and Corrections

- The API engine-driven kinematic sequence needs `get_segment_angular_velocities`; no engine under `src/` defines it (the API guards with `hasattr`).
- Two defects reported in earlier triage are fixed on current `main` and are not carried here as defects: `compute_passive_squaring_torque` takes `in_plane_radius_m`, and `compute_lyapunov_divergence` is defined and tested.
