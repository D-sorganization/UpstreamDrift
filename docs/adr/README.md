# Architecture Decision Records (ADRs)

This directory tracks architecture-impacting decisions for UpstreamDrift.

## Policy

- Use `ADR_TEMPLATE.md` for every new ADR.
- Filename format: `NNNN-short-title.md`.
- Every ADR must include Status, Date, and validation notes.
- Superseded ADRs must link to the replacing ADR.

## Index

| ADR                                                                     | Title                                                                             | Status                                   | Date       |
| ----------------------------------------------------------------------- | --------------------------------------------------------------------------------- | ---------------------------------------- | ---------- |
| [0001](0001-fastapi-local-first-api.md)                                 | FastAPI for Local-First API Design                                                | Accepted                                 | 2026-02-18 |
| [0002](0002-physics-engine-plugin-architecture.md)                      | Physics Engine Plugin Architecture                                                | Accepted                                 | 2026-02-18 |
| [0003](0003-websocket-realtime-simulation.md)                           | WebSocket Protocol for Real-Time Simulation                                       | Accepted                                 | 2026-02-18 |
| [0004](0004-launcher-provider-migration.md)                             | Launcher Provider Migration Modes and Legacy Deprecation Policy                   | Accepted                                 | 2026-04-08 |
| [0005](0005-rust-tools-core-git-dependency.md)                          | Pin `tools-core` as a Git Dependency                                              | Accepted                                 | 2026-04-23 |
| [0006](0006-multi-source-motion-targets.md)                             | Multi-Source Motion Targets                                                       | Accepted                                 | 2026-05-08 |
| [0007](0007-motion-pipeline-architecture.md)                            | Motion Pipeline Architecture (CIR)                                                | Proposed                                 | 2026-05-08 |
| [0012](0012-canonical-pose-interchange.md)                              | Canonical Pose Interchange                                                        | Accepted                                 | 2026-05-09 |
| [0013](0013-launcher-composability.md)                                  | Launcher Composability — Embeddable-tool contract and IPC layer                   | Accepted                                 | 2026-05-09 |
| [0014](0014-shared-biomech-models.md)                                   | Shared Biomech Model-Pack Convention                                              | Accepted                                 | 2026-05-11 |
| [0015](0015-rust-python-callback-pattern.md)                            | Rust Outer-Loop Driver with Python Callbacks                                      | Accepted                                 | 2026-05-12 |
| [0016](0016-error-handling-discipline.md)                               | Error-Handling Discipline and the Ratchet Pattern                                 | Accepted                                 | 2026-05-21 |
| [0017](0017-sidekick-agentic-action-layer.md)                           | Sidekick agentic action layer                                                     | Accepted                                 | 2026-05-22 |
| [0018](0018-standalone-sidekick.md)                                     | Standalone Sidekick Application                                                   | Accepted                                 | 2026-05-23 |
| [0019](0019-mission-drift-calculators.md)                               | Mission-Drift Calculators                                                         | Accepted                                 | 2026-04-25 |
| [0020](0020-canonical-urdf-subsystem.md)                                | Canonical URDF subsystem                                                          | Accepted                                 | 2026-05-08 |
| [0021](0021-container-strategy.md)                                      | Container Strategy — Three-Dockerfile Policy                                      | Accepted                                 | 2026-05-25 |
| [0022](0022-chat-sidekick-boundary.md)                                  | Chat Sidekick Boundary                                                            | Accepted                                 | 2026-06-12 |
| [0023](0023-mujoco-warp-backend.md)                                     | MuJoCo Warp GPU + MuJoCo CPU backends behind one Protocol                         | Accepted                                 | 2026-05-29 |
| [0024](0024-differentiable-backend.md)                                  | Differentiable backend — MJX (JAX) vs custom Warp kernels                         | Accepted                                 | 2026-05-29 |
| [0025](0025-jaxsim-backend-home.md)                                     | JaxSim Backend Home                                                               | Accepted                                 | 2026-05-30 |
| [0026](0026-canonical-dynamic-state-v2.md)                              | Canonical Dynamic State v2                                                        | Accepted                                 | 2026-05-31 |
| [0027](0027-canonical-viewport-backend.md)                              | Canonical 3D Viewport Backend (Rerun export follow-up executed 2026-08-08, #8405) | Accepted                                 | 2026-05-31 |
| [0028](0028-react-tauri-launcher-parity.md)                             | React/Tauri launcher parity model                                                 | Superseded in part by 0066               | 2026-06-10 |
| [0030](0030-c3d-viewer-renderer-backend.md)                             | C3D Viewer Renderer Backend                                                       | Accepted                                 | 2026-06-10 |
| [0031](0031-launch-monitor-canonical-shot-schema.md)                    | Canonical Launch Monitor Shot Schema                                              | Accepted                                 | 2026-08-04 |
| [0032](0032-bunkershot3d-club-design-architecture.md)                   | BunkerShot3D as a Multi-Fidelity Club-Design Tool                                 | Accepted                                 | 2026-08-13 |
| [0033](0033-bunkershot3d-sand-field-tier.md)                            | Sand-Field Visualization Tier for BunkerShot3D                                    | Proposed                                 | 2026-08-16 |
| [0034](0034-launch-monitor-analysis-contract-v2.md)                     | Launch Monitor Analysis Contract V2                                               | Accepted                                 | 2026-08-19 |
| [0035](0035-source-backed-strokes-gained-contract.md)                   | Source-Backed Strokes-Gained Contract                                             | Accepted                                 | 2026-08-20 |
| [0036](0036-launch-monitor-identity-boundaries.md)                      | Launch Monitor Player, Session, and Order Identity Boundaries                     | Accepted                                 | 2026-08-20 |
| [0037](0037-immutable-launch-monitor-dataset-jobs.md)                   | Immutable Launch-Monitor Dataset Jobs                                             | Accepted                                 | 2026-08-20 |
| [0038](0038-launch-monitor-player-covariation-contract.md)              | Canonical Launch Monitor Player Covariation Contract                              | Accepted                                 | 2026-08-20 |
| [0039](0039-attested-launch-monitor-longitudinal-sessions.md)           | Attested Launch Monitor Longitudinal Sessions                                     | Accepted                                 | 2026-08-20 |
| [0040](0040-data-free-launch-monitor-conformance-bundle.md)             | Data-Free Launch-Monitor Conformance Bundle                                       | Accepted                                 | 2026-08-21 |
| [0041](0041-markerless-mocap-consumer-authority.md)                     | Markerless Mocap Consumer Authority                                               | Accepted                                 | 2026-08-25 |
| [0042](0042-engineering-design-manual-authority.md)                     | Engineering Design Manual Authority and Release Boundary                          | Accepted                                 | 2026-08-25 |
| [0043](0043-companion-manifest-provider-authority.md)                   | Companion Manifest Provider Authority                                             | Accepted                                 | 2026-08-28 |
| [0044](0044-out-of-plane-fidelity-for-bunkershot3d.md)                  | Out-of-Plane Fidelity for BunkerShot3D                                            | Proposed                                 | 2026-08-29 |
| [0045](0045-putting-integration-one-experience-two-preserved-stacks.md) | Putting Integration — One Experience, Two Preserved Physics Stacks                | Accepted (decision 4 superseded by 0058) | 2026-08-30 |
| [0046](0046-launch-monitor-analytics-single-model-layer.md)             | Launch-Monitor Analytics — Two Workbenches, One Model Layer                       | Accepted                                 | 2026-08-30 |
| [0047](0047-trajectory-visualization-shared-wire-preserved-viewers.md)  | Trajectory Visualization — Shared Wire, Preserved Viewers                         | Accepted                                 | 2026-08-30 |
| [0048](0048-launch-monitor-port-plan.md)                                | Launch-Monitor Port Plan                                                          | Proposed                                 | 2026-09-01 |
| [0049](0049-obs-studio-is-not-a-capture-layer.md)                       | OBS Studio Is Not a Capture Layer for the Markerless Rig                          | Accepted                                 | 2026-09-07 |
| [0050](0050-optimizer-backend-registry-and-bioptim.md)                  | Optimizer Backend Registry and the `bioptim` OCP Layer                            | Accepted                                 | 2026-09-08 |
| [0051](0051-matched-swing-abstraction.md)                               | Unified Motion-Matching Abstraction Stack                                         | Accepted                                 | 2026-09-20 |
| [0052](0052-force-torque-overlay-contract.md)                           | Engine-Agnostic Force and Torque Overlay Contract                                 | Proposed                                 | 2026-10-02 |
| [0053](0053-opencap-sidecar-licence-and-privacy-boundary.md)            | OpenCap Sidecar, Licence, and Privacy Boundary                                    | Proposed                                 | 2026-10-03 |
| [0054](0054-closed-loop-null-space-exploration.md)                      | Closed-Loop Null-Space Exploration                                                | Accepted                                 | 2026-10-14 |
| [0055](0055-segmental-spine-kinematics-and-loads.md)                    | Segmental Spine Kinematics, Load Observables and Golf-Term Definitions            | Accepted                                 | 2026-10-15 |
| [0056](0056-canonical-golfer-kinematics-source.md)                      | Canonical Source for Golfer Kinematics and the Closure Jacobian                   | Accepted                                 | 2026-10-15 |
| [0057](0057-hrg-hx5-articulated-hand-option.md)                         | HRG-HX5 Articulated-Finger Hand Option                                            | Accepted                                 | 2026-10-25 |
| [0058](0058-one-shared-putting-core.md)                                 | One Shared Putting Physics Core                                                   | Accepted                                 | 2026-11-01 |
| [0059](0059-trunk-lumbar-thoracic-coupled-by-default.md)                | Lumbar and Thoracic Trunk DOFs Are Coupled by Default                             | Accepted                                 | 2026-11-04 |
| [0060](0060-opensim-humanoid-scaling-and-fit-fidelity.md)               | OpenSim Humanoid Scaling and Fit Fidelity — Panel Plan and TDD Slices             | Proposed                                 | 2026-11-06 |
| [0061](0061-realtime-provider-split-ruling.md)                          | Realtime Provider Split Ruling Between UpstreamDrift and Tools                    | Accepted                                 | 2026-11-13 |
| [0062](0062-canonical-zvcf-v2-affine-decomposition.md)                  | Canonical ZVCF Version 2 and the Affine Counterfactual Contract                   | Accepted                                 | 2026-12-02 |
| [0063](0063-hrg-hx6-hand-shape-and-size-licensing.md)                   | HRG-HX6 Hand Shape and Size Asset Licensing Decision                              | Proposed                                 | 2026-12-09 |

| [0064](0064-de-leva-inertia-migration.md) | de Leva Inertia Migration and Legacy Simscape Quarantine | Accepted Plan; Numerical Migration Pending | 2026-12-12 |
| [0065](0065-measured-prediction-loop-contract.md) | Measured Prediction Loop Contract for Held-Out Scoring of What-If Predictions | Proposed | 2026-12-23 |
| [0066](0066-api-first-parity-reference.md) | The Headless API Is the Parity Reference | Accepted | 2026-12-24 |
| [0067](0067-club-fitting-pose.md) | Club Fitting Geometry and Sampled Head Pose | Proposed | 2026-12-31 |

Note: ADR 0013 was amended on 2026-05-31 to document the CC-32
canonical-core app-shell registry reuse of the embeddable-tool contract.

## Recent Amendments

- **2026-10-03:** ADR-0052 updated with decisions on calibrated camera compositing and distortion handling (#11312).
- **2026-10-07:** ADR-0052 gains an addendum on arrow scale modes, clamping and group toggles (GCV-4, #11710).
- **2026-10-07:** ADR-0052 gains the Grip Label Table: labels, application points and force/torque halves for `GRIP` wrenches from `grip_wrench.to_overlay_wrenches` (GCV-7, #11713).
- **2026-10-09:** ADR-0052 records the GCV-9 Simscape per-hand grip channels and the GCV-10 `grip_frame` metadata and `label_variant_hex` shading (GCV-18, #11724).

- **2026-10-12:** [ADR-0014](0014-shared-biomech-models.md) validation references now follow the mirrored test layout for biomechanical model schemas, source-provider resolution and workspace setup. The architecture decision and acceptance status are unchanged.
- **2026-10-15:** [ADR-0055](0055-segmental-spine-kinematics-and-loads.md) corrects the per-level golf-term decomposition: the prefix differences telescope, so they sum to the global value exactly (the remainder is a numerical check); the decomposition is path-dependent and per-level angles still do not add (#12744). The decision and acceptance status are unchanged.
- **2026-10-19:** [ADR-0054](0054-closed-loop-null-space-exploration.md) gains D8, local solution-manifold continuation: tangent predictor plus minimum-norm Newton corrector with rank gates, local-only guarantees (IFT at constant rank), no coverage certificate, and no nearest-point claim (NSE-UD-2, #13462). The decision and acceptance status are unchanged.
- **2026-10-19:** [ADR-0054](0054-closed-loop-null-space-exploration.md) gains a References entry for the after-one-solution workflow mapping, `docs/research/loop_nullspace/after_one_solution.md` (NSE-UD-4a, #13464). The decision and acceptance status are unchanged.
- **2026-11-15:** [ADR-0057](0057-hrg-hx5-articulated-hand-option.md) gains a Proposed addendum for HRG-GB1 versioned `GripSpec` authoring and `GripPose` projection (epic #15122, #15123). Acceptance status is unchanged until GB-3 builder goldens land.
- **2026-11-16:** [ADR-0057](0057-hrg-hx5-articulated-hand-option.md) gains a Proposed amendment defining the shared `hand_backends` visual interface: backend protocol, registry API (duplicate names rejected, MyoHand disabled by default), and the conformance contract every hand backend must pass. Contact stays on capsules; `posing.py` stays with #15149 (epic #15150). Acceptance status is unchanged.
- **2026-12-09:** [ADR-0048](0048-launch-monitor-port-plan.md) notes `multisense_golf.py` as `app-local` (#16344): it imports the CC0 MultiSenseGolf shot-outcome table into canonical SI shots and has no Tools twin. The decision and acceptance status are unchanged.
- **2026-12-22:** ADR-0062 `drake` row records that `_passive_acceleration` applies gravity, joint damping and springs, verified by test; the static `compute_zvcf` path delegates to `compute_zvbl`, which also applies force elements (#17071).
- **2026-12-22:** [ADR-0052](0052-force-torque-overlay-contract.md) records the Drake support height and moment origin: CoP resolves on the actual horizontal support plane, and `contact:support_plane` is unavailable where no level plane exists (#15776). The decision and acceptance status are unchanged.
- **2026-12-24:** [ADR-0028](0028-react-tauri-launcher-parity.md) is superseded in part by [ADR-0066](0066-api-first-parity-reference.md): the versioned headless API is the parity reference, not the PyQt6 application. The multi-window launch path stays in force for `native-window` tiles. The freeze amendment is in [GUI Feature Freeze Amendment (2026-12-24)](../governance/gui-freeze-amendment-2026-12-24.md) (#17265, epic #17252).
