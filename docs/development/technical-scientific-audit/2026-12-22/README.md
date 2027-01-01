# UpstreamDrift Technical and Scientific Audit (2026-12-22)

An audit of the UpstreamDrift golf-swing platform (physics kernels, engine adapters, motion matching, biomechanics, robotics, API, CI and documentation)
at commit `06eb3654b6e3`. It changes no source code. It contains this report, one page per audited domain, one draft
issue per finding, and an implementation plan written so that low-level agents can carry out the fixes.

| Document                                             | Purpose                                                                               |
| ---------------------------------------------------- | ------------------------------------------------------------------------------------- |
| This page                                            | Conclusions, root causes, Critical and High findings, limits of the audit             |
| [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)     | Waves, parallel lanes, agent protocol, gates, owner decisions                         |
| [LANES.md](LANES.md)                                 | Which issues can run in parallel, and shared files that need one owner at a time      |
| [domains/](domains/)                                 | One page per audited domain: coverage, what was verified correct, findings            |
| [issues/](issues/)                                   | One draft issue per finding: evidence, fix steps, tests, acceptance criteria          |
| [findings-index.csv](findings-index.csv)             | Every finding with severity, size, wave, dependencies and files                       |
| [verification.md](verification.md)                   | What the independent verifiers confirmed or corrected, and which findings were merged |
| [prior-findings-status.md](prior-findings-status.md) | Status of findings from earlier reviews                                               |
| [evidence/](evidence/)                               | Reproduction scripts and captured output cited by the issues                          |

The draft issues are files, not filed GitHub issues. The owner decides which to file.

## Conclusion

**The numerical kernels are sound. The layers around them are not yet reliable enough to trust without checking.**

The rigid-body operators, pendulum equations, ball-flight integrator, spatial algebra, closure projections and putting physics
were compared with independent derivations and other libraries, and most agreed to round-off. Defects concentrate one layer
up, where a correct kernel is turned into a reported number, a label, a verdict or a claim. Typical cases are a torque reported
without its gear ratio, a counterfactual that still contains the controls, a marker dropout treated as a position at the lab
origin, and an acceptance gate that passes when the solver failed.

Four consequences matter most:

1. **Motion matching can report a success it did not earn.** The tool verdict reads `PASSED` for every committed receipt it can
   load, including 18 whose own acceptance block says `REJECTED` (`UD-H-02`). The ingestion step looks for a key that no receipt
   contains (`UD-G-03`), a failed solve still passes (`UD-G-01`), and club and body targets taken from one capture can be 32 to
   66 ms apart (`UD-H-01`).
2. **Inverse dynamics and counterfactuals disagree with their own definitions on several paths.** The MuJoCo motion-capture solver
   returns zero torque for any acceleration (`UD-C-01`), Drake's drift omits joint damping (`UD-D-01`), and three engine paths
   show a gravity holding torque as ZVCF (`UD-Q-02`).
3. **Some model parameters are wrong by large factors.** Examples are a tenfold clubhead inertia (`UD-A-02`), actuator limits of
   10 to 19.5 kN·m (`UD-C-03`) and radii of gyration assigned to the wrong axis or segment (`UD-K-01`, `UD-K-02`).
4. **Several gates that are meant to protect scientific claims cannot fail**, and about 16,400 tests run in no blocking lane
   (`UD-J-04`, `UD-F-03`, `UD-M-02`, `UD-P-04`, `UD-Q-03`).

No finding is rated Critical. Several defects that looked critical at first turned out, on review, to sit on paths that only a
library caller or a test reaches today. They will matter as soon as those paths are connected to a tool or to the API.

## Findings at a Glance

300 findings: 41 High, 200 Medium, 59 Low.

| Domain                                                                                                          | Critical | High | Medium | Low | Total |
| --------------------------------------------------------------------------------------------------------------- | -------: | ---: | -----: | --: | ----: |
| [UD-A](domains/UD-A.md) Shared Physics Core: Ball Flight, Aerodynamics, Impact, Contact, GRF                    |        – |    1 |     11 |   3 |    15 |
| [UD-B](domains/UD-B.md) Dynamics Kernels: Spatial Algebra, Screw Theory, ZTCF/ZVCF, Pendulum Models             |        – |    2 |     12 |   – |    14 |
| [UD-C](domains/UD-C.md) MuJoCo, MyoSuite and JAXSim Engine Layers                                               |        – |    6 |     17 |   1 |    24 |
| [UD-D](domains/UD-D.md) Pinocchio and Drake Engine Layers, Engine Protocol and Cross-Engine Consistency         |        – |    1 |      8 |   7 |    16 |
| [UD-E](domains/UD-E.md) OpenSim Engine Layer and Muscle Models                                                  |        – |    1 |     10 |   6 |    17 |
| [UD-F](domains/UD-F.md) Simscape Multibody Models and MATLAB Analysis Code                                      |        – |    3 |     10 |   2 |    15 |
| [UD-G](domains/UD-G.md) Motion Matching Core (Kinematic/Kinetic Match, Cost, Inverse Dynamics, Counterfactuals) |        – |    4 |      7 |   4 |    15 |
| [UD-H](domains/UD-H.md) Motion Matching Pipeline, Club-Only Matching, Loaders and Matching Tools                |        – |    3 |     10 |   4 |    17 |
| [UD-I](domains/UD-I.md) Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig        |        – |    4 |     17 |   – |    21 |
| [UD-J](domains/UD-J.md) Estimation, Closed-Loop Null-Space Analysis, Perturbation and Optimisation              |        – |    1 |     10 |   2 |    13 |
| [UD-K](domains/UD-K.md) Biomechanics, Anthropometrics, Joint Angles, Spine, Injury and Lifting                  |        – |    2 |      9 |   7 |    18 |
| [UD-L](domains/UD-L.md) Model Generation, Humanoid Builder, Grip/Hand Contact, Club Data and Fitting            |        – |    5 |     14 |   2 |    21 |
| [UD-M](domains/UD-M.md) BunkerShot3D: Granular/Sand–Club–Ball Simulation and Its V&V                            |        – |    1 |      6 |   5 |    12 |
| [UD-N](domains/UD-N.md) Analytics Tools: Shot Patterns, Launch Monitors, Putting, Strokes Gained, Reporting     |        – |    2 |     10 |   1 |    13 |
| [UD-O](domains/UD-O.md) Robotics, Control, Learning, Neural Motion and Research Modules                         |        – |    – |     21 |   2 |    23 |
| [UD-P](domains/UD-P.md) Backend API, Security, Deployment, CI and Test-Suite Integrity                          |        – |    3 |      6 |   4 |    13 |
| [UD-Q](domains/UD-Q.md) Scientific Governance: Design Manual, SPEC, Ledgers and Validation Evidence Versus Code |        – |    1 |      9 |   2 |    12 |
| [UD-R](domains/UD-R.md) Findings Still Open From the 2026-10-16 Review                                          |        – |    1 |     13 |   7 |    21 |

Severity describes consequence, not certainty:

- **Critical**: a main result is wrong on a normal path, with no warning.
- **High**: a wrong number, a false claim or a gate that cannot fail, on a path a user or release decision relies on.
- **Medium**: wrong in a narrower case, or a defect that misleads without changing a main result.
- **Low**: small, latent or cosmetic.

## What Holds Up

- Featherstone operators agree with Pinocchio to about 4e-15, and the double and triple pendulum equations agree with an
  independent symbolic derivation to about 6e-14.
- The Rust ball-flight integrator matches an independent high-order solution to about 1e-6 m.
- The shared ZTCF/ZVCF evaluator implements the SPEC §4 definition exactly at a fixed state.
- Motion-matching rotation metrics, closure projection and null-space decomposition passed independent numerical tests.
- The grip bushing law, elastic-foundation contact, putting friction law and putter–ball collision match closed forms.
- The newer packages (force plates, QC gates, camera geometry, closed-loop null space, BunkerShot3D) label what they have not
  validated. Those honest labels were not counted as defects.
- The Critical finding of the October review, an arbitrary file read, is fixed and has regression tests.
- The remote-mode API enforces authentication centrally, and fork pull requests cannot reach the self-hosted runners.

## Root Causes

Most findings are instances of a few patterns. Fixing the pattern matters more than fixing the instances, because the
same pattern will otherwise return.

### Correct Kernels, Wrong Derived Quantities

A verified kernel is wrapped by code that uses a different mass model, unit, frame, sign or aerodynamic law. The wrapper is tested for shape and finiteness only.

Findings: `UD-A-01`, `UD-A-02`, `UD-A-05`, `UD-A-10`, `UD-R-02`, `UD-H-01`, `UD-H-03`, `UD-G-05`, `UD-G-06`, `UD-I-04`, `UD-I-09`, `UD-C-09`, `UD-M-01`, `UD-B-01`, `UD-B-02`, `UD-B-03`, `UD-B-06`, `UD-C-01`, `UD-C-02`, `UD-C-03`, `UD-C-05`, `UD-C-12`, `UD-C-13`, `UD-E-02`, `UD-E-04`, `UD-F-01`, `UD-G-02`, `UD-L-01`, `UD-L-04`, `UD-L-07`, `UD-N-01`, `UD-N-04`, `UD-O-08`.

### ZTCF and ZVCF Mean Different Things in Different Places

SPEC §4 is clear, but engines, GUIs, scripts and documents use at least three definitions. Fix the contract first, then the adapters.

Findings: `UD-Q-01`, `UD-Q-02`, `UD-D-07`, `UD-D-01`, `UD-D-03`, `UD-B-04`, `UD-C-04`, `UD-C-06`, `UD-C-08`, `UD-C-11`, `UD-E-03`, `UD-F-02`, `UD-G-07`, `UD-J-12`.

### Gates and Validators That Cannot Fail

A check compares a value with itself, accepts a missing input, reads the wrong key, or tests the form of a record and not its content.

Findings: `UD-A-07`, `UD-A-08`, `UD-A-12`, `UD-D-04`, `UD-D-08`, `UD-G-01`, `UD-G-03`, `UD-G-04`, `UD-G-15`, `UD-R-09`, `UD-R-12`, `UD-R-13`, `UD-R-15`, `UD-H-02`, `UD-H-06`, `UD-H-07`, `UD-H-11`, `UD-H-17`, `UD-I-21`, `UD-J-03`, `UD-J-04`, `UD-L-16`, `UD-M-02`, `UD-M-03`, `UD-N-08`, `UD-Q-03`, `UD-Q-04`, `UD-Q-05`.

### Placeholders Presented as Results

When a model, solver or package is missing, the code returns zeros, defaults or invented values with a success status.

Findings: `UD-B-13`, `UD-C-07`, `UD-C-21`, `UD-C-22`, `UD-D-15`, `UD-E-09`, `UD-E-10`, `UD-E-11`, `UD-F-05`, `UD-F-12`, `UD-H-13`, `UD-I-10`, `UD-L-05`, `UD-L-06`, `UD-L-08`, `UD-L-13`, `UD-L-18`, `UD-N-02`, `UD-O-05`, `UD-O-06`, `UD-P-07`.

### Missing or Irregular Data Treated as Measurements

Gaps, blank fields, wrapped angles and unknown units become ordinary numbers and reach the analysis.

Findings: `UD-I-01`, `UD-I-02`, `UD-I-03`, `UD-I-05`, `UD-I-06`, `UD-I-08`, `UD-I-13`, `UD-H-10`, `UD-K-04`, `UD-K-05`, `UD-K-17`, `UD-N-12`, `UD-E-08`.

### Duplicate Implementations That Have Drifted

The same quantity is computed in two or more places, often in Python and Rust, and the copies differ or share one error that a parity test then locks in.

Findings: `UD-A-10`, `UD-B-10`, `UD-E-05`, `UD-E-06`, `UD-E-12`, `UD-E-14`, `UD-G-12`, `UD-I-07`, `UD-I-12`, `UD-J-10`, `UD-K-01`, `UD-K-02`, `UD-K-06`, `UD-K-09`, `UD-K-16`, `UD-L-02`, `UD-L-03`, `UD-L-14`, `UD-G-09`, `UD-I-11`, `UD-E-13`.

### Adapters Tested Only Against Mocks

Engine code is tested with a mock that has the interface the author expected, so real engines behave differently and no required check notices.

Findings: `UD-D-02`, `UD-D-05`, `UD-D-08`, `UD-D-09`, `UD-E-01`, `UD-F-03`, `UD-F-04`, `UD-F-13`, `UD-O-02`, `UD-Q-04`, `UD-P-04`, `UD-P-03`.

## Critical and High Findings

The verification column says whether an independent verifier, who did not write the finding, reproduced or re-read it.

| ID                                                                                          | Severity | Finding                                                                                                              | Verification     | Size |
| ------------------------------------------------------------------------------------------- | -------- | -------------------------------------------------------------------------------------------------------------------- | ---------------- | ---- |
| [`UD-A-02`](issues/UD-A-02-correct-the-tenfold-clubhead-moment-of-inertia-defaults-in-t.md) | High     | Correct the Tenfold Clubhead Moment-of-Inertia Defaults in the Swing→Flight Pipeline                                 | Confirmed        | S    |
| [`UD-B-01`](issues/UD-B-01-make-the-golfer-dynamics-use-the-upper-body-mass-and-shoulde.md) | High     | Make the Golfer Dynamics Use the Upper-Body Mass and Shoulder Offset That Its Kinematics, Energy and GUI Presets Use | Confirmed        | M    |
| [`UD-B-02`](issues/UD-B-02-make-golfer-wrist-torques-and-wrist-damping-act-on-the-mecha.md) | High     | Make Golfer Wrist Torques and Wrist Damping Act on the Mechanism Instead of on Dangling Coordinates                  | Confirmed        | S    |
| [`UD-C-01`](issues/UD-C-01-make-inversedynamicssolver-compute-required-torques-use-the.md)  | High     | Make `InverseDynamicsSolver.compute_required_torques` Use the Prescribed Acceleration                                | Confirmed        | S    |
| [`UD-C-02`](issues/UD-C-02-report-actuator-torque-and-power-in-joint-space-include-gear.md) | High     | Report Actuator Torque and Power in Joint Space (Include Gear)                                                       | Confirmed        | S    |
| [`UD-C-03`](issues/UD-C-03-correct-golf-model-actuator-limits-gear-ctrlrange-is-10-19-5.md) | High     | Correct Golf-Model Actuator Limits (`gear × ctrlrange` Is 10–19.5 kN·m)                                              | Confirmed        | M    |
| [`UD-C-07`](issues/UD-C-07-stop-presenting-placeholder-stick-figures-as-validated-myosu.md) | High     | Stop Presenting Placeholder Stick Figures as Validated MyoSuite Musculoskeletal Models                               | Confirmed        | S    |
| [`UD-C-08`](issues/UD-C-08-retire-or-repair-biomechanicalanalyzer-compute-counterfactua.md) | High     | Retire or Repair `BiomechanicalAnalyzer.compute_counterfactuals`                                                     | Confirmed        | M    |
| [`UD-C-09`](issues/UD-C-09-fix-induced-acceleration-totals-per-actuator-contributions-a.md) | High     | Fix Induced-Acceleration Totals, Per-Actuator Contributions and Their GUI Labels                                     | Confirmed        | M    |
| [`UD-D-01`](issues/UD-D-01-drake-drift-and-ztcf-omit-joint-damping-and-spring-force-ele.md) | High     | Drake Drift and ZTCF Omit Joint Damping and Spring Force Elements                                                    | Confirmed        | S    |
| [`UD-E-01`](issues/UD-E-01-make-opensimphysicsengine-step-apply-the-controls-set-by-set.md) | High     | Make `OpenSimPhysicsEngine.step` Apply the Controls Set by `set_control`                                             | Confirmed        | S    |
| [`UD-F-01`](issues/UD-F-01-use-angular-velocity-not-linear-velocity-for-2d-shoulder-and.md) | High     | Use Angular Velocity, Not Linear Velocity, for 2D Shoulder and Elbow Angular Work                                    | Confirmed        | S    |
| [`UD-F-02`](issues/UD-F-02-make-the-2d-ztcf-and-zvcf-partition-the-same-torques-at-the.md)  | High     | Make the 2D ZTCF and ZVCF Partition the Same Torques at the Same State                                               | Confirmed        | L    |
| [`UD-F-03`](issues/UD-F-03-repair-the-simscapeadapter-matlab-contract-and-make-its-test.md) | High     | Repair the SimscapeAdapter MATLAB Contract and Make Its Tests Able to Fail                                           | Confirmed        | M    |
| [`UD-G-01`](issues/UD-G-01-fail-the-kinetic-match-verdict-when-the-allocation-did-not-s.md) | High     | Fail the Kinetic-Match Verdict When the Allocation Did Not Solve                                                     | Confirmed        | S    |
| [`UD-G-03`](issues/UD-G-03-read-the-acceptance-engine-s-verdict-and-require-the-receipt.md) | High     | Read the Acceptance Engine's Verdict and Require the Receipt Hashes on Ingestion                                     | Confirmed        | S    |
| [`UD-G-05`](issues/UD-G-05-split-the-inverse-dynamics-derivatives-at-ball-impact-and-ap.md) | High     | Split the Inverse-Dynamics Derivatives at Ball Impact and Apply the Ball Force                                       | Confirmed        | M    |
| [`UD-G-06`](issues/UD-G-06-pass-a-contact-mask-so-airborne-feet-carry-no-ground-force.md)   | High     | Pass a Contact Mask so Airborne Feet Carry No Ground Force                                                           | Confirmed        | M    |
| [`UD-H-01`](issues/UD-H-01-put-the-body-target-on-the-club-s-raw-clock-and-fix-the-impa.md) | High     | Put the Body Target on the Club's Raw Clock and Fix the Impact Index Base                                            | Confirmed        | M    |
| [`UD-H-02`](issues/UD-H-02-read-the-receipt-s-acceptance-block-instead-of-defaulting-th.md) | High     | Read the Receipt's Acceptance Block Instead of Defaulting the Tool Verdict to PASSED                                 | Confirmed        | S    |
| [`UD-H-03`](issues/UD-H-03-map-workbook-event-samples-onto-the-time-base-the-starting-p.md) | High     | Map Workbook Event Samples Onto the Time Base the Starting Pose Matcher Actually Displays                            | Confirmed        | M    |
| [`UD-I-01`](issues/UD-I-01-treat-dropped-out-markers-as-missing-through-gap-fill-filter.md) | High     | Treat Dropped-Out Markers as Missing Through Gap Fill, Filter and Resample                                           | Confirmed        | L    |
| [`UD-I-02`](issues/UD-I-02-parse-bvh-channels-and-offsets-instead-of-assuming-three-xyz.md) | High     | Parse BVH Channels and Offsets Instead of Assuming Three XYZ Rotations per Joint                                     | Confirmed        | M    |
| [`UD-I-04`](issues/UD-I-04-compute-pose-estimator-joint-angles-from-metric-coordinates.md)  | High     | Compute Pose-Estimator Joint Angles From Metric Coordinates and Stop Using Confidence as Depth                       | Partly confirmed | M    |
| [`UD-I-09`](issues/UD-I-09-stop-reporting-three-point-marker-angles-as-named-joint-rota.md) | High     | Stop Reporting Three-Point Marker Angles as Named Joint Rotations in SwingCaptureImporter                            | Confirmed        | M    |
| [`UD-J-04`](issues/UD-J-04-make-mosaic-qualification-gate-1-falsifiable-and-remove-hard.md) | High     | Make MOSAIC Qualification Gate 1 Falsifiable and Remove Hard-Coded Gate Inputs                                       | Confirmed        | M    |
| [`UD-K-01`](issues/UD-K-01-stop-copying-whole-trunk-and-mismatched-endpoint-gyration-ra.md) | High     | Stop Copying Whole-Trunk and Mismatched-Endpoint Gyration Ratios Onto Model Segment Lengths                          | Confirmed        | M    |
| [`UD-K-02`](issues/UD-K-02-correct-the-axis-meaning-of-de-leva-s-sagittal-and-transvers.md) | High     | Correct the Axis Meaning of de Leva's Sagittal and Transverse Radii of Gyration                                      | Confirmed        | M    |
| [`UD-L-02`](issues/UD-L-02-scale-the-legacy-humanoid-skeleton-with-stature.md)              | High     | Scale the Legacy Humanoid Skeleton With Stature                                                                      | Confirmed        | M    |
| [`UD-L-03`](issues/UD-L-03-put-legacy-humanoid-segment-centres-of-mass-and-shapes-betwe.md) | High     | Put Legacy Humanoid Segment Centres of Mass and Shapes Between Their Joints                                          | Confirmed        | M    |
| [`UD-L-05`](issues/UD-L-05-stop-urdfparser-inventing-1-kg-bodies-dropping-inertia-frame.md) | High     | Stop `URDFParser` Inventing 1 kg Bodies, Dropping Inertia-Frame Rotations and Using the Wrong Default Axis           | Confirmed        | M    |
| [`UD-L-06`](issues/UD-L-06-fix-mjcfconverter-euler-convention-inertia-frame-handling-fa.md) | High     | Fix `MJCFConverter` Euler Convention, Inertia-Frame Handling, Fabricated Inertials and Injected Damping              | Confirmed        | L    |
| [`UD-L-07`](issues/UD-L-07-compute-grip-loss-friction-demand-from-the-friction-carried.md)  | High     | Compute Grip-Loss Friction Demand From the Friction-Carried Loads, Not the Transverse Force                          | Confirmed        | M    |
| [`UD-M-01`](issues/UD-M-01-charge-the-particle-push-out-impulse-to-the-f1-contact-ledge.md) | High     | Charge the Particle Push-Out Impulse to the F1 Contact Ledger                                                        | Confirmed        | M    |
| [`UD-N-01`](issues/UD-N-01-make-the-putting-pace-law-use-the-same-slope-factor-as-the-r.md) | High     | Make the Putting Pace Law Use the Same Slope Factor as the Roll Integrator                                           | Confirmed        | S    |
| [`UD-N-04`](issues/UD-N-04-label-the-dashboard-gravity-induced-acceleration-correctly-a.md) | High     | Label the Dashboard "Gravity" Induced Acceleration Correctly and Compute It                                          | Partly confirmed | S    |
| [`UD-P-01`](issues/UD-P-01-security-finding-details-withheld.md)                            | High     | Security Finding (Details Withheld)                                                                                  | Confirmed        | S    |
| [`UD-P-03`](issues/UD-P-03-make-the-production-docker-image-able-to-import-the-api-and.md)  | High     | Make the Production Docker Image Able to Import the API, and Test That in CI                                         | Confirmed        | M    |
| [`UD-P-04`](issues/UD-P-04-run-the-whole-selected-test-suite-on-a-blocking-lane-and-rem.md) | High     | Run the Whole Selected Test Suite on a Blocking Lane and Remove the No-Op Dry-Run                                    | Confirmed        | L    |
| [`UD-Q-02`](issues/UD-Q-02-stop-serving-a-gravity-holding-torque-as-zvcf-in-the-drake-p.md) | High     | Stop Serving a Gravity Holding Torque as "ZVCF" in the Drake, Pinocchio and MuJoCo Paths                             | Confirmed        | M    |
| [`UD-R-01`](issues/UD-R-01-security-finding-details-withheld.md)                            | High     | Security Finding (Details Withheld)                                                                                  | Confirmed        | S    |

Medium and Low findings are listed on the domain pages and in the index.

## How the Audit Was Done

The repository was divided into 18 domains. Each had its own auditor, who read the scientific kernel of the domain in full,
searched the rest, and recorded both in a coverage ledger. Auditors were told to assume the code was wrong and then to try to
refute their own findings. Wherever the environment allowed, a finding was reproduced by running the repository's code against
an independent reference: a closed form, a symbolic derivation, or another library.

A second reviewer then tried to refute each Critical and High finding. No finding was refuted, but many were narrowed or lowered in severity. The results are in
[verification.md](verification.md).

Independent references included Pinocchio, MuJoCo, Drake 1.60, OpenSim 4.6, SciPy and symbolic derivations.

Of the 41 Critical and High findings, 39 are marked “Confirmed”, 2 are marked “Partly confirmed”.
Medium and Low findings were not independently re-verified. They rest on the auditor's own reproduction or reading and an
automated check that every cited file exists. Every issue therefore starts by reproducing the defect with a failing test.

## Limits

- **Coverage is broad, not total.** The repository has more than a million lines. Each domain page lists what was read in full,
  what was only searched and what was not examined. Absence of a finding there is not evidence of correctness.
- MATLAB, JAXSim, MyoSuite and PyTorch were not available. Findings about them come from reading, from decoding committed result
  files, or from an equivalent model, and say so.
- `vendor/ud-tools` was not initialised. A Tools checkout at a different commit stood in for the pinned revision, so results that
  depend on Tools code must be repeated against the pin.
- No finding is a measurement of a real golfer. The audit tests internal and mathematical correctness, not validity against
  human data.
- Medium and Low findings were not re-verified by a second reviewer. Each issue therefore starts by reproducing the defect.
- Literature values were checked from the repository's own sources, from standard results or from recollection where no source
  could be fetched. Issues say which.

## Security Findings

This repository is public. Each finding in the security category appears here only by ID, audit domain, severity, size and how it
was confirmed. The full write-ups, with the files to change and the order, were given to the repository owner, who can open private
advisories as `SECURITY.md` describes.
