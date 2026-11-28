<!--
  TEMPLATE VERSION: 1.0.0
  LAST UPDATED: 2026-06-18

  This is the canonical specification template for all repositories in the
  D-sorganization fleet. Every repo MUST have a SPEC.md at its root.

  INSTRUCTIONS:
  1. Copy this template to the root of your repository as SPEC.md
  2. Fill in every section — leave nothing as "[TODO]"
  3. Keep this document updated with every PR that changes functionality
  4. CI will block merges if SPEC.md is stale (source changed but spec didn't)

  AUDIENCE: This document is designed for both human developers AND AI agents.
  Write clearly, use concrete examples, and avoid ambiguity.
-->

## SPEC Ownership and Update Cadence

- **Owner:** @diete (responsible for accepting SPEC.md edits)
- **Update triggers (mandatory):**
  - Any PR that adds, removes, or moves a top-level `src/` package or a public
    engine adapter must update §6 (Component Locations) and §7 (Feature Status).
  - Any PR that changes the version in `pyproject.toml` must update §1 (Identity).
  - Any PR that changes a CI gate threshold must update §X (Quality Gates).
- **Review cadence:** SPEC.md is reviewed for staleness on every release
  (per `docs/operations/release-runbook.md`, see #3842).

## 1. Identity

| Field                   | Value                                              |
| ----------------------- | -------------------------------------------------- |
| **Repository Name**     | `UpstreamDrift`                                    |
| **GitHub URL**          | `https://github.com/D-sorganization/UpstreamDrift` |
| **Owner**               | D-sorganization                                    |
| **Primary Language(s)** | Python 3.11+, Rust, TypeScript                     |
| **License**             | MIT                                                |
| **Current Version**     | 2.1.3                                              |
| **Spec Version**        | 1.0.720                                            |
| **Last Spec Update**    | 2026-09-10                                         |

## 2. Purpose & Mission

UpstreamDrift is a multi-physics golf swing biomechanical simulation platform that consolidates five leading physics engines (MuJoCo, Drake, Pinocchio, OpenSim, MyoSuite) for cross-validated biomechanical analysis. It enables researchers and biomechanists to simulate human movement across models ranging from simplified 2-DOF pendulums to complex 290-muscle musculoskeletal systems, providing a unified interface for comparative physics analysis and professional-grade visualization.

## 3. Goals & Non-Goals

### Goals

- Integrate and cross-validate five physics engines (MuJoCo, Drake, Pinocchio, OpenSim, MyoSuite) for biomechanical analysis
- Provide biomechanical analysis tools including inverse kinematics (IK), inverse dynamics (ID), and muscle dynamics modeling
- Enable motion capture integration and trajectory optimization
- Offer multiple control schemes (impedance, admittance, hybrid) for simulated systems
- Deliver professional GUI with real-time 3D rendering for simulation visualization
- Expose FastAPI REST backend for programmatic access and integration
- Support desktop deployment via Tauri application framework
- Provide MATLAB/Simulink integration for cross-platform workflow compatibility
- Implement reinforcement learning integration for learning-based control policies
- Support models ranging from educational 2-DOF pendulums to complex 290-muscle systems

### Non-Goals

- Not a general-purpose physics engine; focused exclusively on biomechanical simulation
- Not intended for non-biomechanical simulations (rigid body dynamics, fluid dynamics, etc.)
- Not a replacement for domain-specific tools (OpenSim for clinical analysis, MATLAB for controls research)

## 4. Architecture Overview

### Instantaneous ZTCF / ZVCF Component Contract

At a fixed achieved state, **ZTCF is the drift component**: set the declared
applied torque to zero while retaining the velocity-dependent, gravity, and
other autonomous terms of the declared plant. **ZVCF is the control
component**: evaluate `M(q)^{-1} τ` with velocity and gravity terms zeroed.
This is the instantaneous split `xdot = f(x) + G(x)u`: ZTCF is `f(x)` and
ZVCF is `G(x)u` (here `G(x)` is the input map; lowercase `g(q)` is reserved
for gravity generalized force). Their sum matches total acceleration at the
same fixed state under the declared split. The decomposition is exact at a
fixed state and is **not additive over integrated trajectories**. This
restores the original MATLAB meaning and reverses #11553's later naming.

### Recent Spec Updates

- **2026-09-03** - Made the tag-driven release able to produce a wheel at all
  (issue #9449). `build_hooks.py` refuses to package once `CI` is set and
  `ui/dist` is absent, but `release.yml`'s `build` job never compiled the
  frontend, so the PEP 517 backend failed and tag `v2.1.1` published no
  release, wheel, SBOM, or PyPI distribution. The `build` job now installs
  Node 24 with an `ui/package-lock.json`-keyed npm cache, runs `npm ci` and
  `npm run build` in `ui/`, and asserts `ui/dist/index.html` before
  `python -m build`. Because `_register_ui_bundle` only warns when the bundle
  is missing, the release-blocking wheel smoke suite now asserts that the
  published wheel carries the `ui/dist` payload including a compiled
  `ui/dist/assets/*.js` bundle, and that the wheel version equals the
  `pyproject.toml` version and, on a tag run, the tag itself. A failed tag is
  recovered by fixing forward to the next patch version rather than moving a
  published tag; `docs/operations/release-runbook.md` carries the procedure.

- **2026-08-22** - Made the modular Docker build boundary independently
  verifiable for issue #8996. Reusable pinned-Tools setup emits the exact
  `vendor/ud-tools` gitlink plus a deterministic SHA-256 over the minimal
  Tools-owned package roots. The modular build copies only those roots and
  verifies the digest without relying on Git metadata. Missing roots,
  symlinks, malformed attestations, incomplete source sets, and content drift
  fail closed. The Hatch hook loads its adjacent canonical helper by file path
  so isolated PEP 517 builds do not depend on the repository root being on
  `sys.path`. Constructor-compatible Hatchling test doubles and explicit suite
  isolation make package-boundary tests independent of collection order. All
  supported image definitions reassert scanner-fixed `msgpack` 1.2.1 and
  `setuptools` 83.0.0 after their final dependency layer, while both runtime
  Dockerfiles retain pip 26.2.1. This closes GHSA-6v7p-g79w-8964,
  CVE-2025-47273, and PYSEC-2026-3447 in the resolved container rather than
  suppressing Trivy or pip-audit. Production runtime targets then remove pip
  after their dependency environments are finalized, eliminating pip's
  embedded third-party SBOM and vendored build surface. The training stage
  explicitly restores the audited builder environment because it is the only
  downstream stage authorized to install packages. The modular builder also
  copies both force-included launcher modules before feature installation, so
  isolated package metadata generation matches the declared wheel surface.

- **2026-08-21** - Resolved the dual aero-coefficient-set discrepancy (issue
  #8978, epic #8965 WS2): the multi-model ball-flight framework's
  Waterloo/Penner set is now a named, provenance-documented
  `AeroCoefficientSet` (`WATERLOO_PENNER_COEFFICIENTS`) that shares the Penner
  lift shape with `ball_properties.py` (single source) while keeping its
  deliberate constant-spin calibration (cd1 = 0.05, lift cap 0.155) distinct
  from the core simulator authority (cd1 = 0.25, cap 0.26). Every
  `FlightResult` and REST `/tools/ball-flight/simulate` response now carries
  the model's coefficient dictionary for attribution, the calc sheet documents
  both families with parity-gated markers, and
  `tests/unit/physics/test_aero_coefficient_authority.py` pins each public
  entry path to its declared set.

- **2026-08-21** - Pinned the proximal--distal companion consumer to protected
  Tools merge `1664d806df8a2c7b184d2d3fbcea93b714caaee5`. The launcher authority
  and gitlink now agree on one immutable provider, and the pendulum-simulator
  launcher is included in the Tools-source contract. Cross-repository
  qualification verifies the complete ordered 18-run rotating-base catalog,
  its 13 valid cases and adverse indices 6/7/8/15/16, the exact qualified-study
  and catalog digests, and every run's nonanatomical-coordinate,
  unavailable-human-validation, and unsupported-coaching boundaries. No solver
  or catalog is copied into UpstreamDrift, and this transport qualification does
  not promote the model to anatomical, empirical, or coaching evidence. The
  standalone package build now retains a 30-minute execution budget so a cold
  pinned-Tools checkout, frontend build, wheel-content gate, and artifact upload
  can complete without the previous 15-minute timeout canceling a valid upload.

- **2026-08-20** - Added attested session-unit longitudinal analysis under
  contract `launch-monitor-longitudinal-session/1.0.0`. Trusted, distinct
  player/session/order evidence is mandatory. Shots collapse into equal-weight
  player/session/stratum cells before per-player descriptive slopes and pooled
  player-fixed-effects OLS with player-clustered finite-sample uncertainty.
  Strata, confounders, missingness, unavailable states, units, lineage, and
  source-linked backing remain explicit; shot-level inference, causal
  improvement, and automatic interpretation of metric direction are false.
- **2026-08-20** - Added canonical player covariation and population synthesis
  under contract `launch-monitor-player-covariation/1.0.0`. Selected-pair
  results distinguish pooled, player-centered, between-player, and per-player
  associations; fixed- and DerSimonian-Laird random-effects Fisher-z summaries
  report Q, tau-squared, and I-squared heterogeneity. Trusted explicit player
  identity is mandatory and remains separate from session/order evidence.
  Missing rows, ineligible groups, constant variables, insufficient population
  evidence, units, vendor/model provenance, and source-joinable backing hashes
  remain explicit. The bounded deterministic pair scan is exploratory, retains
  unavailable pairs, and warns about multiplicity, aggregation reversal,
  causality, and population-generalization limits.
- **2026-08-20** - Added immutable, aggregate-only launch-monitor dataset jobs
  under contract `launch-monitor-dataset-job/1.0.0`. A request identifies a
  server-authorized opaque root and exact repository, commit, corpus-manifest
  SHA-256, deterministic Parquet-content SHA-256, and expected row count; it
  cannot carry rows, paths, URLs, SQL, or arbitrary query text. Verification
  fails closed on checkout, lineage, content, or count mismatch. The initial
  source-summary, metric-summary, and correlation allowlist suppresses groups
  below ten rows and bounds result/page sizes. Production route registration
  requires the existing bearer authentication dependency; source outputs omit
  filenames, raw URLs, server paths, and observations. FastAPI lifespan joins
  bounded worker threads, and capacity exhaustion is a retryable HTTP 429.
- **2026-08-20** - Added the canonical source-backed strokes-gained authority
  under `src/tools/launch_monitor_model/`. The contract requires complete
  start and finish course states and a versioned, licensed, HTTP(S)-sourced,
  SHA-256-verified expected-strokes baseline. It interpolates only within an
  exact lie/context/target stratum, fails closed on extrapolation, retains row
  and dataset hashes plus backing benchmark values and exclusions, and reports
  uncertainty as unavailable when the source supplies no standard errors.
  Trusted identifiers and numeric ordering are required for grouped or
  longitudinal summaries. A separate outcome-proxy contract reports
  target-relative radial error but is structurally forbidden from claiming
  strokes gained. FastAPI publishes both contracts and their generated OpenAPI
  types for React consumers; these descriptive results make no causal,
  device-emulation, device-certification, or independent endorsement claim.
- **2026-08-20** - Recovered BunkerShot3D cross-tier plumbing and MPM code verification
  inside CI architecture and file budgets (issue #8743, #8741). Brings `solvers/mpm/verification.py`
  and `bunker_shot_gui/bridge.py` inside budget gates, verifying 177 tests across conservation,
  analytic elastic column, GCI mesh convergence, and F0 cross-check cases without regressions.
- **2026-08-19** - Corrected the AI provider-adapter tests that had not
  followed deliberate implementation changes (issue #8771). 19 tests under
  `tests/unit/shared_python/ai/adapters/` fail on `main`; ten of them are
  test-side and are fixed here. The base-adapter test double never gained the
  `list_models` / `thinking_capabilities` methods #5635 made abstract for the
  chat-dock dropdowns. Ollama and OpenAI usage assertions still named
  provider-specific token keys that #2763 replaced with a canonical
  input/output/total triple. Gemini error tests still expected transport
  failures rendered as model content, which #3179 deliberately replaced with
  typed raises, and its streaming test predated #2763's guarantee that every
  stream ends with exactly one `is_final=True` chunk. Each is updated to
  assert the contract by name rather than having its number loosened.
  Separately, `test_gemini_adapter.py` stubbed `google.generativeai` with a
  bare `MagicMock`, which auto-creates any attribute including `Client`, so
  the adapter's `HAS_GEMINI_CLIENT` probe came out true under test and nine
  tests exercised the per-instance Client branch while asserting against
  `configure` / `GenerativeModel` mocks nothing ever touched; the legacy
  branch is pinned explicitly and the modern branch gets its own test. The
  remaining nine failures need canonical Tools source and are fixed in
  Tools PR #4574, arriving here through a `vendor/ud-tools` bump - the
  adapters are Tools-owned child copies and
  `test_tools_child_copy_contract.py` correctly refuses direct edits.

- **2026-08-19** - Closed the false-green hole in CI Standard's `tests` lane
  (issue #8771). `main` @ `6b68f94` reported `tests (3.11)` / `tests (3.12)`
  as successful without running the unit suite. The lane derives its scope
  from `git diff <base> HEAD`, but read that diff through
  `mapfile -t x < <(git diff ...)`, which discards git's exit code. The push
  diff base was not present in the shallow checkout, so all four diffs failed
  with `fatal: bad object 59ecef7d...`, every `changed_*` array came back
  empty, and the "no core Python/test/dependency changes detected" branch
  exited 0. The green badge covered 14 tests, not ~2,500. Three changes: the
  diffs are captured through files so the step's `-e` makes a failed diff
  fatal; an unresolvable diff base is now an explicit `::error::` and exit 1
  rather than an inferred "nothing changed"; and pushes to the default branch
  always run the full lane unscoped, because path-scoping is a pull-request
  latency optimisation and on trunk it lets a commit that touches no Python
  vouch for a suite it never ran. A genuine "nothing relevant changed" skip
  now emits a `::warning::` and a job-summary block stating that the suite was
  not executed, so a passing check can be told apart from a green suite. The
  same silent-failure shape in the `Check for core test relevant changes`
  pre-step is hardened identically, and `tests/ci/test_ci_infrastructure.py`
  gains two guards asserting the new contract - a failed diff cannot be
  read as "nothing changed", and trunk pushes are never path-scoped.
  pre-step is hardened identically.

- **2026-08-19** - Repaired all five `profile-size-matrix` Docker builds
  (issue #8771). `Dockerfile.modular`'s builder stage copies a deliberate
  minimal slice - `src/shared/python/__init__.py`, `engine_core/` and
  `feature_registry/` - so resolving a profile does not invalidate the layer
  cache on every source change. `scripts/docker/install_features.py` then did
  `from src.shared.python.feature_registry.features import get_feature`, and
  importing a submodule executes every parent package `__init__` first: once
  `src/shared/python/__init__.py` grew an eager `from . import ai`, and `ai/`
  is not in the slice, every modular image build died at `ImportError: cannot
import name 'ai' from partially initialized module`. The script now loads
  `features.py` from its path with no parent package, which is what its own
  comment always claimed ("read the features module in isolation") and what
  makes the builder slice self-sufficient regardless of what any package
  `__init__` later imports. `features.py` depends only on `dataclasses` and
  `typing`. The module is registered in `sys.modules` before execution
  because `@dataclass` resolves `cls.__module__` through it while processing
  the class body. `src/shared/python/__init__.py` is a Tools-owned child copy
  and is deliberately left untouched.

- **2026-08-19** - Git-ignored the test-run artefacts that have twice been
  committed at the repository root (issue #8771). The autouse
  `_prevent_repo_root_io` fixture chdirs every test into `tmp_path` so they are
  not produced (#7935), but nothing stopped them being staged once they
  existed: #8322 committed all nine (`base.csv`, `base.json`, `base.mat`, two
  `.provenance.json` files, three `pytest_report*.txt` and a one-off patch
  script) and #8747 had to delete them again while repairing the root-clutter
  gate. The names are now ignored, anchored to the root so the tracked
  `docs/research/.../base.csv` fixture is unaffected.
- **2026-08-19** - Restored `optional-stack-check (3.11)` (issue #8771). The
  lane failed on exactly three tests in `tests/unit/deployment/test_devices.py`,
  each asserting `not dev.connect()` for the SpaceMouse, VR-controller and
  haptic stubs, which raise `NotImplementedError` instead. #8322 made that
  change and kept the tests. It also deleted the reasoning: before #8322 each
  method returned `False` under a docstring explaining that "there is no
  hardware driver behind this class, so the honest answer is always 'not
  connected' (#7360)", and that the body it replaced had probed for an
  optional backend and returned `False` on both arms, making the stub look
  conditionally functional. Returning `False` is the contract the rest of the
  subsystem keeps: `BaseInputDevice.connect` returns `False`, the ROS2 and UDP
  controller stubs return `False` with tests asserting it, and
  `test_base_input_device` asserts it of the base class directly - so the
  three overrides were inconsistent with their own parent. #8322 additionally
  rewrote two of the three test files that cover these stubs
  (`tests/deployment/test_teleoperation.py` and
  `tests/deployment/wave5_deployment/test_teleoperation.py`, six assertions)
  from `assert not d.connect()` to `pytest.raises(NotImplementedError)`, and
  missed the third - which is the whole reason `optional-stack-check` went red
  while `unit-test-gate` did not. Before #8322 all three files asserted
  `False`. The implementation bodies, their rationale and the six rewritten
  assertions are all restored to their pre-#8322 text, so one contract holds
  across the subsystem again; the `#8058` tracking reference is kept and no
  test was skipped or deleted.

- **2026-08-16** - Scoped BunkerShot3D's camber-clamped flag so it cannot
  understate substitution (`src/bunkershot3d/geometry/lofting.py`,
  `src/tools/bunker_shot_gui/`, issue #8698, epic #8699). The observability
  work below left one boolean answering a narrower question than its name
  implied. `LoftedWedge.camber_was_clamped` compared the declared camber area
  against the band the **declared** sole width admits. Heel and toe relief
  narrows the sole toward the ends, and a narrower sole admits a narrower
  camber band, so the relieved stations are refitted to their own bands while
  the declaration itself is honoured — and the flag read `False` beside a
  non-empty `clamped_stations`. That is #8698's own failure mode, silent
  substitution invisible to a caller, reappearing through the simpler check.
  Measured at shipped resolution, three of the six shipped presets hit it:
  `sm9_58_m` declares 42.00 mm² inside its (38.70, 42.44) mm² band and refits
  3 of 17 stations; `acushnet_example_1` refits 5 of 17; `tour_shaved_heel_lob`
  refits 13 of 17. All three reported "not clamped".

  Resolved by renaming rather than redefining. Redefining a published boolean
  in place would have silently changed every existing caller's answer, which
  is the same failure mode one level up; the rename breaks loudly instead.
  `camber_was_clamped` becomes `aggregate_camber_was_clamped` (unambiguously
  the declared-versus-effective question), and a new `any_camber_was_clamped`
  is true when the declaration **or** any station was substituted, so a caller
  checking one boolean gets the honest answer and the flag cannot read `False`
  while `clamped_stations` holds anything. `camber_substitution_m2` becomes
  `aggregate_camber_substitution_m2`, which also ends its name collision with
  `StationCamber`'s per-station property. Both meanings are genuinely used, so
  a single flag could not serve: the workbench's camber-area line needs the
  aggregate because it prints the declared number, and the contact-patch
  caveat needs any-station. The camber-area line now also names the refitted
  station count, so an in-band declaration over refitted stations no longer
  renders as a clean number. `PATCH_CONFOUND_CAVEAT` is gated on the per-
  station account rather than the aggregate flag and is restated in terms of
  stations — gated on the aggregate it was silent on the default design, which
  is exactly when the caveat is needed.

- **2026-08-16** - Made BunkerShot3D's sole-camber substitution observable
  (`src/bunkershot3d/geometry/`, issue #8698, epic #8699). A wedge sole can
  only realise camber areas inside a band set by its width and bounce, so
  `build_wedge_mesh` fitted a declared `sole_camber_area_m2` that fell outside
  it to the nearest constructible value. That fit is physically correct and is
  retained — a narrow sole geometrically cannot host an arbitrarily large
  camber, and emitting an inconstructible section would be worse — but it was
  **unobservable**: `constructible_camber_range_m2` was not re-exported from
  `bunkershot3d.geometry` or the top level, and no result object carried the
  effective value back, so a caller who declared 48 mm² received a different
  sole and had no way to find out. Measured on a 77-point demo sweep, the
  clamp fired on 40 points and moved the effective camber over 24.5–61.6 mm²
  against a constant declared 48.0 mm².

  This matters most in `bunkershot3d.study`: a `MorrisDesign`,
  `SaltelliDesign` or `SobolIndices` run over sole width or bounce would
  attribute variance to a camber the user believes is pinned, and no
  diagnostic in the artifact would say so.

  Three complementary changes. (1) `loft_wedge()` returns a new `LoftedWedge`
  carrying `effective_camber_area_m2`, `constructible_camber_range_m2`,
  `aggregate_camber_was_clamped`, `any_camber_was_clamped`,
  `aggregate_camber_substitution_m2` and a per-station
  `StationCamber` account; `build_wedge_mesh()` is now a thin wrapper that
  returns only its mesh. (2) `constructible_camber_range_m2` is re-exported
  from `bunkershot3d.geometry` and the top-level package, and
  `DesignSpace.check_wedge_camber(geometry)` screens the corners of a design
  box against the band before a sweep spends solver time inside it — the wedge
  knowledge lives in `geometry/design_bounds.py` and is imported on call, so
  the study layer keeps its independence from the geometry package. (3)
  `CamberFit` makes silence opt-in: the default `CamberFit.STRICT` raises
  `InconstructibleCamberError` when a **declared** camber is outside the band,
  and `CamberFit.NEAREST` is the explicit opt-in to nearest-constructible
  behaviour. Relief-scaled stations are always fitted rather than refused,
  because that request is derived by the lofter rather than declared by the
  caller — but every substitution, declared or derived, is recorded.

  `STRICT` is the default because it is what the rest of the package already
  does: `build_sole_profile` raises for exactly this condition one layer down,
  `DesignSpace.sample` raises rather than silently lose Sobol' balance, and
  `WedgeGeometry.__post_init__` rejects inadmissible combinations. The lofter
  was the single place that downgraded a loud failure to a silent one.
  `InconstructibleCamberError` subclasses `BunkerShot3DValueError`, so
  existing `except ValueError` sites keep working. Per CLAUDE.md every guard
  `raise`s and none `assert`s, because `python -O` strips assertions.

  Two consequences fell out of making the check loud. Three shipped grind
  presets (`acushnet_example_2`, `acushnet_example_3`, `tour_shaved_heel_lob`)
  declared a camber area their own sole cannot carry, so their meshes had
  never matched their declarations; their `sole_camber_area_m2` — an
  `ESTIMATED` field in every preset — is corrected to a constructible value,
  and the patent-example helper now takes it per example because the band
  climbs steeply with bounce. And the workbench GUI
  (`src/tools/bunker_shot_gui/`) opts into `CamberFit.NEAREST` explicitly,
  because a designer dragging a bounce slider must keep getting a head to look
  at; having opted in, its evaluation report now states the camber area the
  head actually carries alongside the declared one.

- **2026-08-15** - Restored the two repository-hygiene guards
  (`tests/unit/repo_hygiene/test_vendor_submodule_clean.py` and
  `test_no_shadow_of_tools_shared.py`) to actually enforce. Both were
  introduced 2026-05-16 (#5623 / PR #5625) and reduced to stubs on 2026-08-01
  by consolidation commit 0575fb4b8 (#8322), which also emptied the shadow
  ledger and added four new shadows in the same commit. Three independent
  mechanisms kept them vacuous: neither file carried a suite marker, so
  `unit-test-gate`'s `-m "unit and ..."` selector never collected them; both
  called `pytest.skip` when `vendor/ud-tools` was absent, so they passed
  vacuously even when collected; and push-to-main runs are cancelled by
  `cancel-in-progress` concurrency (83 of the last 85), so the only lane that
  would collect them effectively never completed.

  A missing vendor tree now raises `AssertionError` when `$CI` is set and only
  skips on a developer machine, matching `test_tools_child_copy_contract.py`.
  The shadow ledger in `scripts/config/shadow_modules.yaml` is re-established
  as a no-growth ratchet: 32 grandfathered entries (28 from the original #5623
  baseline plus the 4 that #8322 added while the guard was off), each carrying
  a `tracking_issue` and a `sunset_date`. Bare name lists are rejected, expired
  sunset dates fail, and stale entries must be pruned, so the ledger can only
  shrink.

  The vendor-clean guard also carried a latent detection bug: it filtered
  `git status` lines for the prefix `vendor/ud-tools/` (trailing slash), but
  git collapses all submodule-internal state onto the gitlink entry whose path
  is exactly `vendor/ud-tools`, with flags `S<c><m><u>`. The predicate could
  never match. Detection now parses the sub-status field, so modified (`S.M.`)
  and untracked (`S..U`) content fail while a deliberate pointer bump (`SC..`)
  passes. A new `test_hygiene_guards_run_in_ci.py` asserts that every workflow
  job running this package materialises `vendor/ud-tools`, and that
  `unit-test-gate` does so before invoking pytest.

- **2026-08-15** - Restored input validation on the symbolic solver router
  (`src/shared/python/calc_backend/routers/symbolic_solver.py`, issue #8675).
  This file is a shadow copy of a module owned by the Tools repository. Tools
  hardened its copy on 2026-07-22 by guarding every `parse_expr` call with
  `validate_expression`; the shadow was forked on 2026-05-20 and never received
  that change, so it carried six fewer guards than upstream while keeping all
  four parse sites. The removal was not deliberate — `validate_expression` has
  no history in this file at all — it is drift by omission.

  The exposure was not theoretical. `sympy.parse_expr` is an _evaluating_
  parser, and all three affected endpoints (`/api/calc/symbolic/solve`,
  `/derivative`, `/simplify`) take their expression from the request body, so
  the input is remote by construction. Against the unguarded module,
  `__import__("os").getcwd()` executed and returned the server's working
  directory in the response error string, and `9**9**9**9` hung the worker
  in an uninterruptible bignum computation that the thread-based pytest
  timeout could not kill.

  The fix re-adds `from src.shared.python.safe_eval import validate_expression`
  (UD's own `src.`-prefixed convention, matching the sibling `ode_solver`
  router) and the four upstream call sites: both sides of an `lhs = rhs`
  equation, the bare-expression branch of `/solve`, and the single expression
  on `/derivative` and `/simplify`. Note that a `vendor/ud-tools` submodule
  bump cannot fix this: the submodule is unpopulated, and
  `src/shared/python` precedes it in resolution, so the shadow is what is
  actually imported.

  Regression coverage pins the guard to behaviour rather than to its presence:
  each endpoint must reject attribute-based calls, attribute access, and
  exponentiation bombs; legitimate work (`x**2 - 4 = 0`, `x^2` via
  `convert_xor`, `sin(x)**2 + cos(x)**2`) must still solve; the payload's
  observable side effect must never appear in a response; and an
  instrumented-ordering test asserts `parse_expr` never runs ahead of
  `validate_expression` on any path.

- **2026-08-14** - Rebuilt BunkerShot3D as a multi-fidelity wedge-design tool
  under epic #8607 (ADR-0032). The package is now organised around the design
  question — given two sole geometries, which performs better, in what
  conditions, and how confident are we — rather than around granular backends.
  Resolved DEM was demoted from the primary path on arithmetic, not preference:
  the previous canonical configuration held 50,000 grains at 0.4 mm in a
  0.4x0.3x0.1 m domain, a solid fraction of 1.4e-4 and a settled bed 0.023 mm
  deep, while a real 100 mm USGA base needs 2.1e8 grains, and the Chrono driver
  integrated at ~11,900x the Rayleigh stability limit by using the output
  sampling rate as its timestep. The default tier (F0) is now an analytic
  dynamic Resistive Force Theory solver at ~14 ms/shot, with DEM retained and
  explicitly labelled non-viable at true grain scale.

  New public surface: `bunkershot3d.{geometry,sand,domain,solvers,ball,metrics,
study,vandv,provenance,units}`, with subpackages re-exported by name and a
  curated flat set; `study` is lazily imported so `postproc` does not require
  the optimisation extras. The result schema is versioned (contiguous arrays
  replacing one HDF5 group per timestep, reader accepting v1 and v2) and every
  run carries a manifest with config and physics hashes, seeds, and a validity
  verdict.

  **Credibility, stated plainly: verification is real, validation is zero.**
  Observed orders are 1.004 (energy) and 2.001 (surface quadrature) against a
  closed-form integral, and an angular-momentum check catches axis swaps that
  leave the resultant force bit-identical. But no published data exists for ball
  launch, spin, head deceleration in sand, energy split or ejecta mass, so
  `ValidationComparison` refuses to construct such a comparison at all. The
  solver is used ~60x outside RFT's stated Fr < 0.4 envelope and ~20x beyond any
  published validation; `delta_h` and `lambda` are uncalibrated for a wedge, and
  every F0 coefficient is borrowed rather than measured. Out-of-envelope queries
  refuse rather than return a plausible number. See
  `docs/bunkershot3d/credibility.md`; `docs/bunkershot3d/comparison.md` was
  rewritten after seven of its eight claims were found to contradict the code.

- **2026-08-14** - Completed the release-level claim-review authority for epic
  #8557. All 36 release claims now link to supporting atomic claims, evidence,
  negative controls, falsifiers, uncertainty boundaries, a scientific
  disposition, and a remaining gate. Open review bookkeeping is zero while
  human self-stabilization, physical bilateral sensing, and other scientific
  gates remain explicitly untested or conditional.

- `src/shared/python/club_data/loader.py`: Replaced `.iterrows()` with `df.to_dict('records')` (spec-exempt: micro-optimization)

- **2026-08-14** - Reconciled all nine photographed momentum-transfer source
  points with inspectable evidence artifacts and a generated readiness audit.
  Eight retain bounded model answers, partial answers, or a negative
  general-rule result. MTQ-06, whether passive or drift-mediated transfer
  reduces timing precision beyond the adverse planar comparison and in people,
  remains unresolved. Candidate-census completion is now reported separately
  from 10 pending or in-progress release reviews.

- **2026-08-14** - Added MT-E08 subject-scaled spatial contact-closure audit.
  Six deterministic de Leva engineering profiles, three grip spans, and 61
  prescribed states per case expose hand-to-grip miss distances of
  0.171--0.616 m, with no sample meeting the registered 5 mm tolerance. Every
  local bilateral contact Jacobian still has rank six, demonstrating that local
  correction rank does not establish geometric closure. Closed-contact inverse
  kinematics with joint-limit and collision checks is now a precondition for
  compliant forward-contact, anatomical, passive-timing, slack, or human-
  strategy claims.

- **2026-08-14** - Qualified the MT-E07 bilateral point-force estimator over
  deterministic synthetic trajectories with normalized noise and cross-talk,
  cross-talk calibration residual, contact-center migration, and tracked-contact
  controls. Net-wrench-only inversion retains its manufactured axial allocation
  error despite numerical resultant closure. This is not calibration of a
  physical bilateral six-axis device and does not support anatomical or human
  strategy claims.

- **2026-08-14** - Added MT-E07 bilateral-wrench structural identifiability.
  Two separated three-axis point forces map to one net club wrench with rank 5
  and one equal-and-opposite axial null mode; adding one independent axial
  scalar closes that point-force rank gap. Two full six-axis hand wrenches map
  to net wrench with rank 6 and nullity 6, so net club wrench cannot recover
  individual bilateral allocation. Grip-span and proper-rotation controls,
  publication evidence, tests, claim adjudication, and the sensor-qualification
  plan are release artifacts. Practical noise/cross-talk, contact migration,
  muscle or scapular action, and governed human validation remain open.

- **2026-08-14** - Added the #8557 handwritten momentum-transfer agenda
  readiness contract. Nine independently testable points retain their present
  answer state, decisive next test, falsifier, data gate, model plan, and
  participant-held-out human stage in a generated fail-closed audit. Casting
  is definition-dependent and partly answered; broader timing precision remains
  unresolved beyond the adverse planar comparison. Issue #8556 remains the
  human-data blocker.

- **2026-08-13** - Adjudicated the transmission robustness chapter for #8557.
  All four registered programs remain nondominated in every held-out
  leave-one-case-out recomputation. The task map retains algebraic rank three
  but exposes scale-dependent practical rank and material held-out linearization
  error, preventing promotion of a local null space to a neural synergy.

- **2026-08-13** - Reconciled the forward distributed modal-shaft chapter
  under epic #8557. The regenerated hash-bound authority now records the
  preregistered 5% tip-deflection model-use screen and its observed 13.48%
  failure. The run remains evidence for numerical modal coupling, force-couple
  geometry controls, and timestep behavior, but quantitative linear-shaft,
  equipment, human, and coaching inferences are rejected for this baseline.

- **2026-08-13** - Adjudicated both counterfactual chapters under epic #8557.
  The legacy MATLAB killswitch is now classified as a rerun-based pointwise
  sampler, and its `DELTA` force-work columns are explicitly rejected as an
  additive actuator or muscle-work partition. The forward matched-state bundle
  now samples the command at every state time including the terminal endpoint,
  records affine closure and interpolation contracts, hashes its complete
  declared source/data closure, separates 1 ms and 2 ms refinement from the
  0.5 ms reference, labels gravity/damping studies as nonadditive whole-model
  variants, and proves byte-deterministic evidence. All 45 chapter candidates
  map into PD-CLAIM-093 through PD-CLAIM-103; one paragraph already reviewed in
  an earlier chapter retains its stable identity, yielding 288 unique reviewed
  candidates overall. Human, bilateral-hand, anatomical, and universal-strategy
  conclusions remain untested.

- **2026-08-13** - Corrected and hardened the proximal-link velocity evidence
  under epic #8557. The paper and machine contract now use the actual relative
  coordinate convention (`q2` relative, `q1 + q2` absolute), include the
  achieved state in every reference-centered sweep, report finite-range and
  local slopes beside linear-fit adequacy, preserve all grid-selection limits,
  expose regression rank and conditioning plus Pareto coverage, distinguish a
  net planar wrist-interface force from either hand's anatomical load, refine
  the best fixed program at half timestep, hash the computational dependency
  closure, and prove byte-deterministic JSON/NPZ evidence. All 30 chapter
  candidates are mapped to PD-CLAIM-081 through PD-CLAIM-092; anatomical
  shoulder, thorax, bilateral-hand, and coaching conclusions remain untested.

- `src/shared/python/motion_matching/loaders/c3d.py`: Optimized `np.linalg.norm` to `math.hypot` inside `_shaft_quaternions` for better performance on small 3D vectors (spec-exempt: micro-optimization).
- **2026-08-12** - Added the interactive proximal--distal dynamics companion
  under epic #8511. UpstreamDrift now resolves the canonical sibling Tools
  provider and its dockable adapter instead of maintaining launcher-specific
  physics. The PyQt6 and React/Tauri clients share a validated experiment and
  glossary catalog covering double, triple, bilateral, counterfactual, and
  robustness studies. Interactive output is explicitly exploratory; scripted,
  frozen analyses remain the publication authority.

- **2026-08-12** - Added epic #8507's adversarial transmission and task-
  robustness tier: paired clock/state-trigger programs on common training and
  held-out perturbations, lower-tail speed and variability/load/effort
  objectives, explicit pathway and contact-power closure, a local task-null
  variance analysis, a machine-readable 12-item gap register, and four vector
  figures. All programs remain Pareto-nondominated; state triggering improves
  selected speed and planar face/path metrics while increasing peak hand force.
  Human self-stabilization, causal physiology, and coaching prescriptions remain
  untested or unsupported.

- **2026-08-12** - Expanded the proximal--distal resource with explicit
  reference-frame and point-transport equations, numerical power and virtual-
  work invariance checks, a reduced Hill-type redundancy and activation-history
  bridge, five canonical-pose adapter round trips, a question-to-engine ladder,
  five vector figure families, a normative terminology contract, a reviewer
  index, and an advanced falsification roadmap under epic #8505. Pose adapter
  closure is representation evidence only; subject-scaled anatomy, five-engine
  dynamics parity, and human validation remain open.

- **2026-08-11** - Added the continuous preparation-history falsifier for the
  arm--wrist transmission study. Both channels now start relaxed, load for 180
  ms, and retain their exact deflection and transmitted torque across the
  command transition; persistent directions remain engaged while complete role
  reversal crosses the declared dead zones. This is an abstract transmission
  history, not an anatomical backswing or muscle-activation model.

- **2026-08-11** - Adjudicated the independent proximal-to-distal technical
  review in epic #8499. Corrected the phase-integration boundary and replaced
  sampled COM differentiation with analytic acceleration, retained every
  geometric impact candidate with a reason-coded status, added 20--50 ms
  command-rise sensitivity, and narrowed finite-grid, actuator-work,
  pointwise-counterfactual, physiological, and coaching claims.

- **2026-08-11** - Replaced the obsolete fixed 1 MiB PDF ceiling with an
  artifact-integrity and repository-boundary policy. Changed PDFs must carry a
  valid `%PDF-` signature, files above GitHub's 50,000,000-byte recommendation
  are reported, and files beyond its 100,000,000-byte hard boundary fail. The
  manuscript optimizer still proves page, URI-link, and outline preservation;
  an explicit release-specific ceiling remains available when justified.

- **2026-08-11** - Added a coupled moving-base, two-hand, three-mode shaft
  experiment and a separate matched-task arm--wrist allocation/preload study.
  The latter holds an 8 N m club task exact while varying actuator subspace,
  quantifies internal load tradeoffs, and tests persistent-direction versus
  role-reversal commands over a declared dead-zone/time-constant grid. Both
  remain synthetic mechanism tiers; muscle, scapular, tissue-slack, equipment,
  human-performance, and universal-technique claims remain unsupported.

- **2026-08-18** - Added a first-class corpus entry point to the Launch
  Monitor Analytics workbench. A "Load Private Corpus" button on the Sessions
  tab and a matching File-menu action load every source in the authorized
  private corpus as one session per source (261,666 shots across 27 sources in
  about 3 seconds), through `MainWidget.load_private_corpus_sessions()`. The
  action is repeatable — already-loaded sources are skipped rather than
  raising — and fails closed with a dialog, not a traceback, when no
  authorized checkout or Parquet reader is present. The Trends and Dispersion
  tabs remain inert for corpus data because the corpus carries no capture
  timestamp or lateral carry; both gaps are tracked as data-authority issues
  #18 and #19 and are recoverable from retained native fields.
- **2026-08-19** - Bound the Launch Monitor Analytics Dispersion and Trends
  tabs to corpus data. The data authority now extracts lateral carry, flight
  time, and a capture date, and `launch_monitor.corpus` maps them onto the
  canonical `lateral_carry` (m), `flight_time` (s), and `captured_at` fields.
  Both tabs were previously inert against the corpus for want of a lateral
  coordinate and a time column; they now run over 20,099 and 8,488 shots
  respectively. Column selection is filtered against the dataset schema, so a
  corpus pinned before those columns exist still loads.
- **2026-08-19** - Published Launch Monitor Analysis Contract v2 as the
  canonical cross-repository evidence envelope. The v2 API carries explicit
  unit authority, exact commit/source/transformation/backing-record lineage,
  missingness and exclusions, uncertainty, vendor/model provenance, and typed
  available/partial/unavailable states. Player grouping requires an explicitly
  trusted identifier and evidence; session, club, filename, source layout, and
  row order are never identities. Contract v1 remains available through its
  unchanged endpoint and a bounded compatibility adapter.
- **2026-08-18** - Connected Launch Monitor Analytics to the private shot
  corpus. `launch_monitor.corpus.load_private_corpus()` reads the data
  authority's source-partitioned Parquet corpus (261,666 shots across 27
  sources at current head) into the canonical schema via the importer's unit
  tables, with source/metric pushdown, lazy `pyarrow`, the established
  fail-closed `LAUNCH_MONITOR_DATA_ROOT` convention, and `apex_native`
  excluded as unit-ambiguous. Also repaired the bare `flight_models` import
  inside `kaggle_validation.compare_all_models_to_dataset()`, which only
  resolved under pytest's `pythonpath` and broke installed consumers.
- **2026-08-11** - Added the first UpstreamDrift consumer boundary for the
  canonical Tools ground-model contracts (Tools #4276). The headless gateway
  validates the exact flight-to-ground request/result and reference-execution
  v1 schemas before binding Tools parsers or execution, stays import-safe when
  the optional authority is absent, and preserves returned records and
  provenance unchanged. This is not a dependency pin or UI parity claim: the
  exact `vendor/ud-tools`/Cargo repin, FastAPI, PyQt, React, clean-install, and
  protected-release gates remain blocked on the reviewed Tools ground merge.
- **2026-08-13** - Ratified the cross-repository control-affine terminology
  contract for #8586. Canonical ZVCF now means an instantaneous fixed-
  configuration evaluation with velocity and declared applied control both
  zero; analysis schema 3.0.0 preserves the former control-retaining result as
  `zero_velocity_control_preserved_acceleration`. The proximal-distal evidence,
  constrained-reaction decomposition, engine protocol, paper, and regression
  tests distinguish the two quantities and link to AffineDrift's normative
  notation authority.
- **2026-08-11** - Added #8493 ground-reaction drift attribution: a
  frame-explicit constrained-contact reaction solver decomposes support
  reactions into configuration, velocity, control, and retained-external
  components; deterministic double-pendulum evidence verifies total, ZTCF, and
  ZVCF closure; and the scientific article defines measurement, identifiability,
  and human-data falsification boundaries without treating overlapping
  counterfactuals as additive effort fractions.
- **2026-08-11** - Prepared the local launcher UI-setup decomposition tracked by
  [#8490](https://github.com/D-sorganization/UpstreamDrift/issues/8490) from
  exact PR #8489 head `2f664d2beaddf7444b12f90080ae9897aea24fcc`.
  Navigation/sidebar/menu construction now lives in the private
  `_launcher_navigation_ui.py` mixin, while status/search/runtime/view/zoom
  construction and the historical top-bar widgets live in the private
  `_launcher_top_bar_ui.py` mixin. `UISetupManager` retains every historical
  method through inheritance or its compatibility facade, including dynamic
  manager-to-launcher rebinding and monkeypatch-sensitive exports.
- **2026-08-11** - Decomposed the launcher settings surface from exact draft
  PR #8486 head `624043537a5ab10aa7ef56dc61685a004b872c0c` without changing
  its public dialog/widget contract.
- **2026-08-11** - Decomposed the Simscape C3D viewer for #8485 without
  changing its public UI contract.
- **2026-08-10** - Added #8458 hand-path attribution: canonical pointwise
  ZTCF/control/ZVCF definitions; exact double-pendulum, one-arm, and closed-loop
  two-arm adapters; deterministic force-vector, impulse, power, work,
  joint/time-window, common/differential-mode, sensitivity, and closure
  evidence; and a bounded residual-couple preview hypothesis with explicit
  physiological limits. The final 106-page PDF uses contract-checked lossless
  object-stream compaction and preserves 110 URI links plus 122 outline entries.
- **2026-08-10** - Added #8446 two-hand passive-couple reproduction: a
  frame-explicit and tested wrench API, hash-traceable BASE/ZTCF/DELTA table
  exports, all-sample resultant/couple/power reconstruction, reversal and
  resampling analysis, grip-separation/orientation counterfactuals, eight
  publication figures, and a neutral chapter separating contact-force moment,
  free torque, resultant force, and power.
- **2026-08-10** - Added #8445 matched-state counterfactual persistence:
  deterministic commanded/zero-torque futures, 96 cut-time/horizon/timestep
  cases, state/force/power/work/speed divergence, torque-switch bracketing,
  gravity and damping ablations, a WSCG BASE-minus-counterfactual convention
  check, four publication figures, and a visually verified 58-page article.
- **2026-08-10** - Added the first interaction-force mechanisms slice for
  epic #8443 / issue #8444: exact double-pendulum wrist-force and force-power
  decomposition, tested Newton and moment balances, a matched-state
  torque-killswitch distinct from pointwise ZTCF, hash-registered WSCG source
  decks and chart extraction, seven publication figures, machine-readable
  evidence, and an expanded scientific chapter with explicit nonclaims and
  falsification tests.
- **2026-08-09** - Stabilized the Launch Monitor Analytics v1 consumer
  contract against the current Tools record contract. Dataset fingerprints
  now hash canonical ordered record content and ignore transient pandas index
  labels; the shared domain owns the single `1.0.0` version constant; FastAPI
  validates analysis mode, correlation method, and missing-data policy as
  closed enums; and the PyQt signal boundary converts user-correctable
  selection failures into accessible inline status. The parity fixture pins
  the observed Tools v1 fingerprint but does not claim an immutable Tools
  release or dependency pin.
- **2026-08-06** - Extended Launch Monitor Analytics with a UI-neutral,
  versioned flexible-analysis contract and matched PyQt/FastAPI surfaces.
  Users may select arbitrary numeric outcomes and predictors, Pearson,
  Spearman, or Kendall association, pairwise/listwise/fail missingness,
  Benjamini-Hochberg correction, grouped analysis, and OLS regression with
  confidence intervals, residual diagnostics, and deterministic dataset
  lineage. Aggregate observations remain excluded from regression; explicit
  aggregate correlations are labeled descriptive with an ecological-bias
  warning. Vendor-specific fields cannot be pooled across monitor vendors, and
  association or predictive fit is never presented as causal evidence.

- **2026-08-09** - Removed the real 832-shot launch-monitor trajectory CSV
  from the public repository. The historical validation loader now resolves its
  default dataset only from the authenticated private data authority named by
  `LAUNCH_MONITOR_DATA_ROOT`, and fails closed when that authority or its pinned
  source snapshot is unavailable. Explicit caller-provided paths remain
  supported for tests and user-owned data.

- **2026-08-09** - Refined the proximal-to-distal energy-transfer research
  package as a neutral, reproducible open resource. The report now distinguishes
  empirical evidence, model-derived results, and hypotheses; documents its
  applicability limits; and includes a deterministic 13-case, one-at-a-time
  parameter-sensitivity analysis over segment geometry, mass, plane inclination,
  and damping. Unit tests enforce the analysis contract and verify that the
  reported strategy ordering is reproduced for the defined cases. These
  simplified-model results are not a universal effect estimate or a coaching
  prescription.
- **2026-08-11** - Added the first bounded #4262 immutable Tools-provider
  source contract. Launcher entries with `provider: tools` now resolve only
  from the repository-pinned `vendor/ud-tools` gitlink, before generic sibling
  and installed-package providers; the five Tools launchers no longer serialize
  `../Tools` source roots. Authority requires the already-declared exact
  `ff4240217005e1415ca409fd124e50b64ee642d2` gitlink, matching clean checkout
  HEAD, current-superproject attachment, and a non-reparse vendor directory.
  Every resolved artifact, working directory, fallback, and Python path must
  remain under that authority after canonicalization. Missing, uninitialized,
  dirty, replaced, mismatched, or escaping sources report
  `provider_unavailable` and never fall back to mutable sibling/package input.
  Generic sibling-provider resolution is unchanged. This slice does not change
  the gitlink pin, accept an unvalidated `TOOLS_REPO_PATH`, or complete #4262.
- (spec-exempt: security fix) Fixed Command Injection in `pandas.DataFrame.query()` inside `rust_engine.py` (both `data_processor` and `data_processor_io`) by explicitly validating user expressions using an AST-based validator (`validate_pandas_formula`). This eliminates an arbitrary code execution vulnerability.

- **2026-08-05** - Retargeted #8345 P1's 3D putting workflow to `main`
  after the headless dynamics foundation merged. The FastAPI route executes the
  canonical Python collision/surface solver and returns a complete playback DTO;
  the React client uses TanStack Query, Zustand, and an R3F green/ball/putter
  scene with orbit controls, signed-spin marker, collision slowdown, adjustable
  hosel controls, responsive playback, and theme tokens.
- **2026-08-04** - Added #8345 P1's generated-contract 3D putting workflow.
  The FastAPI route executes the canonical Python collision/surface solver and
  returns a complete playback DTO; the React client uses TanStack Query,
  Zustand, and an R3F green/ball/putter scene with orbit controls, signed-spin
  marker, collision slowdown, adjustable hosel controls, responsive playback,
  and theme tokens. Migrated the UI stylesheet entry point to the required
  Tailwind v4 import/config syntax so responsive and theme utilities compile.
- **2026-08-05** - Hardened classic PyQt6 startup from nested worktrees.
  Tools-source discovery now walks workspace ancestors after honoring explicit
  and initialized vendored sources, so a worktree can locate the canonical
  sibling `Tools/src` checkout. An unavailable implicit Sidekick runtime
  disables only the optional sidebar; an explicitly configured incomplete
  `TOOLS_REPO_PATH` remains fail-closed. Focused regressions pin nested
  discovery and both fallback contracts.
- **2026-08-04** - Added the headless putting-dynamics foundation for #8345
  P2/P3/P4. `src/shared/python/putting_dynamics/` provides DbC-validated
  heterogeneous height/friction fields, seeded bumpiness, signed skid/overspin
  transition, rolling/rest modes, full-chord hole capture, and finite-mass
  putter-ball collision outputs including dynamic loft, slowdown, adjustable
  hosel position, and an attachment-point impulse wrench. The public-data
  review records verified sources, explicit assumptions, discrepancies, model
  defaults, and validation bands. Seventy focused unit tests pin analytic
  limits, determinism, symmetry, conservation, and the public façade.
- **2026-08-04** - Added the vendor-neutral Launch Monitor Analytics workbench
  (#8342). A canonical, unit-normalized shot schema and provenance-preserving
  import pipeline aggregate common TrackMan, Foresight, FlightScope, Garmin,
  SkyTrak, Uneekor, Full Swing, Rapsodo, and GSPro/Open Connect exports, with a
  generic mapping fallback. The PyQt6 workbench provides auditable treatment,
  correlation and partial-correlation mapping, regularized regression and an
  optional shallow neural network, matched-monitor agreement, dispersion, and
  actual-time longitudinal trend analysis. Associations and predictions are
  explicitly non-causal; unmatched monitor comparisons are descriptive only.
- **2026-07-27** - Corrected classic PyQt6 Diagnostics provider-manifest
  validation (#8121). The parent `models.yaml` check now validates only its 46
  directly declared tiles, while the separate runtime registry check retains
  all 75 parent and provider models. Computer control confirmed the repaired
  Diagnostics screen reports `Status: HEALTHY` with zero failed checks instead
  of falsely classifying 29 provider-only models as missing.
- **2026-07-27** - Extended the classic PyQt6 Sidekick acceptance contract for
  the selected Tools authority. The background API child now inherits the same
  validated Tools checkout as the sidebar and places its package roots before
  UpstreamDrift's partial shared packages, preventing
  `chat.websocket_protocol` import failures (#8120). The matrix
  also records the Tools #3950 warnings-as-errors Units regression and its
  verified `100 °C` to `212 °F` retest. A complete API-tree fault injection
  confirmed dynamic-port recovery, Chat reconnection, and close-time descendant
  cleanup without disturbing an unrelated port-8000 process.
- **2026-07-25** - Hardened classic PyQt6 Sidekick startup for #8102. The
  launcher selects an isolated loopback port when the historical default is
  occupied, exports one ephemeral launcher/API capability, verifies the child
  instance through `/readyz`, installs local Sidekick tools independently of
  Chat readiness, performs bounded child restarts, and loads the pinned Tools
  direct-package source before legacy aliases, copied sources, or mutable
  sibling sources. An explicit `TOOLS_REPO_PATH` is authoritative and fails
  closed when invalid rather than silently mixing with vendored or sibling
  sources. Each automatic restart revalidates a dynamically selected API port
  and selects a new free loopback port when necessary while preserving the
  launcher's capability and instance identity; explicitly configured ports
  remain unchanged. Host close also delegates to the canonical sidebar
  shutdown contract so Terminal PTY, shell, bridge, and API child processes
  cannot survive the launcher (#3938). A PR-diff hygiene contract now rejects
  any non-deletion edit to a Python path owned by the exact pinned Tools
  gitlink, regardless of warning header or shadow allow-list, while retaining
  the original base/current warning-header checks. The protected unit gate
  fetches the pull request base and sparse-checks out only the pinned Tools
  `src/shared/python` inventory before running the fail-closed comparison.
  Sidekick/chat paths without a same-relative Tools source require file-level
  owner state, rationale, tracking issue, and unexpired review date in
  `scripts/config/shared_python_ownership_exceptions.yaml`.
  Release-wheel assembly verifies the exact Tools gitlink and installs the
  parent-owned shared package graph plus its Chat/Sidekick compatibility
  aliases, utilities, and DbC contracts. The canonical alias finder coalesces
  direct, `shared.python`, and legacy `src.shared.python` spellings to prevent
  installed applications from executing stale nested child copies; only
  non-conflicting Upstream-owned extensions supplement the parent graph. Tagged
  releases initialize the exact Tools submodule and build a wheel directly
  from that verified checkout rather than rebuilding an unverifiable wheel
  from an unpacked source archive. Clean installed-wheel probes verify module
  identity, dependency closure, and byte-level source fidelity.
  The acceptance and source-ownership audit matrix is in
  `docs/testing/sidekick-pyqt6-startup-matrix.md`.
- **2026-06-22** - Optimize Mechanical Work computations in `evaluate_matching_workflow.py`. `np.sum(..., axis=1)` calls were replaced with equivalent but more efficient `np.einsum('ij->i', ...)` calls, yielding significant performance gains during bulk evaluation.
- **2026-07-15** - Hardened the simulation WebSocket and Data Explorer API
  routes for deferred #7740 findings: WebSocket start validation now rejects
  non-positive speed factors and shares duration/timestep bounds with
  `SimulationRequest`, simulation stats access is centralized behind one
  helper, Data Explorer dataset lookup rejects glob metacharacters, recursive
  dataset listing is paginated and bounded, and the dead cache helper was
  removed. Focused unit-marked tests cover the new WebSocket success/error
  branches, filter operators, ambiguous dataset names, glob rejection, and
  bounded listing behavior.
- **2026-06-20** - Deduplicated the chat WebSocket protocol loop for issue
  #7720: `src/api/routes/chat_ws.py` and the portable chat router factory now
  share one handshake/send/history/new-session/transport-error loop, with
  route-specific hooks preserving API context injection and router-factory
  extension actions plus focused regression coverage across both entrypoints.
- **2026-06-20** - Deduplicated the cross-engine motion-matching polynomial
  torque evaluator for issue #7728: Drake, MuJoCo, Pinocchio, and OpenSim now
  share the same lowest-power-first `[A..G]` Horner helper and constant,
  with unit coverage pinning shared and engine-wrapper parity.
- **2026-06-20** - Added isolated transition hazard-rule coverage for issue
  #7715: the MDP transition tests now pin hazard penalties and DbC guard
  behavior directly so policy updates cannot bypass invalid-state validation.
- **2026-06-20** - Hoisted OpenSim Manager/Integrator construction out of the
  perturbation per-step loop for issue #7713, preserving analyzer behavior
  while avoiding repeated runtime setup on every simulated step.
- **2026-06-20** - Covered chat WebSocket failure paths for issue #7721:
  `refresh_models` and `index_codebase` tests now drive provider and
  codemap rebuild exceptions, assert sanitized client error frames, preserve
  server-side traceback logging, and keep the socket usable after a model
  refresh failure.
- **2026-06-20** - Deduplicated the simulation WebSocket `set_speed`
  handler for issue #7719: runtime speed changes now route through one
  canonical branch for validation and state updates, with focused WebSocket
  regression coverage preserving accepted payload behavior.
- **2026-06-20** - Removed the dead duplicate Drake visualization monolith
  for issue #7709: Drake visualization now relies on the active maintained
  implementation instead of the stale `drake_visualization_mixin.py` copy,
  with obsolete unit coverage and suite-marker baseline entries removed.
- **2026-06-20** - Repaired Drake cross-engine theta sizing for issue #7725:
  the Drake equivalence smoke gate now derives its zero-theta vector length
  from the finalized Drake plant actuator count, matching the stricter
  production contract that rejects mismatched nonzero coefficient vectors
  instead of silently logging phantom torques.
- **2026-06-20** - Documented MuJoCo humanoid golf grip modelling for issues
  #7723/#7724: grip synergy construction and contact extraction now live in a
  focused helper module with regression coverage for finite contact geometry,
  deterministic synergy transforms, and the leaner GUI tab integration.
- **2026-06-20** - Vectorized clubhead trajectory assembly for issue #7714:
  `compute_clubhead_trajectory()` now computes the trunk, shoulder, and wrist
  angle path with NumPy array operations instead of a per-frame Python loop,
  while parity tests pin the vectorized positions and velocities to the
  original loop contract, including missing-joint defaults.
- **2026-06-20** - Added feature-parity tile-id uniqueness validation for
  issue #7730: registry loading now rejects duplicate launcher tile claims
  across entries while preserving distinct tile coverage, with focused loader
  tests for duplicate and unique tile lists.
- **2026-06-20** - Consolidated quaternion SLERP behavior for issue #7707:
  `math_utils.quaternion.slerp` now owns the shared nlerp fallback threshold,
  while spatial algebra rotations, cooperative manipulation, and Unreal
  skeleton mapping delegate to the canonical implementation with focused parity
  coverage across the threshold boundary.
- **2026-06-19** - Extended `SafetyMonitor` regression coverage for issue
  #7694: velocity-limit tests now pin unsafe target rejection and safe-command
  clipping, and emergency-stop torque regressions assert pure torque commands
  remain unsafe while emergency stop is active.
- **2026-06-19** - Added realtime abort coverage for issue #7697:
  control-loop failure escalation tests now exercise the emergency
  zero-torque fallback when command sends raise, asserting the loop still
  clears `is_running`, records `aborted_on_failure`, and attempts the
  fail-safe send instead of wedging.
- **2026-06-20** - Restored standalone Sidekick package frontend builds:
  the UI now uses `@vitejs/plugin-react@5.2.0`, whose peer range includes
  Vite 7, instead of plugin-react 6.x which imports Vite 8-only internals.
- **2026-06-20** - Cleared #7806 CI ratchets after merging current main:
  runtime dependency locks now require patched `pydantic-settings>=2.14.2`,
  and recent unit-style regression files carry explicit `pytest.mark.unit`
  suite markers instead of growing the unmarked-test baseline.
- **2026-06-20** - Deduplicated golf GUI camera pan axes after the DRY
  duplication ratchet surfaced repeated target-plane basis construction:
  mouse pan and pan inertia now share one `_camera_pan_axes()` helper while
  preserving the existing orbit/fly camera movement behavior.
- **2026-06-20** - Hardened shared CORS credential handling for issue #7740:
  `add_cors_middleware()` now rejects wildcard origins when credentials are
  enabled, including origins resolved from `CORS_ORIGINS`, while preserving
  wildcard support for non-credentialed CORS responses.
- **2026-06-20** - Corrected Drake theta contract coverage for issue #7726:
  `tests/parity/test_simulate_contract_drake.py` now directly exercises
  `validate_theta(..., bounds=DEFAULT_THETA_BOUND_TABLE)` rejecting a
  physically unreasonable `1e9` coefficient, while separately pinning the
  Drake simulate path's intentional `bounds=None` behavior as accepting the
  same large-but-finite coefficient and producing finite output or a failed
  solver status.
- **2026-06-19** - Hardened Data Explorer numeric contracts for issue #7732:
  dataset stats now ignore textual `inf`, `-inf`, `nan`, and `Infinity`
  cells instead of allowing one non-finite value to poison min/max/mean or
  emit invalid JSON tokens, and numeric filter comparisons reject non-finite
  row or filter operands before matching rows.
- **2026-06-19** - Hardened common engine state validation for issue #7705:
  `StateManager` and `ForceAccumulator` now enforce positive dimensions,
  positive time steps, and non-empty force-source names through body-level
  guards that remain active even when Python optimization disables decorator
  contracts.
- **2026-06-19** - Logged tracebacks for unexpected motion-pipeline stage
  failures in issue #7701: adapter loading, preprocessing, skeleton scaling,
  and inverse-kinematics handlers now call `logger.exception` before returning
  failed `StageResult` values, preserving file/line stack context for
  scientific runtime failures while keeping caller-contract errors classified
  as invalid input.
- **2026-06-19** - Hardened auth and signal-toolkit validation for issues
  #7698, #7699, #7700, #7702, and #7703: access-token creation now validates required
  subject claims even when DbC decorators are disabled, bcrypt-backed password
  and API-key hashing rejects inputs above bcrypt's 72-byte UTF-8 limit before
  truncation can occur, password/API-key verification fails closed for
  overlong secrets, malformed stored bcrypt hashes are logged with traceback
  context before verification returns `False`, and public
  `signal_toolkit.calculus`/`noise` boundaries use explicit `TypeError` guards
  instead of stripped `assert` statements.
- **2026-06-18** - Hardened `SafetyMonitor` command contracts for issues
  #7683, #7684, and #7692: command preflight now rejects velocity targets over
  `max_joint_velocity` and any command while emergency stop is active, safe
  command shaping clips velocity targets like torque and position targets, and
  emergency stop authoritatively zeros velocity, torque, and feedforward torque
  even if a later speed-override call tries to raise the override.
- **2026-06-18** - Restored the scheduled Vendor Submodule Freshness workflow
  for issue #7672: `scripts/check_vendor_updates.py --json` now emits a
  parseable status array, text mode prints the per-submodule messages again,
  and the workflow keeps JSON stdout separate from diagnostics instead of
  redirecting stderr into the artifact or masking script failures.
- **2026-06-18** - Regenerated the full-src mypy baseline from the Linux
  Python 3.11 quality-gate environment used by `main` CI so push-triggered
  code-quality checks compare against the same platform family that enforces
  the gate.
- **2026-06-18** - Made the lightweight catch-all 404 page an eager route
  dependency so unknown deep links render the branded recoverable "Page not
  found" screen immediately, without depending on route chunk load timing. The
  heavier feature pages remain lazy-loaded behind the shared Suspense fallback.
- **2026-06-18** - Optimized the #7561 complexity hot-loop slice in the
  MuJoCo humanoid golf analysis path: `joint_analysis.analyze_torque_transmission`
  now hoists the universal-joint bend angle once per sweep and computes the
  wobble/torque-ratio arrays with a vectorized helper that preserves the scalar
  guards, while `power_flow._compute_power_dissipation` caches positive-damping
  joint/dof maps at initialization and computes dissipation as one vectorized
  dot product. Focused parity tests cover the vectorized joint analysis helper
  and power-dissipation scalar equivalence.
- **2026-06-18** - Gated Windows Tauri release packaging behind the
  `TAURI_WINDOWS_RELEASE_ENABLED=true` repository variable after main CI showed
  the current self-hosted Windows runner blocks Cargo build-script executables
  with Application Control (`os error 4551`). Linux Tauri release packaging and
  the Tauri Rust/TypeScript check remain enforced; Windows packaging can be
  re-enabled once a selected Windows runner policy permits Cargo build scripts.
- **2026-06-18** - Restored the Tauri release build contract after main CI
  exposed two packaging-lane failures: the UI package now declares the
  `tauri` npm script expected by `tauri-apps/tauri-action`, and the Windows
  self-hosted build bootstraps Rust through PowerShell so it does not depend on
  Git Bash path rewriting for the Rust setup action. The Tauri Rust target
  caches are now keyed by runner name to prevent proc-macro artifacts compiled
  against one self-hosted runner's glibc from being restored on another. The
  npm Tauri API/CLI packages are pinned to the Rust `tauri` crate minor version
  because the release build fails on cross-ecosystem minor drift.
- **2026-06-18** - Restored the final Tauri Build release contract for issue
  #7652 by aligning the Rust `tauri` lockfile package with the locked
  `@tauri-apps/api` package minor version and adding CI infrastructure coverage
  that fails before release builds can reach `tauri-action` with mismatched
  Tauri Rust/npm package minors. The Linux Tauri lanes also install
  `libdbus-1-dev` because the updated Rust graph contains `libdbus-sys`.
- **2026-06-18** - Hardened the Tauri Build check after the UI audit recovery
  PR exposed <host> runner PATH drift: `CARGO_HOME` is now rooted at the
  workspace, the Rust toolchain verifier persists `$CARGO_HOME/bin` into
  `$GITHUB_PATH`, and CI infrastructure tests pin that Cargo remains reachable
  before rustfmt/clippy/check steps run.
- **2026-06-18** - Restored the main-side Tauri Build release lane after the
  check recovery: the UI manifest now exposes the `npm run tauri` entrypoint
  that `tauri-action` invokes, and the build matrix uses named runner metadata
  with a PowerShell Rust setup on Windows so the self-hosted Windows leg does
  not route through the failing bash action path.
- **2026-06-18** - Restored the current-main CI Standard lane after #7645 by
  path-scoping strict API mypy on ordinary pushes with `github.event.before`
  and adding a 10 microsecond absolute floor to microbenchmark regression
  thresholds so sub-microsecond runner jitter does not fail the gate.
- **2026-06-18** - Restored the Nightly Cross-Engine Validation workflow for
  issue #7646 by replacing the empty heavy-integration placeholder target with
  the real validator and conformance harness tests, correcting the coverage
  target, and treating zero collected tests as a validation failure.
- **2026-06-18** - Closed current-main CI issue #7643 by path-scoping the
  baseline mypy gate on ordinary pushes with a concrete `github.event.before`
  SHA while keeping scheduled/manual full-baseline audits, and by allowing
  Jules PR Cleanup to fall back to the repository token when the optional
  runner token is absent.
- **2026-06-17** - Stabilized the full-src mypy baseline gate by normalizing
  equivalent built-in `int` constructor note spellings across local and CI
  Python/mypy environments, and refreshed the accountable baseline snapshot.
- **2026-06-17** - Restored the current-main `repo-structure-gates` lane by
  installing the pinned PyYAML parser dependency before workflow YAML guards
  run, and added CI infrastructure coverage that keeps the trust-boundary guard
  ordered after that dependency setup.
- **2026-06-17** - Closed current-main CI recovery issue #7640 by path-scoping
  the mandatory Rust wheel parity lane on push events with
  `github.event.before`, preserving full parity only for schedule/manual runs,
  and hardening the full-Trivy Dockerfile set with minimal apt installs plus
  non-root runtime users.
- **2026-06-17** - Recovered current-main CI after the #7632 merge: the
  Python aerodynamics fallback and vectorized ball-force path now share the
  Rust Penner-style bounded spin-lift coefficient, the Rust parity fixture
  anchors were refreshed to the corrected trajectory, parity TestClient runs
  opt into a high simulation rate-limit budget, PyO3 binding tests assert only
  supported construction/precondition contracts, `DragModel.calculate()` reuses
  its speed calculation for the Reynolds-corrected coefficient path, and
  dashboard launcher tests can inject a non-blocking Qt event-loop runner.
- **2026-06-17** - Closed the test-only PR core-lane OOM regression for issue
  #7635: CI Standard now exits after changed-test PR slices pass when no
  source/dependency coverage targets changed, while preserving the scoped
  dependency-light lane for source/dependency PRs and the no-collected-tests
  fallback.
- **2026-06-17** - Closed the push-scoped Semgrep regression for issue #7633
  by making the SVG backdrop regression-test inspection helpers parse generated
  SVGs with defusedxml instead of stdlib ElementTree.
- **2026-06-17** - Restored the suite-marker ratchet for issue #7631 by
  marking the three #7629 Bandit regression tests as unit tests, preserving
  the explicit suite ownership contract for new tests.
- **2026-06-17** - Cleared the main-branch Bandit security-scan regression for
  issue #7629: repository scripts now parse XML inputs with defusedxml while
  retaining stdlib ElementTree only for XML construction/writing, and
  `download_to_file()` validates URL schemes internally before its audited
  `urlopen` call. Regression tests cover entity-bearing XML rejection and local
  file URL rejection before any network/file opener is invoked.
- **2026-06-17** - Restored the current-main test-layout gate for issue
  #7626 by adding `src/shared/python/movement_optimizer/tests` to the root
  pytest `testpaths` contract and the intentional in-tree package-test
  allowlist.
- **2026-06-17** - Restored the current-main suppression ratchet for issue
  #7625 by replacing seven bare `# type: ignore` fallbacks in launcher, chat,
  biomechanics, and screw-theory modules with explicit `assignment` codes.
- **2026-06-17** - Restored the current-main error-handling ratchet for issue
  #7621: `CustomTitleBar` now applies the themed title text color instead of
  carrying an unused `F841` suppression, and construction tolerates a deleted
  Qt-backed theme manager during defensive theme-change hookup.
- **2026-06-17** - Hardened the Tauri desktop check workflow for issue #7616:
  after the pinned Rust toolchain action runs, the `Check (Rust + TypeScript)`
  job now verifies `rustup`, `rustc`, and `cargo` are on `PATH` and prints their
  versions before cache restore or any Cargo command. CI infrastructure tests
  pin the setup -> verification -> Cargo-step ordering so a runner without a
  usable Rust toolchain fails early with a direct diagnostic.
- **2026-06-17** - Recovered current-main CI Standard gates for issue #7617:
  Semgrep and Python matrix push runs now use changed-file scopes when GitHub
  supplies a `before` SHA, current DRY debt is owned in the no-growth ratchet,
  dependency locks use LF line endings, and Model Explorer XML construction
  suppressions are backed by defusedxml parser regression tests.
- **2026-06-17** - Optimized lower-body simulator history eviction for
  issue #7561: `LowerBodySimulator` now stores scrub/playback frames in a
  bounded `deque`, preserving FIFO order, frame indexing, and clear/restore
  behavior while avoiding `list.pop(0)` work on every overflow step.
- **2026-06-17** - Pinned deformable external-force scatter coverage for
  issue #7563: `SoftBody.apply_external_force` now has a source-level
  regression guard against Python-level scatter loops, complementing the
  duplicate-node accumulation coverage for the existing `np.add.at` path.
- **2026-06-17** - Extended footstep yaw normalization coverage for issue
  #7556 with a very-large negative-angle regression, preserving the bounded
  modulo contract for both signs and the existing NaN/finite guard behavior.
- **2026-06-17** - Tightened MuJoCo humanoid golf Coriolis finite
  differences for issue #7556: `compute_coriolis_matrix` now uses central
  velocity perturbations, validates finite `qpos`/`qvel` shape contracts, and
  rejects malformed or non-finite callback force vectors before assembling the
  matrix.
- **2026-06-17** - Optimized FreeMoCap landmark array conversion for issue
  #7563: `LandmarkFrame.to_array` now builds numeric point blocks through
  `np.fromiter`, and `LandmarkSession.to_array` constructs the full
  `(frames, landmarks, 4)` block directly while preserving empty and
  fixed-schema NaN row contracts.
- **2026-06-17** - Optimized MuJoCo kinematic Coriolis decomposition for issue
  #7558: `KinematicForceAnalyzer` now reuses the base inverse-dynamics
  solution and scratch buffers across the per-DOF Coriolis split, reducing
  redundant `mj_rne` passes while preserving the legacy component-sum contract.
- **2026-06-17** - Optimized fixed-size vector magnitude hot paths:
  API route metrics, putting-green direction normalization, teleoperation
  deadband/rate limiting, and ball-launch trajectory speed now use explicit
  `math.hypot` calls instead of scalar `np.linalg.norm` calls while preserving
  the existing vector contracts.
- **2026-06-17** - Hardened robotics precision/vectorization paths for
  #7556/#7559/#7563: footstep yaw wrapping is bounded and NaN-safe, IMU and
  force-torque guards reject unstable normalization/division cases,
  cooperative load sharing uses `solve`, contact hull sorting uses vectorized
  keys, deformable external-force scatter handles duplicate nodes with
  `np.add.at`, and GJK reuses its initial support-vector norm.
- **2026-06-17** - Optimized deformable soft-body FEM root-node force
  accumulation: `SoftBody.compute_internal_forces` now uses a batched
  `np.einsum("ijk->ij", H)` reduction for per-tetrahedron root forces instead
  of a generic last-axis sum, with focused parity coverage for the batched
  reduction shape.
- **2026-06-17** - Optimized learning retargeter FK and mocap marker lookup
  hot paths for issue #7566: `MotionRetargeter` now caches end-effector
  kinematic chains as joint indices, reuses finite-difference perturbation
  buffers during frame optimization, evaluates simplified z-axis FK without
  per-joint rotation-matrix allocation, precomputes mocap marker-name indices
  once per call, and validates retargeting array shapes/finite values at
  public/internal boundaries.
- **2026-06-17** - Optimized RRT/RRT* tree-neighbor and cost-propagation
  paths for issue #7564: both planners now maintain an append-friendly
  finite configuration index for vectorized nearest-neighbor queries, RRT*
  can route neighbor lookups through the existing `use_kd_tree` flag with
  periodically rebuilt `cKDTree` coverage, and rewiring cost propagation now
  walks a maintained child-adjacency map with a deque instead of scanning the
  full node list for each descendant.
- **2026-06-17** - Replaced the iLQR backward-pass gain calculation for issue
  #7570: `src/research/mpc/controller.py` now solves the regularized `Quu`
  system directly, using a finite-checked Cholesky path for symmetric positive
  definite matrices and a general linear solve fallback while preserving gain
  parity with the previous inverse-based math.
- **2026-06-17** - Optimized whole-body SciPy QP inequality construction for
  issue #7568: inequality rows now build as vector-valued lower/upper SLSQP
  callbacks from finite-bound masks instead of O(m) per-row Python callbacks,
  with focused validation for QP matrix finiteness and constraint/bound shapes.
- **2026-06-17** - Optimized the Rust mocap preprocessing per-series filter
  dispatcher for issue #7573: `apply_per_series` now gathers/scatters each
  `(point, dim)` time series through ndarray lane views with explicit
  shape/finite-value contracts, preserving numeric output while avoiding
  repeated full 3-index ndarray indexing in the hot filter path.
- **2026-06-17** - Optimized Rust motion-matching finite differences for issue
  #7575: the internal q/qdot/qddot working storage now uses contiguous
  row-major buffers instead of scattered nested vectors, while preserving the
  public nested-vector `FiniteDiffResult` API and adding irregular multi-DOF
  parity coverage.
- **2026-06-17** - Optimized the Rust mocap preprocessing median filter for
  issue #7574: `medfilt_1d` now uses introselect (`select_nth_unstable_by`) to
  find the padded-window median without fully sorting each window, preserving
  SciPy-compatible zero-padding and even-kernel normalization with focused
  full-sort parity coverage.
- **2026-06-17** - Fixed manipulation pick/place ndarray position overrides for
  issue #7565: explicit `object_initial_pos` and `target_pos` arrays now use
  explicit `None` fallback handling, are coerced to defensive 3D float vectors,
  and no longer raise NumPy ambiguous truth-value errors during environment
  construction.
- **2026-06-17** - Improved differentiable-engine finite differences for
  issue #7569: trajectory-control gradients and state/control Jacobians now use
  scaled central differences (`1e-6 * max(1, abs(value))`) with shared finite
  input/output contracts, preserving suffix-rollout reuse while reducing
  one-sided truncation error.
- **2026-06-17** - Hardened durable task and motion-matching CLI contracts for
  issues #7549 and #7552: completed task persistence now distinguishes
  `None` from empty result objects, durable SQLite shutdown releases the
  database file on Windows, and the motion-matching leaderboard CLI writes
  actionable stderr diagnostics for bad paths or malformed result JSON instead
  of exiting `1` silently.
- **2026-06-17** - Tightened the biomechanics analysis request contract for
  issues #7550 and #7551: `AnalysisRequest.parameters` is now accepted as a
  first-class analysis payload source instead of being silently ignored, and
  simulation-backed analyses report extraction failures as failed responses
  rather than successful empty analyses with only `metadata.engine_error`.
- **2026-06-17** - Tightened the direct launcher Tools override contract for
  issue #7544: `launch_upstream_drift.py` no longer auto-discovers arbitrary
  sibling `Tools` checkouts ahead of the repository and vendored dependency
  paths. Development overrides now require an explicit valid `TOOLS_REPO_PATH`,
  while the default bootstrap order remains repository source followed by the
  vendored `vendor/ud-tools` shared package.
- **2026-06-17** - Restored Windows installer build diagnostics for issue
  #7545: the `setup.py build` and `setup.py bdist_msi` helper paths now share
  failure formatting that preserves the command, return code, stdout, and
  stderr, while `main()` reports the concise failure and exits with status 1.
- **2026-06-16** - Tightened the motion training demo CLI failure contract for
  issue #7543: `examples/motion_training_demo.py` now treats IK solver
  construction failures as explicit initialization errors, reports the
  underlying cause on stderr, and exits with status 1 instead of continuing as
  a successful run. Regression coverage locks the CLI `main()` behavior when
  `create_ik_solver(...)` raises.
- **2026-06-16** - Optimized cross-engine and Pinocchio kinematic
  equivalence RMSE distance accumulation to use `np.einsum`, preserving the
  existing tolerance contract while avoiding temporary squared-distance arrays
  in hot parity-test paths.
- **2026-06-16** - Coordinated with Tools #3316 by moving production
  consumers of the Tools Sidekick surface from direct `sidekick.*` imports to
  `shared.python.sidekick.*` imports, keeping the compatibility package intact
  while reducing duplicate module spellings at launcher, calc-backend,
  motion-capture, and assistant integration boundaries.
- **2026-06-15** - Optimized the starting-pose matcher Simscape trajectory CSV
  loader: `load_simscape_trajectory_csv(...)` now pre-extracts each resolved
  joint's XYZ columns to NumPy arrays before frame construction, avoiding
  repeated row-wise pandas `iloc` materialization while preserving finite-value
  filtering and the existing `SkeletonTrajectory` contract.
- **2026-06-14** - Added the ball-flight physical benchmark contract for issue
  #7407: TrackMan-style driver and 7-iron tests now cover the enhanced
  simulator, the public flight-model registry, and the REST route; the suite
  locks cross-engine carry agreement, 5 m/s headwind/tailwind sanity, analytic
  vacuum range, explicit zero-drag semantics for Python/Rust drag-crisis
  helpers, and humidity-aware density through
  `EnvironmentalConditions.from_altitude(...)`.
- **2026-06-14** - Completed the AnalysisOrchestrator dashboard plot migration
  for issue #7446: every PyQt6 static-dashboard label now maps to a registered
  headless `PlotData` extractor, including Poincare, Lyapunov, recurrence, GRF
  butterfly, kinematic-sequence, and summary-dashboard outputs. The desktop
  dispatch path calls `AnalysisOrchestrator.get_plot_data(...)` before
  renderer-specific plotting, so web/API consumers and PyQt6 share the same
  structured data contract.
- **2026-06-14** - Corrected the impact model's gear-effect spin direction and
  driver COR calibration for issue #7406: toe/heel offsets now produce
  hook/slice spin in the launch-monitor sign convention, high-face/low-face
  offsets reduce/increase backspin, default gear-effect scales put 20 mm toe
  and 10 mm vertical strikes in realistic rad/s bands, and `DRIVER_COR` now
  reflects the USGA/R&A CT-limit-equivalent COR so center strikes can reach
  tour smash-factor ranges. Regression tests cover toe/heel antisymmetry,
  vertical gear effect, default smash factor, and energy balance.
- **2026-06-14** - Calibrated the flagship Rust and enhanced ball-flight
  aerodynamic coefficient contracts for issue #7405: `BallProperties`,
  Python `LiftModel`/`MagnusModel`, and the Rust upstream-physics kernel now
  share a bounded Penner-style spin-lift curve (`Cl(0.08)` driver and
  `Cl(0.30)` 7-iron anchors), while `BallProperties` uses stronger
  spin-dependent drag coefficients for reported-force consistency. Added
  scientific TrackMan benchmark tests for driver and 7-iron trajectories,
  coefficient anchors, and Rust-vs-enhanced agreement when the Rust wheel is
  available.
- **2026-06-17** - Hardened GitHub Actions workflow-context validation for
  issues #7613/#7614: CI Standard, Tauri Build, and the movement_optimizer Maturin
  lane now use workspace-relative Cargo homes instead of job-level
  `${{ runner.temp }}` expressions, and the standard repo-structure gate runs
  `scripts/ci/check_workflow_contexts.py` to reject job-level environment
  expressions that GitHub cannot resolve before scheduling a runner. The
  exposed suite-marker ratchet drift is also classified with module-level unit
  markers instead of growing the unmarked-test baseline.
- **2026-06-14** - Corrected the multi-model ball-flight lift calibration for
  issue #7404: Waterloo/Penner now uses a Penner-style spin-ratio lift fit with
  a bounded golf-ball lift coefficient, and the MacDonald-Hanzely plus constant
  coefficient models use a calibrated spin-ratio lift helper instead of treating
  published `Cl` values as a tiny unbounded slope. Scientific regression tests
  now lock the driver TrackMan carry/apex/time band, the 7-iron reference carry
  band, and the vacuum projectile-range invariant.
- **2026-06-14** - Corrected the rigid-body impact model's friction-spin sign
  for issue #7403: tangential contact impulse now uses the physical torque
  direction `tangent_dir x normal`, so lofted center strikes produce backspin
  under the repository's `[0, -1, 0]` convention and pipeline-derived spin
  creates upward Magnus force instead of downforce.
- **2026-06-14** - Corrected the vendored Sidekick gas-flow
  compressibility-factor contract for issue #7408: supported gases now carry
  acentric factors, and the Abbott/Pitzer generalized second-virial
  approximation uses `(B0 + omega * B1) * Pr / Tr` so methane and air reference
  points match real-gas expectations while the low-pressure limit tends to
  ideal behavior.
- **2026-06-13** - The modular Docker `slim` profile contract now explicitly
  includes the core MuJoCo runtime, matching the package's default physics
  dependency and keeping slim smoke tests focused on excluding Pinocchio and
  Drake.
- **2026-06-13** - The legacy runtime Docker entrypoint now honors explicit
  container commands such as `docker run image python -c ...` while preserving
  the default FastAPI server startup for bare `docker run image`.
- **2026-06-13** - The character builder API route now loads its
  Tools-backed URDF provider lazily so slim Docker API images can discover
  routes successfully and return a controlled `503` if the provider is absent.
- **2026-06-13** - The launcher namespace package now preserves legacy
  convenience exports lazily so API manifest loading does not import PyQt6-only
  dialogs inside headless Docker runtime images.
- **2026-06-13** - The shared dashboard package now exposes GUI entry points
  lazily so API/container imports of `dashboard.recorder` remain usable in
  headless images that intentionally omit PyQt6.
- **2026-06-13** - BunkerShot3D internal modules now use package-relative
  imports so the Docker runtime can import the package through the
  `src.bunkershot3d` namespace used by API health checks.
- **2026-06-13** - Modular Docker builder installs now copy the hatch
  force-included `launch_golf_suite.py` entrypoint before feature package
  installation, keeping `pip install .` metadata generation aligned with the
  wheel packaging contract.
- **2026-06-13** - Modular Docker profile dry-run validation now keeps
  `engine_core.engine_probes` importable from the Dockerfile's early-copy
  source subset by avoiding the heavyweight config package at module import
  time; regression coverage mirrors the early-copy set so profile validation
  continues to fail fast before full source installation layers.
- **2026-06-13** - CI Standard source PRs now skip the changed-tests-only
  targeted coverage branch and fall through to the dependency-light coverage
  lane; optional-stack unit targets use a 180s per-test timeout for
  migration-heavy API tests and are scoped to the PR-relevant biomechanics,
  deployment, and robotics unit directories so the optional-stack lane does not
  couple unrelated shared-python baseline failures to focused performance PRs;
  CI contract tests assert the current PyQt fallback and Rust wheel install
  order. CI Standard now starts Xvfb with an atomic dynamic display reservation
  and cleanup step so parallel self-hosted PR jobs do not collide on display
  `:99`.
- **2026-06-13** - Documented the C3D/TRC Rust facade benchmarks as bounded
  smoke checks with runner jitter allowance while preserving the strict
  parser-only 10x performance gate.
- **2026-06-13** - Restored Rust/Python aerodynamic parity by keeping the
  dimpled-sphere drag-crisis centre aligned with the Rust kernel and by
  matching the public simulator parity fixture's drag coefficient to the Rust
  trajectory fixture.
- **2026-06-13** - Aligned the Rust wheel import smoke helper with the
  documented `upstream-mocap-io` missing-file contract so `parse_trc` raising
  `FileNotFoundError` remains an expected negative-path smoke result.
- **2026-06-13** - Repaired the Rust PyO3 CI contract so the Python-feature
  lane typechecks all targets with `cargo check --workspace --all-targets
--features python`, while maturin remains responsible for extension-module
  wheel and import smoke coverage.
- **2026-06-13** - Refined pointwise ZTCF/ZVCF dimension validation to allow
  canonical-v2 `nq = nv + 1` states only when the redundant configuration
  coordinate is populated, while still rejecting plain wrong-length zero vectors.
- **2026-06-13** - Scoped the optional-stack PR unit lane to the
  PR-relevant biomechanics, deployment, and robotics unit directories so
  focused UI/theming PRs do not hang on unrelated broad optional-stack unit
  sweeps; CI contract tests reject reintroducing the unscoped `tests/unit`
  discovery.
- **2026-06-13** - Restored optional-stack ZTCF/ZVCF input length validation
  for pointwise acceleration helpers and reapplied the Settings page root theme
  marker after active-theme round-trip.
- **2026-06-13** - Tightened signal-toolkit limit preconditions so saturation
  requires `lower < upper` and rate limiting requires `max_rate > 0`, matching
  the optional-stack contract tests.
- **2026-06-13** - Scoped PR core-test dependency-light execution to affected
  unit areas when source files change, preventing self-hosted runner OOMs from
  full-repository core test attempts while leaving normal coverage reporting in
  place for full-coverage runs.
- **2026-06-13** - Restored Sidekick JSON I/O compatibility in optional-stack
  tests by using stdlib JSON for default records-oriented reads and writes,
  avoiding pandas JSON C-extension failures in the optional-stack environment
  while preserving pandas for non-default JSON options.
- **2026-06-13** - Restored shared-python optional-stack compatibility
  contracts: package-root config and provenance exports remain importable
  under the test harness fallback, AI adapters preserve empty-message and
  legacy token/error contracts, validation and signal-toolkit helpers enforce
  documented preconditions, and partial Rust wheels no longer make FSP
  primitive tests fail when the FSP API is absent. Aligned CI numpy/scipy
  repair pins with the lockfile runtime, kept core tests serial to avoid
  native-stack xdist worker termination, and added temporary shared-chat
  architecture-budget exceptions for the pre-existing Qt dock decomposition debt
  tracked by issue #7362.
- **2026-06-13** - Restored optional-stack robotics compatibility contracts:
  QP, whole-body-control, and motion-planning result objects again expose the
  canonical `solver_status` aliases expected by optional robotics callers, WBC
  results expose `final_cost` as the legacy alias for `cost`, and default IMU
  gravity remains on the historical 9.81 m/s^2 sensor contract.
- **2026-06-14** - Added public AffineDrift analysis-tool parity for issue
  #7431: `src.tools.drift_control` computes generalized-force
  drift/control ratios from NPZ trajectories, `src.tools.contraction` exposes
  contraction-rate and Floquet helpers, the analysis-tools API provides
  headless JSON endpoints for both workflows, and
  `src.engines.pinocchio.benchmarks.aba_timing` reports optional Pinocchio ABA
  timing without requiring the Pinocchio extra in core CI.
- **2026-06-12** - Documented the consolidated parity CI follow-up: frontend
  Fast Refresh helpers now live outside component modules, diagnostics imports
  respect API/launcher layer boundaries, recording export artifact writing is
  extracted below the function-size budget, export-format validation is shared,
  and new parity tests carry suite markers.
- **2026-06-12** - Made the Hatch wheel package contract explicit for the
  standalone Sidekick console package by asserting the wheel target maps
  `src/shared/python/sidekick` to top-level `sidekick` through Hatch
  `force-include`.
- **2026-06-12** - Refreshed the pinned `python:3.12-slim` Docker base digest
  and configured the blocking Trivy table scan to ignore unfixed OS findings,
  keeping the gate focused on actionable HIGH/CRITICAL vulnerabilities.
- **2026-06-12** - Kept the Rust Python-binding verification lane on the
  locked Python dependency contract by installing `requirements-dev.lock`
  before the editable `.[dev]` package install and using `--no-deps`.
- **2026-06-12** - Moved shared plot-series label generation into a Qt-free
  `src.shared.python.plot_labels` helper so headless analysis can reuse plotting
  label contracts without importing the Matplotlib/PyQt plotting package.
- **2026-06-12** - Kept synthetic C3D event-alignment tests hermetic under the
  optional stack by patching both short and canonical Sidekick C3D import paths,
  so installed `ezc3d` cannot parse the intentionally empty fixture files.
- **2026-06-12** - Added static analysis plot parity for the web UI: `/api/v1/analysis/plot-types`
  enumerates the headless plot registry and `/api/v1/analysis/plot-data/{plot_type}`
  returns JSON plot payloads rendered by the React `PlotsSection`.
- **2026-06-12** - Corrected three scientific contracts in vendored Sidekick
  copies: Buck water-vapor-pressure constants now match Buck (1996), signal
  integration includes the upper-bound sample via `searchsorted(...,
side="right")`, and Nm3/ppm conversions share the DIN 1343 normal state
  (273.15 K, 101325 Pa) with 22.414 L/mol ppmv <-> mg/Nm3 conversion.
- **2026-06-12** - Removed the anti-phantom guard's `jq` dependency from the
  PR retry/API fallback path by using GitHub CLI `--jq` output directly. This
  keeps required PR guard checks portable across local self-hosted runner
  images that do not install `jq` globally.
- **2026-06-12** - Added generated TypeScript API types (issue #7447): the
  FastAPI OpenAPI contract is emitted to `ui/src/api/generated/types.ts` by
  `scripts/generate_ui_api_types.py` with a pytest freshness gate
  (`tests/api/test_generated_ui_api_types.py`). The launcher manifest and
  engine probe/load endpoints now declare Pydantic response models
  (`LauncherManifestResponse`, `EngineProbeResponse`, `EngineLoadResponse`),
  and `CapabilityLevelResponse.level`/`EngineCapabilitiesResponse.summary`
  are strictly typed. UI engine-list, engine load/probe, launcher-manifest,
  and engine-capabilities call sites consume the generated types.
- **2026-06-12** - Added About/version + onboarding web parity (#7459):
  `GET /api/v1/about` (and `/about/onboarding`) backed by the new shared
  version-resolution helper `src/shared/python/version_info.py` (VERSION
  file → importlib.metadata → fallback, plus safe git-commit reading) now
  used by both the desktop About dialog and the API. Web About modal and
  first-run onboarding overlay added to the React dashboard; onboarding
  card copy single-sourced in `src/config/onboarding_cards.json` consumed
  by the Qt dialog and the web overlay.
- **2026-06-12** - Added recording persistence and export parity endpoints
  (#7451): `POST/GET/DELETE /recordings`, `GET /recordings/{id}/export`
  (FileResponse), and `GET /export/formats`. Recordings persist under
  `output/recordings/<id>/` with metadata.json; exports reuse the desktop
  serializers in `src/shared/python/data_io/export.py` (no parallel
  serialization paths), with format enumeration derived from
  `get_available_export_formats()` — the same registry the PyQt6 dashboard
  Export tab uses. The web Simulation page gains a collapsible Recordings
  panel (list, per-format download, delete with confirm).
- **2026-06-12** - Web API honesty for stub/partial endpoints (issue #7448):
  `POST /simulation/recording` `action=export` no longer writes a JSON
  document into a file named with a client-requested extension; only `json`
  is implemented and the recognized desktop formats (csv/mat/hdf5/c3d) return
  an honest `501 {"detail", "tracking_issue": 7451}` until wired to the
  shared exporters. Added `not_implemented_json()` route helper and an
  architecture test (`tests/unit/api/test_no_stub_routes.py`) that greps
  route modules for removed canned-data sentinels. The web Analysis Tools
  page/hook were rewritten against the real
  `/api/analysis/{metrics,statistics,export}` contracts (previously a
  fictional schema with unsupported xlsx/pdf export options).
- **2026-06-11** - Consolidated launcher manager attribute forwarding through
  `src.launchers.launcher_manager_attrs.forward_manager_attribute()` so dialog,
  Sidekick, theme, and UI setup managers share one DbC boundary for local
  manager state versus launcher-owned state. This keeps the process-console
  guard fix DRY-compliant under the repository duplication ratchet.
- **2026-06-11** - Hardened launcher process-console tab state detection so
  `_is_console_open()` only passes real `QWidget` instances into Qt tab APIs.
  Test sentinels and partially constructed launchers now safely report the
  console as closed instead of raising C++ boundary `TypeError`s during layout
  synchronization.
- **2026-06-11** - Made the optional-stack unit lane boundary explicit:
  it exercises the non-engine unit suite with optional API/GUI/body-part
  dependencies installed, while native engine unit tests remain covered by the
  dedicated engine and cross-engine equivalence lanes. This keeps optional API
  and GUI dependency validation from being blocked by engine-specific mock
  behavior in full native dependency environments.
- **2026-06-11** - Aligned deployment optional-stack device tests with the
  documented hardware-honesty contract: unavailable hardware devices remain
  disconnected and raise `StateError` for state operations, while
  `KeyboardMouseInput` remains the connected fallback. `Demonstration` now
  carries the default canonical `solver_status="success"` through recording,
  serialization, subsampling, and augmentation.
- **2026-06-11** - Restored the calc backend ODE solver response contract so
  `ODESolverResponse` again exposes the default `solver_status="success"`
  field consumed by optional-stack calc backend callers and tests.
- **2026-06-11** - Restored body-part visualization unit contracts under the
  optional-stack lane: `FittedShape.n_frames` is again exposed, validation
  errors use the documented precise type/range messages, and the optional-stack
  venv installs `trimesh` so mesh-backed body-part tests exercise the full path.
- **2026-06-11** - Decomposed pendulum perturbation metric extraction and
  profile comparison into focused helpers so changed analyzer code stays within
  the architecture function-size budget without changing public metric output.
- **2026-06-11** - Aligned pendulum perturbation analyzer guard failures with
  the unit-level contract: invalid `extract_metrics()` inputs and missing
  `set_base_torque_profile()` preconditions now surface as `TypeError`
  precondition failures while preserving valid batch and metrics behavior.
- **2026-06-11** - Restored legacy AI assistant widget import identity by
  routing `assistant_widgets` and `assistant_panel` compatibility exports to the
  canonical assistant submodules, and made the optional-stack unit chunk loop
  fail fast after the first failing chunk to reduce runner load and produce
  focused CI diagnostics.
- **2026-06-11** - Restored API, launcher, and Docker contract parity after
  the main CI regression sweep. The public simulation request engine allowlist
  again includes `jaxsim`, Data Explorer import responses preserve generated
  `dataset_id` values while tolerating legacy direct model construction,
  launcher canonical-core tiles use a recognized `experimental` status with a
  served `biomechanics.svg` logo, symlink model-path validation preserves
  400-class security failures, and Docker feature dry-runs import engine probes
  through the package-qualified shared config path.

- **2026-06-11** - Capability truthfulness contracts for #7355 and #7356.
  Generated motion-pipeline compatibility docs now mark Drake trajectory
  optimization matching as unsupported until the solver is implemented, and
  Drake/RRA/CMC matching placeholder results advertise
  `status: not_implemented` plus `production_ready: false` so orchestrator
  failures remain caller-actionable. Production chat tools that do not yet run
  real work now return explicit `not_implemented` payloads instead of queued or
  successful placeholder results.

- **2026-06-11** - Honest launcher Document Chat and swing-sequence analytics
  contracts for #7358/#7359. The Library tab no longer enables Document Chat
  without a configured backend and no longer fabricates Notebook LM responses.
  `swing_sequence` analysis now computes segment peak timing from trajectory
  angular velocities via the shared segment timing analyzer, marks
  instantaneous-only segment velocities as `requires_trajectory`, and emits
  X-factor metrics only when joint trajectory data plus shoulder/hip indices
  are available.

- **2026-06-11** - RL engine protocol and teleoperation hardware-connection
  honesty for #7357/#7360. The RL humanoid environments now validate required
  engine dimensions and observation/reward channels before constructing spaces
  or stepping, `src.engines.protocols.PhysicsEngineProtocol` defines the typed
  runtime-facing engine surface, and MuJoCo exposes the required accessors via
  real model/data arrays. SpaceMouse, VR controller, and haptic input classes
  now report unavailable until a real hardware backend is connected and raise a
  state error on disconnected reads instead of returning frozen identity data.

- **2026-06-11** - Hardened launcher Docker build cancellation and layout reset
  backup semantics for #7341/#7342. Docker build threads now own a managed
  subprocess handle, expose cooperative cancellation that stops the child
  process without `QThread.terminate()`, and prompt before closing a window
  with an active build. GUI and CLI layout reset paths share a backup helper
  that overwrites an existing `launcher_layout.json.bak` with `Path.replace`
  so repeated resets work on Windows. The changed-file architecture budget
  records expiring exceptions for the legacy launcher UI builders exposed by
  this focused repair.

- **2026-06-11** - CI and validation test contract hardening for #7352,
  #7353, and #7354. The optional-stack lane now gates on pytest exit codes,
  physics validation scripts target real analytical/conservation suites, and
  PyQt fallback stubs no longer fabricate launcher expectations.

- **2026-06-11** - Shared Python motion-matching and signal-utility contract
  cleanup for #7348, #7349, #7350, and #7351. Role-specific fit result
  payloads now use explicit names with compatibility aliases, motion-pipeline
  frame-array preprocessing helpers are canonicalized under one module,
  rotation-matrix-to-quaternion conversion routes through a shared
  sign-canonical helper, and the MuJoCo polynomial generator imports the
  canonical signal-toolkit widget instead of carrying a fork.

- **2026-06-11** - Motion-pipeline DRY follow-up for the #7380
  simulator-facade merge. MuJoCo torque matching and Pinocchio inverse
  dynamics now share base helpers for per-DOF rig joint names and torque
  trajectory construction, removing duplicate post-merge torque payload
  assembly while preserving backend-specific success metadata.

- **2026-06-11** - Suite-marker ratchet follow-up for the #7382
  import-boundary consolidation repair and the #7380 simulator-facade merge.
  The regression tests surfaced by the changed-file ratchet now carry explicit
  `unit` suite markers so CI can enforce no-growth test metadata without
  weakening the marker baseline.

- **2026-06-11** - Import-boundary facade consolidation for #7361, #7362,
  and #7363. The C3D viewer wrapper now imports the repo-qualified viewer
  module without pivoting `sys.modules`, MCP config I/O lives under the shared
  AI MCP package with launcher compatibility facades, shared code no longer
  depends on launcher config readers for MCP settings, and shared/engine
  imports route through compatibility helpers instead of API-layer modules.
  Legacy oversized GUI, MuJoCo, and chat functions exposed by the changed-file
  architecture gate are tracked with owned expiring exceptions pending focused
  decomposition.
- **2026-06-11** - Classified the MuJoCo motion-matching placeholder path for
  #7333 as caller-actionable invalid input. The orchestrator now preserves
  solver metadata on motion-matching stage results, routes unavailable or
  zero-torque MuJoCo matching as a 4xx-class configuration failure, and the
  motion-pipeline README no longer recommends `matching_backend=mujoco` until
  real-model integration lands.
- **2026-06-11** - Suite-marker ratchet enforcement for #7272. CI Standard
  now runs `scripts/ci/check_suite_marker_ratchet.py` against
  `scripts/config/suite_marker_baseline.json`, failing net-new tests that
  lack a recognized suite marker while allowing legacy unmarked-test debt
  to shrink. The shared `tests.support.suite_markers` helpers now normalize
  nodeids, load the baseline, and support report-only, strict, and
  baseline-ratchet collection behavior from `tests/conftest.py`; contributor
  guidance lives in `docs/development/test-marker-conventions.md` with
  focused unit coverage for the static scanner and runtime helpers.
- **2026-06-11** - Replaced collision distance `math.hypot(*tuple)` unpacking
  with explicit component access in primitive-shape distance helpers, keeping
  the robotics collision contracts unchanged while avoiding tuple unpacking
  overhead on hot paths.
- **2026-06-11** - Restored the #7246/#7247 regression-guard cluster for
  #7325, #7326, and #7327 after PR #7248 reverted part of the launch-condition
  unit fix. `LaunchConditions.from_user_units(...)` is again the canonical
  GUI/user-input boundary for degree-to-radian conversion and RPM spin, while
  the current main gap-fill keypoint bounds guard remains in place.
- **2026-06-11** - Promoted Law-of-Demeter enforcement from advisory
  Pinocchio-only lint to a blocking repo-wide production `src/` ratchet.
  `quality-gate.yml` now runs `scripts/ci/check_lod.py src --baseline
scripts/ci/lod_baseline.txt`; the checked-in baseline records existing
  path/chain counts and the required `quality-gate` status fails on any new
  non-allowlisted deep attribute chain.
- **2026-06-11** - Tightened motion matching runtime contracts for #7304,
  #7305, #7306, and #7309. Internal request construction now rejects invalid
  cost weights and solver configuration before backend dispatch, metric helpers
  fail on mismatched frame/DOF shapes instead of truncating, solver result
  postconditions validate reference-aligned time grids plus torque/activation
  finiteness, and successful internal results must carry a matched payload.
- **2026-06-11** - Replaced pickle-enabled motion-matching checkpoint loads
  for #7276 with safe artifact loading. Motion checkpoint readers now route
  through a shared helper that calls `torch.load(..., weights_only=True)`,
  validates mapping-shaped artifacts, and keeps inverse, inverse-timestep,
  compact surrogate, and per-step surrogate loaders on the same safe contract.
  The changed-file architecture ratchet exposed pre-existing surrogate
  train/optimize budget violations, now tracked for decomposition in #7294.
- **2026-06-11** - Isolated optional dependency import mocks for #7307.
  Tests for OpenSim, MuJoCo video export, and Drake visualizer/analysis
  imports now install fake optional packages only inside scoped import
  fixtures. The shared optional-dependency helper restores dependency and
  target-module cache entries after each test, and repo-hygiene coverage
  rejects new module-scope `sys.modules` mocks for optional engine/media
  dependencies.
- **2026-06-11** - Finalized the cross-engine dashboard window factory split
  for #7316. `CrossEngineDashboardWindow()` now constructs the deferred PyQt
  window instead of raising a direct-instantiation placeholder, while the
  extracted fallback engine stub and `_build_qt_window()` path continue to keep
  the dashboard module under the tracked file-size budget.
- **2026-06-10** - Split the cross-engine dashboard window factory for #7288.
  `src/launchers/cross_engine_dashboard.py` now keeps the compatibility
  window facade below the architecture budget by moving the concrete PyQt
  window body behind a deferred factory and the fallback engine stub into
  `src/launchers/cross_engine_dashboard_stubs.py`; the architecture budget
  exception for that dashboard file has been removed.
- **2026-06-11** - Split the motion surrogate training architecture for
  #7317. The compact-schema surrogate trainer now resolves legacy keyword
  arguments through `SurrogateTrainingOptions`, builds an explicit training
  context, and runs checkpoints/metrics through a focused loop state. The
  per-step dynamics trainer now separates data preparation, runtime object
  construction, epoch fitting, best-checkpoint evaluation, and JSON output
  writing. The per-step optimizer now resolves legacy positional options
  through `OptimizationOptions`, builds an optimization context, isolates
  regularizer/orientation/tracking loss calculation, and writes torque plus
  summary artifacts from a dedicated output helper while preserving existing
  CLI and call-site compatibility.
- **2026-06-11** - Hardened the #7314 PR-scoped unit gate in standard
  CI. Source and dependency PRs now fall through to the dependency-light unit
  lane instead of passing solely on touched test files, and targeted PR coverage
  invokes a changed-file coverage ratchet for production policy files.
- **2026-06-10** - Added the #7275 local WebSocket origin and launcher-token
  guard. Browser WebSocket clients now request a short-lived launcher
  capability token before opening simulation/chat sockets, and the backend
  validates allowed local origins plus token claims so local sockets are not
  ambiently reachable from arbitrary browser contexts. The Tauri backend IPC
  capability now ships concrete v2 permission definitions so Rust/Tauri checks
  can resolve the four local backend commands, and the Tauri Linux dependency
  install now retries apt lock collisions on the self-hosted runner pool.
- **2026-06-10** - Collapsed the legacy Frankenstein editor split modules into
  import shims for #7280. `src/tools/model_explorer/_frankenstein_model.py`
  now re-exports `frankenstein_editor.model.URDFModel`, and
  `_frankenstein_panels.py` re-exports the canonical `ModelPanel` and
  `StealComponentDialog`, preserving older import paths while keeping the
  implementation in the `frankenstein_editor` package. The split contract tests
  now assert shim identity and exercise the canonical URDF validation/export
  path through the legacy import.
- **2026-06-10** - Hardened the optional cloud client cache contract for
  #7300. Empty or whitespace-only `~/.golf-suite/cloud_token` files are now
  treated as absent credentials, leaving `CloudClient.token` as `None` and
  `is_logged_in` false while preserving valid cached-token behavior. The
  runtime login state now requires a truthy token even if a caller manually
  mutates the token field.
- **2026-06-10** - Tightened API and model-library boundary contracts for
  #7297, #7298, and #7299. Data Explorer import/list responses now expose the
  durable `dataset_id` required by row pagination, filter operators are
  validated at the request boundary instead of silently returning empty
  results for invalid operators, and `ModelLibrary.load_model(...,
force_download=True)` enforces the HTTPS-only `source_url` policy before any
  download I/O.
- **2026-06-10** - Hardened the Jules PR AutoFix `workflow_run` trust boundary.
  Failed-CI `workflow_run` events now use read-only metadata resolution and a
  PR comment that asks maintainers to run the privileged fixer through explicit
  `workflow_dispatch`; only the manual dispatch path can check out PR code,
  install dependencies, run autofix tools, commit, or push. Standard CI now
  enforces that boundary with `scripts/check_workflow_run_trust_boundary.py`
  and focused regression coverage.
- **2026-06-10** - Narrowed PR-scoped source coverage in standard CI to the
  changed `src/**/*.py` targets after the coverage-bypass fix. Source and
  dependency PRs still produce coverage and enforce the 75% floor, while the
  full per-package coverage enforcer runs only after the default full-coverage
  lane so focused PRs do not fail against unrelated modules.
- **2026-06-10** - Enforced the #7277 Docker build timeout while process
  stdout remains open. `src/launchers/docker_manager.py` now reads build output
  through a background queue while the build thread owns a wall-clock timeout
  and terminates the process tree on expiry, including the regression case
  where stdout never reaches EOF.
- **2026-06-10** - Closed the #7283 simulation WebSocket dependency-boundary
  gap. The simulation stream now resolves its engine manager through a
  WebSocket-safe dependency accessor instead of reaching directly through
  `websocket.app.state`, and missing engine-manager state returns a structured
  `service_unavailable` frame before the connection closes cleanly.
- **2026-06-10** - Narrowed PR-scoped source coverage in standard CI to the
  changed `src/**/*.py` targets after the coverage-bypass fix. Source and
  dependency PRs still produce coverage and enforce the 75% floor, while the
  full per-package coverage enforcer runs only after the default full-coverage
  lane so focused PRs do not fail against unrelated modules.
- **2026-06-10** - Enforced the #7277 Docker build timeout while process
  stdout remains open. `src/launchers/docker_manager.py` now reads build output
  through a background queue while the build thread owns a wall-clock timeout
  and terminates the process tree on expiry, including the regression case
  where stdout never reaches EOF.
- **2026-06-10** - Locked the #7278 standard CI dependency and audit
  contract to committed artifacts. Python jobs that install project runtime or
  dev dependencies now seed environments from `requirements.lock` or
  `requirements-dev.lock` before no-dependency editable installs, avoiding
  pip constraints parsing for lock entries with extras. The dev lock now
  includes the GUI-test extra so `--no-deps` editable installs still provide
  real PyQt6/pytest-qt modules in the unit gates, and `pip-audit` runs directly
  against the committed runtime/dev lock files instead of a live resolver
  result. The standard CI acceptance tests also reject blank lines immediately
  after shell continuations so the core pytest coverage command cannot be split
  into a partial command again (#7303).
- **2026-06-10** - Closed the #7273 PR-scoped coverage bypass in standard CI.
  PRs that change source, test, or dependency targets now fall through to the
  coverage-producing core test lane instead of using the workflow-only
  `--no-cov` shortcut, and per-package coverage enforcement runs whenever that
  lane produces `coverage.xml`.
- **2026-06-10** - Closed the #7279/#7282 audit hygiene wave. The Docker
  security scan still uploads HIGH/CRITICAL SARIF findings, while the table scan
  is the blocking gate for fixable HIGH/CRITICAL findings. The audited
  API and launcher production modules now route module loggers through
  `logging_pkg.logging_config.get_logger(__name__)`, with a repo-hygiene test
  preventing the remediated files from returning to direct `logging.getLogger`.
- **2026-06-10** - Hardened the audit regressions tracked by #7269, #7270,
  and #7271. Model Explorer inspect/compare path resolution now rejects
  absolute paths and parent traversal before resolving candidates only under
  approved model roots; motion-pipeline linear keypoint gap filling leaves
  unmatched low-confidence keypoints unchanged when neighboring frames have
  mismatched keypoint counts, including the pure-Python fallback; and
  `SwingBallFlightPipeline` now derives `LaunchConditions` using the simulator
  contract of radians for launch/azimuth angles and RPM for spin rate.
- **2026-06-10** - Completed the #7207 model explorer composition UX flow.
  `src/tools/model_explorer/composition_ux.py` now provides a headless
  drag/drop orchestration layer with library payloads, non-mutating ghost
  previews, target/source link highlights, validation summaries, committed
  drops, and a validation-aware export chooser for URDF/MJCF while keeping
  SDF/OSIM disabled until first-party writers exist. `FrankensteinEditor`
  exposes preview, drop-commit, and export-choice hooks so the existing
  source/working model UI can compose simple humanoid plus arm models with
  live validation feedback before export.
- **2026-06-10** - Added the #7214 C3D viewer renderer decision and backend
  contract. ADR-0030 chooses `pyqtgraph.opengl`/PyQtGL as the first desktop
  GPU playback backend while retaining matplotlib fallback, and
  `viewer_3d_backend.py` pins the 60 fps target plus parity checklist for
  scrubbing, speed control, loop playback, marker groups, view presets, and
  skeleton overlay. The BunkerShot calibration optimizer now imports
  `scipy.optimize` lazily so cross-engine equivalence imports can use
  `WrenchTrace` without optional calibration optimizer dependencies.
- **2026-06-10** - Added the #7340/#7343/#7344 UI responsiveness contract:
  launcher dependency probes, settings Docker/WSL checks, and C3D MP4 export
  must run off the GUI thread; C3D video export exposes cooperative progress
  and cancellation hooks that remove partial files on cancel.
- **2026-06-10** - Added the #7207 model explorer composition-flow controller.
  `src/tools/model_explorer/composition_flow.py` now attaches a complete
  source URDF model to a working Frankenstein model through a declared
  attachment point, immediately validates the composed result, and exports
  validation-gated URDF or MJCF preview content. `FrankensteinEditor` exposes
  the flow through an Attach Source Model action and public export helper,
  while `URDFModel.from_file()` carries attachment sidecar metadata into the
  editor.
- **2026-06-10** - Added model explorer attachment manifests for #7206.
  `src/tools/model_explorer/attachment_manifest.py` now loads versioned
  `<model>.attachments.json` sidecars with non-fatal warnings for malformed
  manifests, `ModelLibrary` exposes declared attachment points on path-backed
  repository/imported/sibling/static model info, and the attachment dialog
  prioritizes declared mount points while applying their interface-frame
  defaults and payload-limit warnings. The schema lives at
  `src/tools/model_explorer/attachment_manifest.schema.json`, with user docs
  under `docs/model_explorer/attachment-manifests.md`.
- **2026-06-10** - Split the launcher entrypoint below the file-size budget
  for #7217. Sidekick sidebar installation, process cleanup polling, launcher
  domain orchestration, and GUI startup bootstrap now live in focused modules,
  while the existing frameless-window helper remains under
  `src/launchers/launcher_ui/frameless_window.py`; the
  `src/launchers/upstream_drift_launcher.py` file-size exception is removed.
- **2026-06-10** - Hardened Rust mocap Python binding errors for #7252.
  `upstream-mocap-io` validates `parse_c3d` / `parse_trc` / `parse_bvh`
  path preconditions before file access, maps missing files to
  `FileNotFoundError`, maps other file-access failures to `OSError`, and
  preserves malformed present files as `ValueError` parse failures with the
  format and path in the error context.
- **2026-06-10** - Made motion-pipeline hook failures observable for #7250.
  `PipelineConfig.strict_hooks` now switches per-stage hooks from lenient
  traceback logging to fail-fast `HookExecutionError` diagnostics, while the
  default lenient mode logs hook tracebacks with `logger.exception` and
  continues the pipeline.
- **2026-06-10** - Added the bounded inverse swing optimization core for #7220.
  `src/shared/python/physics/swing_optimizer.py` now exposes `FlightTarget`,
  `ClubPreset`, `SwingOptimizer`, and convergence diagnostics for solving
  speed/loft/attack/face-to-path parameters against the existing forward
  `SwingBallFlightPipeline`; GUI target mode remains follow-up scope.
- **2026-06-10** - Consolidated mocap marker NaN occlusion handling for #7251.
  C3D and TRC source adapters now delegate marker-triplet NaN detection to the
  shared `motion_pipeline.sources._marker_coordinates` helper, and the Python
  TRC fallback skips textual `nan` marker rows the same way the Rust-backed
  adapter paths skip occluded samples.
- **2026-06-10** - Added the first #7207 model explorer library-panel
  unification slice. `ModelLoaderDialog` now exposes a single searchable
  library tree covering every `ModelLibrary.list_available_models()` category,
  including sibling repositories, with first-party format-badge inference
  backed by headless controller/model tests.
- **2026-06-10** - Completed the #7205 Frankenstein composition validation
  surface. `CompositionValidator` now emits warning-level findings for heavy
  attached subtrees and direct attachment geometry AABB overlaps, while the
  active Frankenstein model panel surfaces current validation findings in a
  dedicated list before save/export.
- **2026-06-10** - Decided React/Tauri launcher parity for #7221.
  ADR-0028 keeps React/Tauri on the manifest-driven multi-window model while
  PyQt remains canonical for embedded tabs/docks. The React dashboard now
  persists a manifest-keyed launcher window registry and exposes a window
  list/focus menu backed by the existing launch API.
- **2026-06-10** - Consolidated launcher startup ownership for #7215.
  `launch_golf_suite.py` is now a compatibility shim over the canonical
  `launch_upstream_drift.py` entry point. Classic PyQt startup preflights the
  Qt platform and selects `QT_QPA_PLATFORM=offscreen` on headless Linux, while
  the local API server tolerates unavailable optional engine-manager imports
  and reports an empty engine set instead of failing startup.
- **2026-06-10** - Removed unsafe Drake pose pickle deserialization from
  `src/shared/python/pose_interchange/pose_io.py`. Drake `.drake` initial-state
  files now use JSON for `{q, v, model_metadata}`, and legacy binary/non-JSON
  payloads are rejected before any deserialization path can execute.
- **2026-06-10** - Preserved the legacy golf visualizer dataset contract after
  row extraction optimization: `extract_frame_data` still requires the BASEQ,
  ZTCFQ, and DELTAQ datasets and returns zero-vector frame data when the
  requested row is unavailable.
- **2026-06-10** - Added a first-party Frankenstein composition validation
  slice for #7205. `src/tools/model_explorer/composition_validator.py` now
  emits structured error/warning findings for duplicate URDF names, orphaned
  joints, invalid root counts, disconnected links, kinematic cycles, and
  moving-link mass/inertia contracts. The active Frankenstein editor model
  export path blocks validation errors by default while retaining an explicit
  `force=True` escape hatch for recovery exports.
- **2026-06-10** - Added the LauncherContext in-process event bus and shared
  value registry for embedded tools (#7210): `launcher_embed.context` now
  defines the `LauncherContext` protocol plus an in-memory implementation with
  snapshot-safe dispatch, idempotent unsubscribe handles, and keyed
  `value_changed:<key>` notifications. `EmbeddedHostWidget` owns one context,
  injects it into opt-in tools via `set_launcher_context(ctx)`, and emits
  `tab.opened` / `tab.closed` lifecycle events while preserving legacy tools
  that do not implement the hook. The same context can back Sidekick's
  `LauncherSubtabPort` workspace surface through its existing `list/get/set`
  contract.
- **2026-06-10** - Optimized legacy golf visualizer frame extraction by reading
  each Pandas dataset row once per frame before point/vector extraction, reducing
  repeated `.iloc` lookup overhead while preserving fallback behavior for missing
  rows and columns.
- **2026-06-10** - Extended the Rust C3D parser for #7212. The
  `upstream-mocap-io` C3D path now decodes int16 and float analog channel data,
  surfaces additive PyO3 `analog` and `force_platforms` keys, parses
  `FORCE_PLATFORM:{TYPE,CHANNEL,CORNERS,ORIGIN}`, and preserves existing
  marker/event dictionary keys and marker-only fixture behavior.
- **2026-06-10** - Consolidated configuration ownership for #7216. Removed
  the root `config/` and `configs/` trees: CI/governance policy now lives in
  `scripts/config/`, BunkerShot3D calibration YAML lives under
  `src/bunkershot3d/calibration/configs/`, and UX field/error seed YAML lives
  under `src/shared/python/ux/config/`. Added
  `docs/development/configuration-systems.md` plus regression coverage so new
  root config directories do not reappear.
- **2026-06-10** - Repaired the Linux dependency-consistency lockfile drift
  after #7231. `requirements-dev.lock` now matches the Python 3.12 Linux
  `pip-compile --extra dev` output used by CI, removing Windows-only transitive
  packages and restoring `uvloop` for the Linux `uvicorn[standard]` stack.
- **2026-06-10** - Repaired Rust TRC row-validation parity for #7213.
  `rust_core/upstream-mocap-io` now rejects invalid or non-finite frame/time
  columns before accepting marker rows, preserving the Python adapter's
  malformed-line contract when contributors install a fresh native wheel. The
  Rust wheel CI lane now runs `tests/unit/motion_pipeline/sources` after
  installing built wheels so OpenCap and TRC/C3D/BVH adapter behavior is
  verified against the actual Maturin artifacts.
- **2026-06-10** - Unified MATLAB engine loading through the registry for
  #7219. `EngineManager._load_engine()` now obtains MATLAB engines through
  `EngineRegistration.factory()` like every other engine instead of branching
  into a private `matlab.engine.start_matlab` path. `src.engines.loaders`
  owns the Simscape adapter loaders for both `MATLAB_2D` and `MATLAB_3D`,
  while the command-line launcher still routes web-only MATLAB direct launches
  to the web UI.
- **2026-06-10** - Added the first-party OpenSim `.osim` loader for #7203.
  `src/tools/model_explorer/osim_loader.py` parses OpenSim 3.x
  `parent_body`/`body` joints and OpenSim 4.x socket-frame joints into the
  existing `ParsedModel` contract, exposes validated `CanonicalModel`
  conversion for composition, maps Pin/Slider/Ball/Weld/Free/Custom joints,
  records unconverted ForceSet/ConstraintSet/MarkerSet elements as warnings,
  and floors non-physical ground/zero inertia values only where needed for
  contract validation. Model Explorer discovery/import paths now classify
  `.osim` files from sibling repos and route opened `.osim` files through the
  loader without editing vendored `model_generation` modules.
- **2026-06-10** - Added Drake SDF model loading for #7204. The model
  explorer now provides a first-party `SdfLoader` under
  `src.tools.model_explorer`, parsing SDFormat links, inertials, primitive and
  mesh geometry, joint axes/limits/dynamics, SDFormat 1.8 `relative_to` poses,
  and ball/universal joints into the existing canonical model contract.
  Sibling model discovery now classifies `.sdf` files from `Drake_Models`
  alongside URDF and MJCF assets so Drake-native models can be browsed and
  composed.
- **2026-06-10** - Preserved URDF fixed-joint topology through MJCF
  roundtrips for #7208: URDF-to-MJCF conversion keeps MuJoCo weld semantics by
  emitting fixed children as nested bodies without joint elements while encoding
  the original fixed joint name, and MJCF-to-URDF decoding restores that name
  only for welded nested bodies. Regression coverage now asserts link sets,
  fixed and movable joint names/types, parent-child topology, and fixed-joint
  origin translation through URDF -> MJCF -> URDF.
- **2026-06-10** - Added entry-point based embeddable-tool adapter discovery
  for #7211. The launcher bootstrap now imports
  `upstream_drift.embeddable_tools` package entry points before falling back to
  the in-tree adapter list, de-duplicates adapter module paths, and preserves
  registry-diff tracking for adapter registration. `pyproject.toml` declares
  the first-party embeddable tool adapter entry points so installed wheels and
  editable checkouts share one discovery contract.
- **2026-06-10** - Added the headless ball-flight REST simulation route for
  #7218. `POST /tools/ball-flight/simulate` now validates launch, spin, wind,
  model, and integration-window inputs through Pydantic models, delegates to
  the existing `FlightModelRegistry` / `UnifiedLaunchConditions` physics stack,
  and registers the `ball_flight` tool alongside the existing API route map.
- **2026-06-10** - Refreshed the Module Map against the actual source tree
  (the previous tree listed entry points and API files that no longer
  exist) and linked the operational project map. The full gap inventory
  from the 2026-06-10 operational deep dive lives in
  `docs/architecture/PROJECT_MAP.md` §16, tracked by issues #7202-#7221
  (model-composition epic, sidekick agent wiring, startup + config
  consolidation, and related work). Landed alongside:
  sidekick subtab host port + pop-out lifecycle hooks (#7199), the Rust C3D
  1-D `POINT:UNITS` fix with full `data/` coverage (#7200), and sibling
  model-repository discovery in the model explorer (#7201).
- **2026-06-10** - Repaired remaining #7189 packaging gate regressions after
  the branch merge: Tauri Linux dependency installs now wait on both apt and
  dpkg locks, and the WGS calculator keeps GUI theme imports inside the plot-tab
  path so the installed `sidekick run` wheel smoke can load the headless engine
  without requiring PyQt6 or the top-level `shared` GUI theme package. The
  standalone Sidekick wheel smoke matrix now matches the Python 3.11+ package
  floor, and the Python-version coherence guard covers that workflow.
- **2026-06-10** - Resolved Python-version provenance drift for #7160:
  `pyproject.toml`, `install.sh`, `CLAUDE.md`, user-facing installation docs,
  `SPEC.md`, the standard CI test matrix, Docker base images, and
  `requirements.lock` now describe one coherent policy. The supported floor is
  Python 3.11, standard CI tests Python 3.11 and 3.12, and the production
  Docker image plus lockfile remain generated on Python 3.12. Added
  `scripts/ci/check_python_version_coherence.py` and focused tests so the
  floor, classifiers, mypy target, installer floor, lock header, Docker base,
  and CI versions cannot silently diverge again.
- **2026-06-10** - Hardened the production Docker dependency audit inputs for
  #7160 follow-up CI: Docker builder/runtime pip pins now use patched pip
  26.1.2, runtime metadata declares `Mako>=1.3.12` and `PyJWT>=2.13.0`,
  `requirements.lock` matches those security floors, and the third-party
  license ledger covers the newly explicit Mako dependency.
- **2026-06-10** - Tightened test-isolation and optional-dependency contracts
  for #7155/#7158: the MuJoCo dependency mock is function-scoped, affected
  MuJoCo tests initialize their own required state, launcher tests route
  `sys.modules` cleanup through the local cleanup fixture, and
  `test_api_extended.py` uses the shared optional-dependency helper with
  current path-validation imports instead of a blanket module-level skip. The
  local-only workflow routing guard now installs its YAML parser in an isolated
  workspace venv so self-hosted runners with PEP 668 system Python policy still
  execute the guard instead of failing during dependency bootstrap. The
  follow-up CI hardening keeps sidekick copied-test collection self-contained,
  avoids dynamic source execution in launcher tests, and refreshes generated
  dependency artifacts against the canonical project metadata.
- **2026-06-09** - Added a changed-file architecture budget gate for #7131/#7133: `scripts/ci/check_architecture_budget.py` now scans changed production Python files for functions over 100 lines and callable signatures over 8 effective parameters (excluding `self`/`cls`), with owned/expiring exceptions configured in `scripts/config/architecture_budget.json`. The standard CI workflow runs the guard beside the file-size and module-size gates, and focused tests pin long-function, parameter-count, exception, and test-path skip behavior.
- **2026-07-29** - Recorded the Bolt IK vector norm optimization: The `pinocchio_golf.diff_ik` module now uses `math.sqrt(np.vdot(err, err))` inside its `differential_ik` and `solve_dual_frame_ik` loop conditions instead of `np.linalg.norm(err)`. This eliminates array allocation overhead on the hot path for ~2x performance speedup without changing the mathematical behavior.
- **2026-06-02** - Restored visible Sidekick sidebar tab hover affordance (#7109): the synced tools-sidebar design-token QSS now styles unselected `QTabBar` tabs on hover with the soft accent surface while keeping the selected-tab rule separate, and a headless unit regression pins the generated stylesheet contract.
- **2026-06-02** - Fixed Windows taskbar identity for the UpstreamDrift launcher (#7107): `src.shared.python.ui.window_icon` now declares an AppUserModelID before showing the first window, applies the resolved icon to both the `QApplication` and top-level window, and covers the Windows API call plus icon application contract with focused unit tests.
- **2026-06-02** - Removed obsolete archived launcher entries (#7108): the deprecated MuJoCo, MATLAB, and motion-capture archived launchers are no longer advertised through the launcher manifest or tool catalog, and launcher regression coverage now asserts the surviving catalog paths without maintaining tests for removed archived entry points.
- **2026-06-02** - Hardened the core CI PR test lane for workflow-only pull requests (#7079): when the diff contains no core Python, test, or dependency targets, the core matrix exits after change detection instead of falling through to the full coverage lane. Source/dependency PRs with no changed tests still run the default core suite, preserving coverage while avoiding OOM-prone full-suite runs for GitHub Actions dependency bumps.
- **2026-06-02** - Recorded the Bolt small-vector norm optimization (#7098): scalar ball-flight force calculation, Waterloo/Penner and spin-decay flight models, and swing-to-launch derivation now use fixed-arity `math.hypot` for known 2D/3D vectors instead of `np.linalg.norm`, avoiding NumPy reduction overhead while preserving the existing one-dimensional vector contracts.
- **2026-06-02** - Recorded the golf visualizer camera-basis norm optimization (#7101): `GolfVisualizerWidget` now uses fixed-arity `math.hypot` for the known 3D forward/right camera vectors instead of `np.linalg.norm`, avoiding NumPy reduction overhead while preserving the existing fallback behavior for degenerate vectors.
- **2026-06-02** - Hardened cross-engine equivalence gate NaN handling and corrected JaxSim/Pinocchio parity test parameters (#7095, #7097): `_run_engine_checked` now distinguishes all-NaN grip (grip body absent from URDF — Drake's documented design for missing `club_grip`) from partial-NaN/Inf grip (simulation divergence). All-NaN raises `_EngineBindingsError` so the aggregation test skips the engine as unavailable; partial-NaN/Inf calls `pytest.fail` so a broken-but-runnable backend remains a hard gate failure (per reviewer feedback on #7099). The second JaxSim-vs-Pinocchio parametrized case was changed from a non-zero position to zero position: JaxSim uses INERTIAL velocity representation (angular momentum about world origin) while Pinocchio uses LOCAL (about CoM), and these two representations diverge in `M` and `h` at non-zero body positions via the parallel-axis theorem — the zero-position fix makes both representations equivalent while still exercising full mixed angular+linear Coriolis effects. Updated cross-engine gate docstrings to accurately describe that the 5 mm grip RMSE tolerance applies to cross-engine agreement only; the per-engine address-vs-Simscape check is a world-frame origin plausibility gate, not a post-registration RMSE gate (post-registration error is identically zero by construction).
- **2026-06-02** - Cleaned up docs root organization for #7063 after reconciling
  the branch with the newer mainline governance/operations/reviews layout. Loose
  root-level markdown is moved into topic subdirectories, `docs/sphinx/conf.py`
  no longer references the stale `TRACKED_TASK` placeholder extension, and
  `tests/docs/test_docs_structure.py` now enforces root markdown cleanliness plus
  valid example-index references while preserving the real runnable
  `docs/examples/` subtree that landed on main.
- **2026-06-01** - Repaired the UD-only Sidekick `agent`/`standalone` subpackages (#7066, #7067, #7068). (1) `agent/subtab_adapter.py` undo was inert: `_pack_undo` returned an opaque `subtab:kind:nonce` token but never set `metadata["_undo"]`, so `SidekickActionService._maybe_register_undo` never registered an inverse and `service.undo()` failed for all 5 reversible actions. Each reversible handler now emits `metadata={"_undo": {"action_id", "params"}}` (mirroring `_ToggleHandler`); focus/show/hide/set_variable/state_profile.save now genuinely round-trip. Added a real `subtab.state_profile.delete` action (and `SubtabActionPort.state_profile_delete`) so a freshly-saved profile has a well-defined inverse; an overwriting save restores the prior payload. (2) `standalone/runner.py` registered ~1/40 calculators and re-derived WGS with hard-coded `delta_h`/`delta_s` literals that diverged from canonical `WGS_DELTA_H`/`WGS_DELTA_S`. It now lazily registers 5 canonical `process_calculators` engines (`wgs_reactor`, `water_vapor_pressure`, `flare`, `financial`, `syngas_water`) via thin dict-returning adapters; WGS routes through the canonical `WGSReactorEngine` so the equilibrium constants live in exactly one module. Registration stays lazy so the headless runner imports with zero PyQt6/scipy at module load. (3) `standalone/window.py` Save/Load Profile menu actions were `logger.info("not yet implemented — T8")` stubs; they now wire to `StandaloneSessionStore.save_profile/load_profile` through a `ProfilePayload` (layout + theme), the previously-dead `host_action_port` is consumed via a `host_action_port()` accessor, and `__all__` was added to `onboarding`, `preferences`, `runner`, and `session_store`. Tests: real `service.undo` state-restoration per reversible subtab action, JSON-fixture round-trip per registered calculator + a "WGS constants in exactly one module" guard, headless profile round-trip, host-port accessor, and a `__all__` hygiene parametrization.
- **2026-06-01** - Fixed `BiomechanicalModel.add_segment` segment-name validation drift (#7045): `segment_masses` (from `estimate_segment_masses`) is keyed by the full segment name (e.g. `right_thigh`), matching the mass lookup in `compute_dynamic_com`, but `add_segment` validated membership using the mapped anthropometry key (`thigh`) and so rejected every laterally-named segment as "Unknown segment name". `add_segment` now validates against the full name, restoring the 3 red `tests/unit/biomechanics/test_dynamic_com.py` cases to green.
- **2026-06-01** - Resolved API review regressions (#7037; #7031, #7028, #7027): expired `TaskManager` entries are no longer refreshed by mutation paths; cancelled chat streams preserve tool-call/tool-result pairing for unexecuted calls; Data Explorer dataset stats stream every row instead of stopping at the preview cap; and cloud-token chmod hardening now has regression coverage.
- **2026-06-01** - Applied public physics/config review fixes (#7015, #7017, #6954): the documented `src.shared.python.physics.impact_model` public package now carries the private impact fixes for expected energy loss, contact-onset clearance, and rolling-friction spin caps; provider catalog iteration deduplicates canonical IDs while preserving alternate checkout-name discovery; and public-package/provider tests lock the behavior.
- **2026-06-01** - Fixed orphaned chat-stream daemon threads on client disconnect (#6981): `ChatService.stream_response` (`src/api/services/chat_service.py`) now passes a `threading.Event` cancellation token into the `_stream_to_queue` worker. The async consumer sets the flag in a `finally` block — which runs on normal completion, consumer error, and `GeneratorExit` from `aclose()` on client/WebSocket disconnect — then joins the worker (bounded 5 s). The worker checks the flag at the top of its outer loop, inside the adapter `stream_response` pull loop, before persisting messages, and before each tool call, so it stops pulling from the adapter and no longer takes `self._lock` to persist messages for an abandoned session. Regression test in `tests/unit/api/test_chat_service_stream_stop.py`.
- **2026-06-01** - Replaced smoke-only tests with value-asserting coverage for three calc modules (#6998, #6999, #7003): pressure-drop flow calculations (Darcy-Weisbach, Re=2300/4000 regime boundaries, hydrostatic-head sign convention, API RP 14E erosional velocity, expansion-factor bounds, negatives→ValueError); data-fitting solvers (2-link analytical IK round-trip vs synthetic ground truth, numerical IK convergence, forward-kinematics geometry, anthropometric parameter estimation vs Dempster fractions, residual contracts); and thermo property backends (CoolProp input validation, phase/quality determination, simplified ideal-gas/liquid correlations, Antoine saturation pressure/temperature round-trip, optional CoolProp/Cantera skips). Fixed a real robustness bug in `determine_phase_and_quality` (`sidekick/calculators/thermo/_property_backends.py`): a non-Cantera `water` object raised an uncaught `AttributeError` on `.TQ`; now caught so the function correctly returns `("unknown", 0.0)` per its contract.
- **2026-05-31** - Hardened JaxSim readiness and parity gates (#6880, #6881, #6882, #6884): `EngineManager` now registers JaxSim as a runtime-backed engine, only marks runtime-backed engines available when both adapter/provider paths and importable runtime dependencies are present, preserves DbC path-policy failures as provider-discovery misses instead of constructor crashes, and uses a required-JUnit testcase assertion in the cross-engine workflow so skipped/missing JaxSim/Pinocchio parity cases fail CI.
- **2026-05-31** - Fixed two HIGH-severity physics-audit defects (#6890, #6891): `JaxSimBackend.compute_jacobian` now restacks the native JaxSim free-floating Jacobian to the canonical `[angular; linear; joints]` convention — permuting the six base columns and the six spatial output rows — so `J·v` and `Jᵀ·force` agree with `M`/`h`/`v`/inverse-dynamics; and the cross-engine conformance harness no longer counts a missing required method on an advertised capability (now `passed=False`) or a throwing `supports()` query (now a failure, not a swallowed free pass) as a passing skip, closing a CC-8 gate-integrity hole. Genuine missing capabilities remain legitimate skips.
- **2026-05-31** - Recovered closed review-feedback fixes for the metadata-driven UX wrappers: the shared `simulation.engine` metadata now includes `jaxsim` for generated TypeScript/PyQt engine selectors, and PyQt `HelpfulField` free-form fields with `valid_range: null` now render an editable `QLineEdit` instead of an empty combo box.
- **2026-05-31** - Added the CC-22 offline Nimble gradient-oracle surface for issue #6795: `tools.offline_validation.nimble_gradient_oracle` provides deterministic request/response comparison types, lazy optional `nimblephysics==0.10.52.2` plus PyTorch loading, structured skip behavior for core installs, and a runtime-boundary test that forbids Nimble imports from `src/`.
- **2026-05-31** - Added the CC-34 engine selector/comparison UI surface (#6807): the React simulation GUI now exposes a capability-aware multi-engine comparison panel, greys out unavailable or unsupported engines from existing capability metadata, captures per-engine run provenance, and renders side-by-side columns with divergence annotations for shared numeric outputs.
- **2026-05-31** - Added the CC-35 workspace project/session spine and results-browser view models (#6808): `src/shared/python/workspace/` now persists project, subject, session, and dataset metadata in `project.json` and indexes CC-4 HDF5 trace artifacts with CC-6 `provenance_*` metadata for session/backend/text filtering.
- **2026-05-31** - Added the CC-23 moving-horizon estimator near-real-time path (#6796): `src/shared/python/estimation/moving_horizon.py` now maintains a bounded rolling window over canonical samples, builds fixed-parameter MAP objectives from the CC-19 solver surface, warm-starts from the previous window, records latency against a stated 50 ms default budget, and exposes a callback payload for realtime integration.
- **2026-05-31** - Added the CC-32 canonical-core app shell registry (#6805): canonical-core estimation and comparison now appear as shared launcher tools in both PyQt6 and React/Tauri surfaces through ADR-0013 `launcher_embed` registration, shared manifest metadata, and `/tools/canonical-core/*` routes while leaving the CC-19/CC-27 service bodies to their dedicated implementation work.
- **2026-05-31** - Added the Sidekick Canonical Core retrieval Q&A tool (#6810): the chat service can now expose a read-only `answer_canonical_core_question` tool backed by a bounded local Canonical Core corpus, deterministic extractive answers, and `path:start-end` citations. The behavior is documented in `docs/sidekick/README.md` and `docs/specs/active/sidekick-canonical-core-retrieval-qa.md`.
- **2026-05-31** - Added the CC-36 config validation setup wizard (#6809): canonical-core setup now has a deterministic preflight API, headless wizard view model, launcher embeddable tool, and default model block coverage for validating units, frames, model dimensions, and subject calibration before engine execution.
- **2026-05-31** - Added the CC-38 Sidekick canonical-core tool adapter (#6811): Sidekick can now expose bounded `canonical.configure`, `canonical.validate`, `canonical.run`, `canonical.compare`, and `canonical.interpret` actions through `CanonicalToolAdapter` and a host-supplied `CanonicalActionPort`, preserving the existing audit, policy, dry-run, and destructive-confirmation gates.
- **2026-05-31** - Added the CC-7 cross-engine conformance harness for issue #6779: the engine-core validator now emits parity checks/results for canonical q/v/a traces, documents the merge-gate contract in the parity spec, and includes focused conformance tests plus hardened optional-engine CI wiring.
- **2026-05-31** - Added the Pinocchio canonical-v2 reference adapter slice for issue #6782: `pose_interchange.adapters.pinocchio_reference` now remaps canonical `[xyz, quat_wxyz]` and `[angular; linear]` q/v/a states to Pinocchio's `[xyz, quat_xyzw]` and `[linear; angular]` conventions, declares inverse-dynamics, forward-dynamics, and gradient capabilities, exposes FK/Jacobian/RNEA/ABA boundaries with an optional Rust trajectory path, and includes focused unit coverage for remap, fallback dynamics, and inertial-parameter gradients.
- **2026-05-31** - Added the MuJoCo canonical-v2 adapter slice for issue #6783: pose interchange now includes MuJoCo q/v/a remapping and capability metadata, the simulation backend exposes inverse-dynamics support, soft-contact divergence is documented in the canonical-v2 conventions, and focused unit tests cover adapter and backend behavior.
- **2026-05-31** - Added the CC-11 differential-testing report scaffold for issue #6784: `scripts/validation/cross_engine_differential_report.py` now generates normalized machine-readable and Markdown validation artifacts under `docs/validation/`, including dependency-blocked defaults and CC-7 conformance-harness normalization tests.
- **2026-05-31** - Added the CC-24 canonical ZTCF/ZVCF analysis bridge (#6797): simulation backends now expose canonical zero-torque crossing and zero-velocity crossing analysis helpers, extend the results schema v2 documentation, and cover AffineDrift-compatible event extraction and result serialization with focused unit tests.
- **2026-05-31** - Added canonical-core CI wiring for issue #6780: cross-engine equivalence now exposes per-engine conformance jobs, heavy optional stacks remain self-hosted and opt-in, canonical-core Jules templates document adapter/conformance/docstring tasks, and the JaxSim forward-simulation analytic reference uses the canonical gravity convention with the current tolerance envelope.
- **2026-05-31** - Added the CC-12 canonical observations schema for markerless pose ingestion (#6785): `src/shared/python/pose_estimation/observations.py` now preserves detector layout, calibrated camera records, per-camera 2D keypoints, per-keypoint confidence, optional triangulated 3D keypoints, JSON round-tripping, and trace metadata attachment, with fixtures, docs, and unit coverage.
- **2026-05-31** - Added the CC-14 OpenCap integration slice (#6787): the motion pipeline can now ingest OpenCap-style marker/keypoint exports through a source adapter, register the source contract, validate local fixtures, and document the supported OpenCap import format for turnkey secondary ingestion.
- **2026-05-31** - Added the CC-13 Pose2Sim integration slice (#6786): the motion pipeline now includes Pose2Sim fixture ingestion, source adapter exports, MediaPipe JSON compatibility wiring, and motion-pipeline documentation for primary local multi-camera workflows.
- **2026-05-31** - Added the CC-25 engine-agnostic wrench/GRF extraction bridge (#6798): the shared simulation backend layer now converts canonical `Trace.wrench` arrays to and from the existing `bunkershot3d.postproc.WrenchTrace` primitive, exposes impulse helpers and trace attachment, documents the unified `(T, 6)` wrench layout, and validates the static body-weight support case.
- **2026-05-31** - Added the CC-17 synthetic ground-truth rig and identifiability probes (#6790): estimation now exposes synthetic fixture generation, forward-model protocols, identifiability diagnostics, documentation, and focused tests for validating estimator inputs before fitting real trials.
- **2026-05-31** - Added the CC-27 cross-engine comparison report module (#6800): `simulation_backends.compare()` now runs selected backends from identical user input and emits structured side-by-side kinematics, kinetics, ZTCF/ZVCF, and wrench panels with divergence registry annotations and per-panel provenance; `compare_cli.py` provides a one-command Markdown/JSON report path.
- **2026-05-31** - Hardened the Bot CI trigger workflow so invalid PAT-style secrets no longer block fallback to the repository token; token validation now tries `BOT_PAT`, `RUNNER_CHECK_TOKEN`, and `github.token` in order before deciding CI cannot be triggered for bot-authored PRs.

- **2026-05-31** - Added the CC-21 AddBiomechanics inertia-prior importer (#6794): `src/shared/python/anthropometrics/addbiomechanics_priors.py` validates bounded calibration exports, converts body-segment mass/COM/inertia fields into estimator-compatible prior payloads, and documents the calibration pipeline with deterministic persistence and validation coverage.
- **2026-05-31** - Added the CC-26 AffineDrift coupling surface (#6799): `src/shared/python/analysis/affine_drift_coupling.py` now samples double-pendulum traces into pointwise drift/control-affine acceleration terms, exposes HDF5 persistence for coupling results, and documents canonical-v2 trace extraction in `docs/conventions/canonical-v2.md` and `docs/simulation_backends/results_schema_v2.md`.
- **2026-05-31** - Added the CC-16 output-only canonical C3D exporter (#6789): motion capture can now export marker trajectories from canonical state arrays to terminal C3D files with unit, label, sample-rate, and architecture guards that prevent C3D from becoming an internal intermediate.
- **2026-05-31** - Added the CC-28 Drake canonical-core adapter slice for issue #6801: the existing Drake pose adapter now declares AutoDiffXd/contact/trajectory capabilities, remaps canonical-v2 dynamic state blocks into Drake `QuaternionFloatingJoint` ordering with angular-velocity frame conversion, and registers the hydroelastic-vs-Pinocchio contact divergence in `docs/conformance/canonical_core_divergences.yaml`.
- **2026-05-31** - Added the CC-30 MyoSuite canonical-core adapter slice (#6803): activation-driven canonical-v2 state remapping for MyoSuite/MuJoCo MJCF layouts, explicit MUSCLES/FORWARD_DYN/CONTACT capability declaration with no joint-torque inverse-dynamics claim, upstream-muscle activation/force helper routing, and Trace v2.1 muscle-output persistence fields.
- **2026-05-31** - Added the CC-33 canonical 3D viewport provider decision (#6806): MeshCat is the selected default over Rerun and VTK/PyVista, with lazy provider metadata/selection/degradation and a Trace v2 overlay payload for canonical-v2 trajectory, marker, contact, and GRF/wrench data.
- **2026-05-31** - Tightened review-feedback guardrails for issues #6816 and #6827: the license ledger advisory now validates the OpenPose row cells directly, the cross-engine equivalence workflow runs when `pyproject.toml` changes so the JaxSim pin guard covers optional-extra drift, and the bot CI trigger validates `gh auth status` before attempting authenticated workflow dispatch.
- **2026-05-31** - Added canonical-core estimation residuals for issue #6791:
  pure reprojection, RNEA dynamics, anthropometric prior, and trajectory
  smoothness residual functions now live under `src/shared/python/estimation/`,
  with finite-difference Jacobian coverage, optional JAX autodiff Jacobians,
  and developer guidance in `docs/development/canonical_core_residuals.md`.
- **2026-05-31** - Hardened the runtime Docker image against the current Debian 13 medium-severity glibc, systemd/libudev, and sed CVEs by explicitly upgrading/installing `libc-bin`, `libc6`, `libsystemd0`, `libudev1`, and `sed` in the runtime apt layer while preserving the pinned `python:3.12-slim` base digest.
- **2026-05-31** - Added the launcher workspace tab close-to-background workflow for #6013: `DraggableTabWidget` can now background-close tabs without destroying their embedded widget, track backgrounded tab metadata, restore hidden tabs by title, and expose the feature through launcher UI close affordances. Regression coverage in `tests/launchers/test_workspace_tabs.py` validates close/restore behavior and state preservation.
- **2026-05-31** - Added the CC-15 calibratable keypoint-offset observation model: detector keypoints can now be calibrated against model joint centers as segment-frame offsets with covariance, standard error, confidence support, and residual helpers documented in `docs/conventions/keypoint-offset-model.md`.
- **2026-05-31** - Added CC-20 multi-trial / multi-view shared-parameter stacking: `src/shared/python/estimation/multi_trial.py` now solves independent per-trial spline blocks against one shared parameter block, excludes locked parameters from the decision vector, serializes shared-parameter specs for run manifests, and reports approximate shared-parameter posterior covariance so synthetic multi-trial fits can verify identifiable directions tighten with more data.
- **2026-05-31** - Added the canonical run `ProvenanceStamp` primitive for issue #6778: simulation traces, batch traces, and state checkpoints can now carry deterministic run metadata covering engine/model identifiers, timestamp, adapter version, units, feature flags, and dependency versions without changing the existing trace/checkpoint schemas.
- **2026-05-31** - Added the first canonical model core slice for issue #6775: `model_generation.canonical_model` now provides immutable engine-neutral links, joints, geometry, materials, stable deterministic JSON/model hashes, validation, conversion to existing model-generation core types, and URDF export through the existing writer.
- **2026-05-31** - Added metadata-driven helpful-field and provenance-value wrappers for the Idiot-Proof UX epic (#5968): PyQt6 and React controls now consume the shared field metadata/provenance contracts, UI field metadata is generated from `src/shared/python/ux/config/field_metadata.yaml`, and parity tests keep the TypeScript registry synchronized with the YAML source of truth.
- **2026-05-31** - Added the first unified engine capability taxonomy slice for issue #6777: `engine_core.capabilities.Capability` is now the canonical enum/query surface, simulation backend capabilities can answer canonical `supports()` checks while keeping legacy booleans, and architecture docs describe the adapter boundary.
- **2026-05-31** - Added a third-party license ledger for issue #6781 under `docs/legal/licenses.md`, with a CI-sized advisory checker that covers direct dependency declarations, keeps OpenPose visibly fenced as non-commercial opt-in, supports Python 3.10 via `tomli`, and avoids false core-install optional-engine findings from the local `scripts/jaxsim` helper directory.
- **2026-05-31** - Added canonical-v2 dynamic state support for CC-2 (#6774): `CanonicalState` now carries immutable `(q, v, a, t)` data with floating-base quaternion layout, manifold-safe integrate/difference operations, canonical-v1 lift helpers, and SE(3) quaternion utilities covered by shape, validation, and property-style round-trip tests.
- **2026-05-31** - Added the canonical-v2 pose interchange contract (#6773) with public exports from `src/shared/python/pose_interchange/__init__.py`, a conventions guide under `docs/conventions/canonical-v2.md`, and ADR coverage in `docs/adr/0026-canonical-dynamic-state-v2.md`.

- **2026-05-31** - Hardened the JaxSim #6648 URDF-to-SDF gate CI path by parsing inertial XML with `defusedxml` and preventing the core-only install guard from treating helper directories such as `scripts/jaxsim` as installed optional engines.
- **2026-05-30** - Hardened the JaxSim #6648 URDF-to-SDF inertial round-trip gate so converted SDF payloads fail on unexpected inertial links instead of silently accepting extra mass/inertia records; regression coverage now exercises the unexpected-link failure path.
- **2026-05-30** - Added JaxSim parameter-gradient sensitivity support (#6656): `SupportsParameterGradients` now captures pointwise parameter Jacobians, `JaxSimBackend` delegates to a JAX autodiff ZTCF sensitivity module over documented anthropometric parameters, tests validate autodiff against finite differences, and `scripts/jaxsim/plot_parameter_sensitivity.py` reproduces a sample sensitivity plot from measured states.
- **2026-06-17** - Optimized JaxSim trajectory parameter-gradient evaluation for #7562: `evaluate_ztcf_parameter_sensitivity_along_trajectory` now builds the selected autodiff transform once per call, batches measured `(q, v)` samples through `jax.vmap`, and validates finite `(T, 2, 5)` Jacobian output before returning.
- **2026-06-17** - Replaced explicit inverse effective-mass calculations for #7560: MuJoCo humanoid golf effective-mass helpers now share a solve-based kernel, finite-check mass matrices/Jacobians, and validate symmetric positive effective-mass output before returning.
- **2026-05-30** - Added JaxSim forward simulation rollout support (#6655): `JaxSimBackend.rollout` now drives `jaxsim.api.model.step`, returns the canonical `Trace` schema with full floating-base state, validates control/time preconditions, records convention metadata, and includes an analytic double-pendulum parity gate through the adapter seam.
- **2026-05-30** - Added the JaxSim/Pinocchio cross-engine dynamics parity gate (#6654): CI now runs a single-body installed-stack comparison for mass matrix, bias, gravity, and Coriolis terms, documents the tolerance envelope, and covers live JaxSim 0.9.0 model/data API compatibility.
- **2026-05-31** - Surfaced JaxSim through the capability-aware engine selector: API engine metadata, launcher capability profiles, exercise discovery, engine registry integration, and the React engine store now expose JaxSim with gated capability tooltips; the exercise dashboard opens the dedicated capability-driven JaxSim dashboard instead of a placeholder (issue #6658).
- **2026-05-31** - Added the JaxSim upgrade guard policy (#6660): CI now owns a pinned optional-dependency upgrade workflow for `jaxsim==0.9.0`, the version policy is documented in `docs/development/jaxsim_version_policy.md`, and the three-engine tutorial points users through the pinned extra before cross-engine equivalence and gradient checks are used to justify future upgrades.
- **2026-05-30** - Added the first JaxSim backend adapter (#6653): `JaxSimBackend` lazily maps JaxSim free-floating mass, bias, gravity, Coriolis, inverse-dynamics, and Jacobian APIs into engine-core load/query/dynamics protocols, declares JaxSim capabilities, and registers `EngineType.JAXSIM` in `LOADER_MAP`.
- **2026-05-30** - Rolled the backgrounding/pop-out lifecycle across every embedded tool (Sub-PR B of #6013): audited all 13 `src/tools/*/_embed_adapter.py` adapters for `cleanup()` idempotency and annotated each with a one-line `# background:` decision comment. Twelve adapters background fine at the structural defaults (`can_background`/`detach_to_window` → `True`) — they are CPU widgets or hold only in-memory state worth keeping alive while hidden, with no scarce GPU context at the adapter level and no modal-installer constraint. The `training_controller` adapter's `cleanup()` was tightened to the swap-then-clear pattern (drop widget refs first, never re-clean on a second call, never raise). The `pose_subscriber_demo` tool — the one holding a live `pose/canonical` realtime subscription — gained real `pause()`/`resume()` hooks: `pause()` releases the subscription so a hidden subscriber stops consuming traffic and `resume()` re-acquires it (widget hooks added to `src/tools/pose_subscriber_demo/gui.py`, forwarded by the adapter). No adapter needed `can_background=False`. Per-adapter idempotency, structural-default, pause/resume, and a full open→background→reopen→pop-out→dock-back state-preservation round-trip are covered in `tests/unit/launchers/test_embed_adapter_backgrounding_rollout.py` (34 tests).
- **2026-05-30** - Made embedded launcher tabs backgroundable and pop-out-able (Sub-PR A of #6013): added an additive `BackgroundableTool` protocol (`src/shared/python/launcher_embed/contract.py`, package bumped to `1.1.0`) with four optional hooks — `pause()`, `resume()`, `can_background()` (default `True`), and `detach_to_window()` (default `True`) — kept separate from `EmbeddableTool` so its `runtime_checkable` `isinstance` check still accepts the ~17 existing adapters, with hosts resolving the hooks structurally via `getattr`-with-default. `EmbeddedHostWidget` (`src/launchers/embedded_host.py`) now prompts "Close (keep running)" vs "Destroy" on tab close: background-close pauses the tool and stashes its widget hidden (re-surfaced with `resume()` on reopen), while destroy keeps the legacy `cleanup()` path. Added `pop_out_tab(tool_id)` / `dock_back(tool_id)` (re-parent the live widget into / out of a top-level `QMainWindow`; closing the popped-out window re-docks), a tab-bar context menu (Close-keep-running / Destroy / Pop out), and the public `backgrounded_tools() -> set[str]` API. Tests in `tests/unit/launchers/test_embedded_host_backgrounding.py`. Per-tool adapter rollout is tracked separately as Sub-PR B.
- **2026-05-30** - Added the JaxSim floating-base velocity convention contract (#6652): engine-core now defines body-fixed, inertial, and mixed velocity representations, normalization helpers to the suite's inertial canonical representation, gravity/base-frame units, and single-floating-body analytic `h`/`g` coverage tied to `SPATIAL_JACOBIAN_ORDER`.
- **2026-05-30** - Extended the engine capability taxonomy for JaxSim planning (#6651): `EngineCapabilities` now reports parameter gradients, state/control gradients, forward simulation, contact stepping, and trajectory optimization support with accessors, serialization round-trip coverage, and documented verified engine profiles.
- **2026-05-30** - Added the gated JaxSim optional dependency extra (`upstream-drift[jaxsim]`) pinned to `jaxsim==0.9.0`, with CPU-JAX-first documentation, core-install isolation coverage, and an optional SDF step smoke test for the JaxSim stack.
- **2026-05-30** - Added the JaxSim #6648 canonical URDF-to-SDF gate harness: sdformat CLI detection, SDF conversion, mass/inertia round-trip checks, BRICK setup documentation, and optional JaxSim loading coverage asserting the canonical 25-velocity model contract.
- **2026-05-30** - Added a full-src mypy ratchet for push-to-main CI: mypy now uses explicit package bases for namespace-package discovery, and push runs compare `mypy src --config-file pyproject.toml` against `scripts/config/full_src_mypy_baseline.json` so new type debt fails while the current unmasked backlog remains accountable.
- **2026-05-30** - Hardened the runtime Docker image against the current Debian 13 `libcap2` high-severity CVE by explicitly upgrading/installing `libcap2` during the runtime apt layer while preserving the pinned `python:3.12-slim` base digest.
- **2026-05-30** - Declared `pyarrow>=14.0.0` in the data/dev dependency surfaces and regenerated dependency artifacts so Parquet compactor/loader tests can collect in CI; `tests/unit/test_build_install_contracts.py` now falls back to `tomli` on Python 3.10.
- **2026-05-30** - Widen pinocchio version limit from `<3.0.0` to `<5.0.0` in `pyproject.toml` to resolve numpy 2.0 version compatibility conflict.
- **2026-05-29** - API security hardening (issue #6643): introduced `_assert_type` guard in `src/api/auth/dependencies.py` to narrow SQLAlchemy query-result types for MyPy strict mode, replaced the previous `type: ignore[return-value]` workarounds with explicit runtime assertions, and added `_lookup_cached_api_key`, `_lookup_api_key_by_prefix`, and `_get_active_user_for_api_key` helper functions for testability. Added `src/api/auth/dependencies.py` prefix-hash API-key lookup regression coverage in `tests/unit/api/test_api_hardening_6643.py`. Sim GUI honest messaging (issue #6641): updated `src/tools/bunker_shot_gui/gui.py` and `src/tools/putting_green_gui/gui.py` to surface explicit error and loading states instead of silently showing stale data; regression tests added in `tests/unit/test_sim_gui_honest_messaging_6641.py`.
- **2026-05-29** - Documented differentiable trajectory optimization behavior for zero-iteration runs: `optimize_trajectory()` now returns a valid `OptimizationResult` with the initial control sequence and an infinite gradient norm sentinel instead of reading an uninitialized gradient value.
- **2026-05-29** - Updated CI hygiene contract for PR #6624: agent-doc literal path validation now skips glob/brace patterns, root-clutter allowlist documents `launch_upstream_drift.py` as a substantive launcher entry point, module-size baseline exceptions remain owner/expiry governed, and the canonical Sidekick embeddable adapter stays under `src/tools/sidekick/_embed_adapter.py` after removing the obsolete duplicate shared-chat adapter.
- **2026-05-29** - Annotated cross-engine dashboard comparison results with per-engine velocity convention and units metadata in GUI result labels and headless logs so learners can see which native representation each engine result uses before normalized comparison (closes #6659).
- **2026-05-28** - Resolved python path resolution bug in `embedded_tool_bootstrap.py` and `upstream_drift_launcher.py` to fix launcher boot-time `ModuleNotFoundError` crashes and warnings.
- **2026-05-28** - Added sg-optimizer Phase 2: GeoJSON I/O (`course_io.py` with `HoleGeometry`, `load_hole_geojson`, `save_hole_geojson`), UTM geometry utilities (`geometry.py` with `LatLonPoint`, `UTMPoint`, `project_to_utm`, `utm_to_latlon`, `haversine_m` via pyproj), classic-holes library (`library.py` with 5 GeoJSON data files for Sawgrass 17, Augusta 13, Pebble 7, Road Hole 17, Cypress 16), `StateFeatures` dataclass factory (`features.py`), and full `TreeModel` with `forced_punch_out_probability` distribution (`mdp/tree_model.py`); adds `pyproj>=3.6.0` optional dependency (closes #6271).
- **2026-05-28** - Restored production symbols deleted by Bolt commit #6501: `_resolve_default_server` in `chat_dock_widget`, full 60-token `ThemeColors` derivation pipeline in `theme/api.py`, `ThemeColorsCompat` and `_derive_full_palette` in `theme/__init__.py`, `_tool_declarations_to_ollama` + `keep_alive`/`num_ctx` latency optimizations in `ollama_adapter.py`, and `_EmbedAdapter` + `_register()` in all 5 tool GUI modules; closes #6527, #6528, #6529. Also fixes sg_optimizer longitudinal dispersion applying wrong modifier column (closes #6343).
- **2026-05-27** - Confirmed Standalone Sidekick T2 (`StandaloneSidekickWindow` chat-first/calc-first layouts and profile switching) and T5 (state-profile round-trip with schema-version written to saved JSON) acceptance criteria with targeted new tests; closes #5980 and #5983.
- **2026-05-27** - Completed Standalone Sidekick T4 acceptance criteria: `sidekick run --calculator` now validates inputs via the Calculator Protocol, surfaces structured errors on validation/calculation failure (exit 3), unknown-calculator with fuzzy suggestions (exit 4), and I/O errors (exit 1); supports `--format json` and `--format csv`; full TDD coverage in `tests/unit/sidekick/standalone/test_run.py` (issue #5982).
- **2026-05-28** - Enabled dynamic MuJoCo GUI docking and styling in the launcher via DraggableTabWidget and dynamic ThemeManager palette application to resolve issue #6509.
- **2026-05-28** - Connected Model Explorer widget destroyed signal to cleanup method to ensure proper tool lifecycle in launcher simulation.
- **2026-05-28** - Resolved launcher widget parent reference crashes by using `self._launcher` instead of `self.parent()` in `SettingsWidget`.
- **2026-05-28** - Registered the shared.python.config subpackage in lazy loading to prevent mock-patching AttributeError during launcher diagnostics unit testing.
- **2026-05-27** - Resolved mypy type-checking errors by excluding Jython/OpenSim scripts from the pre-commit mypy hook and replaced print statements with logging.info/logging.warning in computeMomentArm.py and AGENT_INSTRUCTIONS.md to satisfy the no-print-in-src hook.
- **2026-05-26** - Folded remaining API/security/realtime/logging PR scope into the post-#6181 consolidation branch: `FitResult` now exposes explicit `fit_succeeded` and `solver_status` fields, the `.gitignore` secrets guard has an importable CI helper plus tests, and logging redaction preserves delimiters while redacting quoted, JSON, and comma-containing secret values.
- **2026-05-24** - Surfaced API database pool controls for non-SQLite deployments via `GOLF_DB_POOL_SIZE`, `GOLF_DB_POOL_RECYCLE`, and `GOLF_DB_POOL_PRE_PING`; `src/api/database.py` now builds non-SQLite engines from shared config accessors instead of hardcoded pool defaults, with regression coverage in `tests/unit/test_config_environment.py` and `tests/unit/api/test_database_init.py`.
- **2026-05-24** - Added shared `GOLF_REALTIME_HOST` / `GOLF_REALTIME_PORT` environment accessors and wired `src/shared/python/realtime/ws_pubsub.py` plus API diagnostics to use/report them, so realtime bind defaults no longer live only as hard-coded loopback literals.
- **2026-05-24** - Deferred realtime WebSocket backend resolution in `src/shared/python/realtime/ws_pubsub.py` until first explicit start/use and made `WSPubSub.start()` bring up the Python backend even when the instance was created with `autostart=False`; added focused regression coverage in `tests/shared/realtime/test_ws_pubsub.py`.
- **2026-05-24** - Improved CI/test observability for optional dependency lanes: optional pytest collection skips now emit one warning per skipped path with the missing module or symbol, the PyTorch CVAE cancellation regression now uses a wrapper progress sink instead of monkeypatching methods, and three standard workflow inventory jobs now have 15-minute budgets to reduce false timeouts on saturated self-hosted runners.
- **2026-05-23** - Closed the file-size budget grandfathering gap by requiring tracked baseline entries in `scripts/config/file_size_budget.json` for oversized files and adding regression coverage for untracked oversized files.
- **2026-05-23** - Tightened `src/shared/python/training/config.py` validation so boolean values are rejected for integer training caps such as `max_epochs` and `max_steps`, with regression coverage in `tests/unit/training/test_config.py`.
- **2026-05-23** - Deferred realtime WebSocket backend resolution in `src/shared/python/realtime/ws_pubsub.py` until `WSPubSub.start()`, `publish()`, or `subscribe()` first use so importing the module no longer probes optional runtime dependencies; added focused lazy-resolution regression coverage for the python publish fallback path.
- **2026-05-23** - Sanitized error payloads for the chat websocket connection to prevent leaks.
- **2026-05-23** - Added standalone Sidekick foundation (CLI entry point, PyQt window shell, and session store) per epic #5979.
- **2026-05-23** - Added the subprocess-isolated training Driver (`src/shared/python/training/runtime/subprocess_driver.py`, `worker_main.py`, `wire_protocol.py`) — `SubprocessDriver` satisfies the `Driver` Protocol so the scheduler swap is one-line, spawns workers via `core.process_safety.managed_popen` (mandatory per the error-handling ratchet), parses a newline-delimited JSON wire protocol whose payloads reuse `training.persistence` dicts, propagates cancel through stdin, surfaces worker crashes as FAILED RunResults with stderr context, and writes a `.training.pid` file per job so the launcher can detect orphaned workers via `scan_pidfiles` on restart. 65 new unit tests (wire-protocol round-trips, isolated worker-subprocess wire tests, end-to-end driver coverage of completion / cancel / crash / stderr isolation / pidfile lifecycle); follows issue #6015.
- **2026-05-23** - Wired the existing PyTorch inverse-CVAE training loop (`src/shared/python/motion_matching/inverse/training.py`) into the training-controller via a new `PyTorchCVAERunner` adapter (`src/shared/python/training/runtime/adapters/pytorch_cvae.py`). The adapter satisfies the `TrainingJobRunner` Protocol, translates `TrainingConfig.hyperparameters` into the loop's `TrainingConfig` dataclass, streams 6 `TrainingMetric`s per epoch (train_recon / train_kl / val_recon / val_kl as LOSS; beta / duration_s as SCALAR) tagged with `split=train|val`, and exposes the best-so-far checkpoint + `metrics.json` as `RunResult.artifacts`. The upstream loop gained two optional default-None kwargs — `on_epoch_end(metrics)` and `should_stop()` — so cooperative cancellation routes through `CancelToken.is_cancelled` without changing default behaviour (existing motion_matching tests unaffected). Adapter and regression tests are guarded by `pytest.importorskip("torch")`; the headless training-controller surface still imports cleanly without torch installed. Closes #6014.
- **2026-05-23** - Added the headless half of the training-controller dashboard tab (`src/tools/training_controller/`) per the in-scope portion of issue #6012: `TrainingDashboardController` MVC controller binding the backend `Scheduler` to a frozen `DashboardModel`, `TrainingJobLiveSubscriber` realtime-channel wrapper that decodes `training/<job_id>/progress` payloads into typed `TrainingMetric` / `TrainingStatus` events, and the `view_model` dataclasses (`JobRow`, `MetricSeries`, `ResourceSnapshot`, `GpuSnapshot`, `DashboardModel`) the GUI follow-up will render. 82 new headless unit tests (controller / live subscriber / view model); no PyQt6 import in `src/tools/training_controller/`. The PyQt6 widget surface (`gui.py`, `__main__.py`, `_embed_adapter.py`, `src/config/models.yaml` tile) is deferred to a follow-up PR that can be validated against a live display.
- **2026-05-23** - Added the model-training controller foundation (`src/shared/python/training/`) — PR1 contracts (status state machine, identifiers, resources, config, metrics, job/run records, compatibility checker, runner Protocols), PR2 backend (scheduler, in-process driver, runner registry, dataset library, JSON persistence, progress sinks: in-memory / JSONL-file / composite / realtime-channel), and PR3 backend additions (ResourceMonitor with psutil + optional pynvml, metric_summary helpers for best-per-metric / by-kind / by-tag / rolling means for noisy RL returns). Pure-Python, GUI-free; the headless backend that PR4's tab-backgrounding refactor and PR5's GUI tab + CVAE wiring build on. 332 unit tests passing in <1 s; 21 new public modules. The PyQt6 dashboard tab, the system-wide tab-backgrounding refactor, and the PyTorch CVAE adapter wiring are deferred to subsequent PRs that can be validated against a live display / torch environment.
- **2026-05-22** - Added the Sidekick agentic action layer (`src/shared/python/sidekick/agent/`) per epic #5967 and ADR-0017: feature catalog, audited `SidekickActionService` with default-deny policy and undo tokens, subtab and host action adapters, planner + tool-registry bridge, workflow runner, and chat-side action chip surface. 157 new unit tests; ten new public modules totalling ~3,000 LOC.
- **2026-05-22** - Tightened the CI error-handling ratchet so multiline `asyncio.gather(...)` calls are parsed across balanced parentheses before checking for `return_exceptions=`, and added focused regression tests that cover both the exempt and failing multiline forms.
- **2026-05-22** - Documented the API auth-cache overflow contract so cache saturation now evicts only the oldest lookup entries instead of flushing unrelated authenticated sessions, while preserving deterministic SHA-256 lookup keys for cross-worker stability.
- **2026-05-22** - Documented the motion-pipeline REST contract for preprocessing-step boolean coercion so `PipelineRequest` preserves Pydantic handling of `enabled` values like `"false"` when converting into `PipelineConfig`.
- **2026-05-23** - Added the standalone Sidekick UX/documentation layer per ADR-0018: persisted standalone preferences, onboarding sentinel handling, user-facing standalone docs, and contract tests for standalone preferences, onboarding, and docs discoverability.
- **2026-05-22** - Documented added unit regression coverage for the theme API model/router contracts so the shared theme settings surface stays exercised without broadening the implementation scope of the underlying runtime code.
- **2026-05-23** - Hardened WebSocket error handling so unexpected chat/simulation failures log full tracebacks server-side while returning generic client-safe error payloads.
- **2026-05-21** - Added C3D viewer animation export through the canonical body-target video pipeline and stabilized self-hosted CI SciPy pinning for the core and shared-contract lanes.
- **2026-05-21** - Preserved integer-safe quaternion normalization in the C3D Simscape preview path while keeping the optimized `einsum`-based norm computation.
- **2026-05-21** - Optimized `signal_toolkit` fitting R-squared and RMSE hot paths to reuse `np.vdot`-based sum-of-squares accumulators without temporary square arrays.

- **2026-05-30** - Optimized 3D vector magnitude calculations across physics and validation models by replacing `np.linalg.norm` with `math.sqrt(np.dot(v, v))` to eliminate array allocation overhead on the hot path.

### System Context

UpstreamDrift sits at the center of a biomechanical simulation ecosystem. It depends on five external physics engines as pluggable backends and exposes its functionality through three primary interfaces: a professional PyQt6 GUI for interactive simulation, a FastAPI REST API for programmatic access, and a Tauri desktop application for cross-platform deployment. The system integrates with motion capture systems (via MediaPipe and custom importers), optimization libraries (SciPy, Sympy), and machine learning frameworks (scikit-learn for RL integration). The Rust core (`rust_core/upstream-physics/`) provides high-performance physics kernels for compute-intensive operations.

### Module Map

- **2026-06-18:** Optimized `src/deployment/digital_twin/twin.py` to use `math.sqrt(np.dot())` and `math.hypot()` instead of `np.linalg.norm()` for scalar inputs and small vectors.

The operational companion to this map (startup phases, tab/sidekick wiring,
and the tracked implementation-gap inventory) lives in
[`docs/architecture/PROJECT_MAP.md`](docs/architecture/PROJECT_MAP.md) §16.

```
UpstreamDrift/
├── launch_upstream_drift.py        # Canonical entry point (web/classic/api-only/engine)
├── launch_golf_suite.py            # Legacy alias entry point (console script target; #7215)
├── src/
│   ├── engines/
│   │   ├── physics_engines/        # Engine adapters (package directories)
│   │   │   ├── mujoco/             # MuJoCo backend (core)
│   │   │   ├── drake/              # Drake backend (extended)
│   │   │   ├── pinocchio/          # Pinocchio backend (extended)
│   │   │   ├── jaxsim/             # JaxSim backend (beta)
│   │   │   ├── opensim/            # OpenSim backend (experimental)
│   │   │   ├── myosuite/           # MyoSuite backend (experimental)
│   │   │   ├── pendulum/           # Simplified educational models
│   │   │   └── putting_green/      # Putting green simulation
│   │   ├── pendulum_models/        # Educational pendulum models
│   │   └── Simscape_Multibody_Models/  # MATLAB models + C3D viewer app
│   ├── launchers/                  # PyQt6 launcher (50+ modules)
│   │   ├── upstream_drift_launcher.py  # Main window (size split tracked: #7217)
│   │   ├── embedded_host.py        # Tab/dock host: pop-out, backgrounding
│   │   ├── embedded_tool_bootstrap.py  # Embeddable-adapter registration
│   │   ├── sidekick_host_port.py   # Sidekick agent ↔ tabs bridge (subtab port)
│   │   └── {mujoco,drake,pinocchio,jaxsim}_dashboard.py, dialogs, theme, …
│   ├── api/                        # FastAPI backend
│   │   ├── local_server.py         # Server entry (web UI host)
│   │   ├── routes/                 # 30+ endpoint modules
│   │   ├── services/               # Simulation/chat/analysis services
│   │   └── auth/, middleware/, models/, utils/
│   ├── config/                     # Launcher manifest + models.yaml loaders
│   ├── tools/                      # Embeddable tool tabs (model_explorer,
│   │                               # ball_flight_gui, putting_green_gui,
│   │                               # swing_flight_pipeline, pose_studio,
│   │                               # launch_monitor_analytics,
│   │                               # video_analyzer, sidekick, …) plus
│   │                               # headless analysis CLIs (drift_control,
│   │                               # contraction)
│   └── shared/python/              # Cross-cutting libraries; highlights:
│       ├── engine_core/            # EngineManager/Registry/probes/capabilities
│       ├── ground_model/            # Fail-closed consumer of Tools ground v1
│       ├── launcher_embed/         # EmbeddableTool contract + registry (ADR-0013)
│       ├── physics/                # Ball flight models, impact, swing→flight pipeline
│       ├── putting_dynamics/       # Surface-aware putt collision and roll physics
│       ├── launch_monitor/         # Canonical shot import, treatment, and analytics
│       ├── motion_pipeline/        # Mocap ingestion (C3D/TRC/BVH), IK backends
│       ├── model_generation/       # URDF/MJCF parsing, Frankenstein editor (VENDORED)
│       ├── sidekick/               # Shared tools library + agent layer (VENDORED)
│       ├── humanoid_character_builder/  # Parametric humanoid URDF generation
│       └── pose_interchange/, realtime/, simulation_backends/, config/, …
├── rust_core/                      # Maturin crates
│   ├── upstream-physics/           # Ball flight, aero, contact, RK4 kernels
│   ├── upstream-mocap-io/          # C3D/TRC/BVH parsers (PyO3)
│   ├── upstream-mocap-preproc/, upstream-urdf/, upstream-mesh/,
│   ├── upstream-muscle/, upstream-motion-matching/, upstream-pinocchio-id/,
│   └── upstream-realtime/, upstream-codemap/, ai_backend/
├── ui/                             # React + Tauri launcher (manifest-driven)
├── vendor/ud-tools/                # Vendored Tools repo (canonical for sidekick
│                                   # and model_generation packages)
├── data/                           # Sample data incl. C3D captures (golf TA + CMU)
├── tests/                          # unit/, integration/, launchers/, api/, tools/,
│                                   # heavy_integration/, benchmarks/, …
├── scripts/                        # CI gates + config baselines (scripts/config/)
├── docs/                           # ADRs, architecture (PROJECT_MAP.md), guides
├── pyproject.toml                  # Canonical dependency + console-script source
├── SPEC.md                         # This file
└── README.md
```

### Key Components

| Component                | Location                                                                                                                                            | Purpose                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| MuJoCo Engine Adapter    | `src/engines/physics_engines/mujoco/`                                                                                                               | Primary physics engine integration with full support for contact dynamics and muscle models                                                                                                                                                                                                                                                                                                                                                                                                      |
| Drake Engine Adapter     | `src/engines/physics_engines/drake/`                                                                                                                | Extended Drake support for trajectory optimization and manipulation tasks                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Pinocchio Engine Adapter | `src/engines/physics_engines/pinocchio/`                                                                                                            | Extended Pinocchio support for efficient rigid-body dynamics computation                                                                                                                                                                                                                                                                                                                                                                                                                         |
| OpenSim Engine Adapter   | `src/engines/physics_engines/opensim/`                                                                                                              | Experimental OpenSim integration for clinical biomechanics workflows                                                                                                                                                                                                                                                                                                                                                                                                                             |
| MyoSuite Engine Adapter  | `src/engines/physics_engines/myosuite/`                                                                                                             | Experimental MyoSuite integration for detailed muscle physiology simulation                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Pendulum Models          | `src/engines/physics_engines/pendulum/`                                                                                                             | Educational simplified models for learning and quick prototyping                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| FastAPI Backend          | `src/api/`                                                                                                                                          | REST API exposing simulation, IK/ID, trajectory optimization, and control endpoints                                                                                                                                                                                                                                                                                                                                                                                                              |
| PyQt6 GUI                | `src/launchers/upstream_drift_launcher.py`                                                                                                          | Professional interactive GUI with real-time 3D visualization                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Sidekick (AI assistant)  | PyQt: `src/shared/python/ai/gui/assistant_panel.py` · React: `ui/src/components/ui/ChatPanel.tsx` · Adapter: `src/tools/sidekick/_embed_adapter.py` | In-app AI chat surface with streaming, RAG, session history, and agentic tool dispatch. Design tokens: `src/shared/python/theme/sidekick_tokens.py`. See `docs/sidekick/README.md`.                                                                                                                                                                                                                                                                                                              |
| Tauri Desktop App        | `ui/`                                                                                                                                               | Cross-platform desktop application wrapper (Windows, macOS, Linux)                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Rust Physics Kernels     | `rust_core/upstream-physics/`                                                                                                                       | High-performance compiled physics routines for critical paths, including initial flexible shaft FEM element primitives                                                                                                                                                                                                                                                                                                                                                                           |
| Configuration Manager    | `src/config/`                                                                                                                                       | Centralized configuration loading, validation, and environment management                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Analysis Tool CLIs       | `src/tools/drift_control/`, `src/tools/contraction/`                                                                                                | Headless AffineDrift-compatible drift/control, contraction, and Floquet analysis tools                                                                                                                                                                                                                                                                                                                                                                                                           |
| Launch Monitor Analytics | `src/tools/launch_monitor_analytics/`, `src/tools/launch_monitor_model/`, `src/api/services/launch_monitor_dataset_jobs.py`                         | PyQt6, FastAPI, and headless vendor-neutral analysis; contract v2 adds traceable arbitrary-field analysis, source-backed SG verifies benchmark provenance, immutable aggregate-only dataset jobs analyze hash-pinned private authorities without transferring rows or client paths, canonical player covariation separates pooled/within/between effects with fixed/random population synthesis, and attested longitudinal analysis aggregates by session before descriptive clustered inference |
| Tools Ground Consumer    | `src/shared/python/ground_model/`                                                                                                                   | Headless exact-schema gateway to Tools flight-to-ground v1 records and reference execution; UI and final dependency pins remain tracked                                                                                                                                                                                                                                                                                                                                                          |
| Putting Dynamics         | `src/shared/python/putting_dynamics/`                                                                                                               | Headless heterogeneous-green, collision, loft, hosel-wrench, skid/roll/rest, and hole-capture physics for #8345                                                                                                                                                                                                                                                                                                                                                                                  |
| 3D Putting UI            | `src/api/routes/putting_green.py`, `ui/src/pages/PuttingGreen.tsx`, `ui/src/components/visualization/PuttingScene3D.tsx`                            | Generated-contract R3F playback of the canonical putting model with collision, spin, hosel, surface, camera, and video controls for #8345 P1                                                                                                                                                                                                                                                                                                                                                     |
| BunkerShot3D Metrics     | `src/bunkershot3d/metrics/`                                                                                                                         | Designer-facing metrics for bunker shot analysis: trajectory (dig/skid, depth trace), energy partition (club KE, sand/ball transfer), force/deceleration, head twist (shaft/CG moments), and forgiveness sensitivity gradients. Computed from HDF5 result artifacts for tier-agnostic (F0–F3) analysis per #8614.                                                                                                                                                                                |
| Shared Utilities         | `src/shared/`                                                                                                                                       | Cross-engine validators, helpers, and exception definitions                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Workspace Metadata       | `src/shared/python/workspace/`                                                                                                                      | Project/session/dataset metadata store and CC-4 HDF5 result browser view models                                                                                                                                                                                                                                                                                                                                                                                                                  |
| URDF Models              | `shared/models/`                                                                                                                                    | Canonical model definitions (URDF format) for golf swings, human body, pendulums                                                                                                                                                                                                                                                                                                                                                                                                                 |

### Engine Tier Policy

| Tier         | Examples                | Stability bar                                            | Deps installed by default | Vulnerability SLA |
| ------------ | ----------------------- | -------------------------------------------------------- | ------------------------- | ----------------- |
| core         | MuJoCo, FastAPI, shared | Must pass on every PR; semver-stable public API; no skip | yes                       | High/Critical: 7d |
| extended     | Drake, Pinocchio        | Must pass nightly; semver-stable in major versions       | only with extra           | High: 30d         |
| experimental | OpenSim, MyoSuite       | Best-effort; may be skipped; API may break               | only with extra; warning  | Best effort       |
| archived     | (none today)            | Read-only; not built; not tested                         | no                        | n/a               |

Engine tier metadata is declared in each in-scope engine package with
`_tier.py` and enforced by `scripts/check_engine_tiers.py`.

## 5. Desired Functionality

### Core Features

| #   | Feature                                     | Status | Description                                                                                                                                                                                                                                                                                                                    |
| --- | ------------------------------------------- | ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| F1  | MuJoCo engine integration                   | ✅     | Full support for MuJoCo 3.3.0+ with contact dynamics, muscle actuators, sensor simulation, and pose-conditioned motion-matching target synthesis                                                                                                                                                                               |
| F2  | Drake engine integration                    | ✅     | Extended Drake support for trajectory optimization, manipulation, and planning problems                                                                                                                                                                                                                                        |
| F3  | Pinocchio engine integration                | ✅     | Extended Pinocchio support for efficient rigid-body dynamics and jacobian computation                                                                                                                                                                                                                                          |
| F4  | OpenSim engine integration                  | 🔄     | Experimental OpenSim integration for clinical biomechanics and musculoskeletal analysis                                                                                                                                                                                                                                        |
| F5  | MyoSuite engine integration                 | 🔄     | Experimental MyoSuite integration for detailed muscle physiology and motor control                                                                                                                                                                                                                                             |
| F6  | Cross-engine validation and reports         | ✅     | Automated cross-validation plus user-facing comparison reports across selected engines with tolerance thresholds, provenance, and divergence annotations                                                                                                                                                                       |
| F7  | FastAPI REST API                            | ✅     | Programmatic access to simulation, IK/ID, trajectory optimization, and control endpoints                                                                                                                                                                                                                                       |
| F8  | PyQt6 professional GUI                      | ✅     | Interactive desktop GUI with real-time 3D rendering, parameter adjustment, and result export                                                                                                                                                                                                                                   |
| F9  | Tauri desktop application                   | 🔄     | Cross-platform desktop app bundling the GUI and API with native OS integration                                                                                                                                                                                                                                                 |
| F10 | MATLAB/Simulink integration                 | ✅     | Export models to MATLAB format and integrate with Simulink via MEX interface                                                                                                                                                                                                                                                   |
| F11 | Trajectory optimization                     | ✅     | SciPy-based trajectory optimization with constraint support and custom cost functions                                                                                                                                                                                                                                          |
| F12 | Muscle dynamics analysis                    | ✅     | IK, ID, and muscle dynamics computation with Hill-type and Millard muscle models                                                                                                                                                                                                                                               |
| F13 | Motion capture integration                  | 🔄     | Import and track motion capture data (C3D, BVH, TRC formats) and compare with simulation                                                                                                                                                                                                                                       |
| F14 | Reinforcement learning integration          | 🔄     | Gym-compatible interface for RL-based controller learning and policy optimization                                                                                                                                                                                                                                              |
| F15 | Sidekick AI assistant                       | 🔄     | In-app and standalone AI assistant surface (PyQt + React/Tauri + `sidekick.standalone.*`) with streaming, RAG, session history, persisted standalone preferences, onboarding, and agentic tool dispatch. See `docs/sidekick/README.md` and ADR-0018.                                                                           |
| F16 | Model-training controller                   | 🔄     | In-launcher training dashboard (PR3) with scheduler, dataset library, resource monitor, engine-compat gate, and ML/RL-aware stats. Backend contracts + scheduler land in `src/shared/python/training/` (PRs 1–2); GUI tab, tab-backgrounding refactor, and CVAE wiring in PRs 3–5.                                             |
| F17 | Tools ground-model integration              | 🔄     | Headless v1 consumer gateway validates the canonical Tools façade and degrades safely when absent; exact dependency pins, FastAPI, PyQt, React, parity, and protected release remain open under Tools #4276.                                                                                                                   |
| F18 | Source-backed strokes gained                | ✅     | Canonical Python and FastAPI contracts score complete course-state transitions against a versioned, hash-verified expected-strokes source; provenance, backing values, exclusions, uncertainty, and identity trust remain explicit, while outcome proxies cannot claim SG.                                                     |
| F19 | Immutable launch-monitor dataset jobs       | ✅     | Authenticated, aggregate-only FastAPI jobs bind an administrator-authorized private authority to exact repository/commit/manifest/content/count identity; fixed allowlisted operations, disclosure floors, bounded pages, structured unavailable states, and deterministic worker shutdown prevent inline row or path leakage. |
| F20 | Player covariation and population synthesis | ✅     | A versioned evidence-bearing contract separates pooled, within-player, between-player, and per-player associations; fixed/random Fisher-z synthesis reports heterogeneity, exclusions, unavailable states, explicit units, trusted player identity, vendor/model provenance, and source-linked backing rows.                   |

### API / Interface Contract

**REST API Endpoints (FastAPI)**:

- `GET /health` — Health check
- `POST /simulate` — Run single simulation with specified engine and parameters
- `POST /cross-validate` — Run multi-engine cross-validation and return results
- `POST /ik` — Solve inverse kinematics given target pose
- `POST /id` — Solve inverse dynamics given trajectory
- `POST /trajectory-optimize` — Optimize trajectory subject to constraints
- `GET /engines` — List available physics engines and their status
- `POST /export` — Export simulation model to URDF, MATLAB, or other formats
- `POST /api/v1/motion-pipeline/run` — Run motion-pipeline preprocessing, scaling, IK, and motion-matching for uploaded capture files
- `GET /tools/launch-monitor-analytics/contracts/strokes-gained/v1` — Publish the canonical source-backed SG result schema
- `POST /tools/launch-monitor-analytics/v2/strokes-gained` — Score explicit start/finish states against a supplied, source-verified expected-strokes baseline
- `POST /tools/launch-monitor-analytics/v2/outcome-proxy` — Compute target-relative radial error under a contract that forbids an SG claim
- `GET /tools/launch-monitor-analytics/contracts/dataset-jobs/v1` — Publish the immutable aggregate-job request schema
- `POST /tools/launch-monitor-analytics/v2/dataset-jobs` — Queue an authenticated aggregate job against an exact server-authorized dataset reference
- `GET /tools/launch-monitor-analytics/v2/dataset-jobs/{job_id}` — Return data-free job status and structured unavailable reasons
- `GET /tools/launch-monitor-analytics/v2/dataset-jobs/{job_id}/results` — Page bounded aggregate/source-provenance results without observations or private paths
- `GET /tools/launch-monitor-analytics/contracts/player-covariation/v1` — Publish the canonical selected-pair and exploratory-scan result schema
- `POST /tools/launch-monitor-analytics/v2/player-covariation` — Compare pooled, within-player, between-player, per-player, and population effects for an explicitly identified player variable pair
- `POST /tools/launch-monitor-analytics/v2/player-covariation/scan` — Rank a bounded exploratory variable-pair set with structured unavailable states and multiplicity warnings

**API Production-Readiness Contracts**:

- Background task state is process-local and owned by the FastAPI application
  lifespan. Each app lifecycle creates its own `TaskManager`; shutdown marks the
  manager closed, clears retained task records, and subsequent task operations
  fail with a closed-state error instead of silently accepting writes.
- Motion-pipeline request normalization preserves Pydantic/native boolean
  coercion for preprocessing step `enabled` flags so form/JSON values such as
  `"false"` remain disabled instead of being forced truthy during
  `PipelineRequest -> PipelineConfig` conversion.
- Simulation WebSocket routes preserve traceback-bearing server logs for
  unexpected runtime failures while returning sanitized generic client errors so
  backend exception details are not exposed over the socket.
- `TaskManager` entries expire after the configured TTL and enforce the
  configured maximum task count. Reads and existence checks refresh the task's
  retention timestamp so actively polled async jobs are not evicted while a
  client is still observing them.
- Async video analysis queues request handling quickly, then runs the blocking
  video pose pipeline off the event loop. Temporary uploaded video files are
  deleted after completion or failure; cleanup failures are logged as warnings
  and do not mask the task result.
- Data Explorer imported datasets are kept in a bounded in-memory LRU cache.
  Importing a duplicate filename returns a conflict instead of replacing the
  existing dataset. Disk-backed dataset lookup rejects ambiguous duplicate
  filenames with a conflict response so callers do not receive an arbitrary
  match.
- `src/shared/python/realtime/ws_pubsub.py` resolves its default backend lazily.
  Constructing `WSPubSub` no longer imports or probes optional realtime runtime
  dependencies until `start()`, `publish()`, or `subscribe()` is invoked, while
  explicit `backend=` overrides and the python HTTP publish fallback remain
  supported.
- Chat and simulation WebSocket routes treat unexpected internal exceptions as
  server-only detail: they log full tracebacks for operator diagnosis and send
  generic client-safe error payloads instead of echoing raw exception strings.

**GUI Interface (PyQt6)**:

- The classic launcher entry point reuses an active `QApplication` and creates
  one only when the process has none; it must never construct a second Qt
  application object in an embedded or test-hosted process.
- Model loader and parameter editor
- Real-time 3D simulation viewer with playback controls
- Cross-engine comparison visualizer
- IK/ID solver interface with result tables
- Trajectory optimization GUI with constraint editor
- Data export and report generation

**CLI Interface**:

- `upstream-drift` launches the web UI (console script → `launch_upstream_drift:parse_arguments`/`route_launch`).
- `upstream-drift --classic` launches the classic PyQt6 desktop launcher instead of the web UI.
- `upstream-drift --api-only [--port 8000]` starts the FastAPI server without any UI.
- `upstream-drift --engine mujoco [--no-browser]` launches a specific engine directly; `--engine` choices come from `EngineType`.
- `python -m sidekick` launches the standalone Sidekick GUI scaffold with the `gui` subcommand and `chat-first` profile as the default path.
- `python -m sidekick gui --profile calc-first --theme solarized --data-dir ./workspace` keeps GUI imports deferred until launch while resolving the standalone data directory before window creation.
- `python -m sidekick run --calculator unit-converter --inputs ./inputs.json --output ./result.json` validates the headless calculator invocation contract up front; execution remains reserved for follow-up issue `#5982`.
- The standalone Sidekick CLI suggests the nearest valid flag or subcommand on parse errors to keep local launches and future automation entrypoints discoverable.

**Desktop App (Tauri)**:

- Native window management and file dialogs
- System menu integration
- Automated updates and crash reporting

## 6. Data & Configuration

### Input Data

| Input                     | Format                         | Source                                             | Schema                                                                                       |
| ------------------------- | ------------------------------ | -------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| Biomechanical Models      | URDF                           | `shared/models/`                                   | URDF 1.0 standard with custom muscle actuator extensions                                     |
| Motion Capture Data       | C3D, BVH, TRC                  | External mocap systems or files                    | Standard formats with marker sets and frame data                                             |
| Launch Monitor Sessions   | CSV, TSV, TXT, XLS, XLSX, JSON | Common launch-monitor exports or user-mapped files | Canonical shot schema with source columns, unit/status metadata, and import manifest         |
| Expected-Strokes Baseline | JSON                           | Declared HTTP(S) source with license and SHA-256   | Versioned lie/context/target/distance states with unique points and optional standard errors |
| Optimization Constraints  | JSON                           | User input or configuration                        | Custom constraint schema in `src/config/`                                                    |
| Control Parameters        | YAML/JSON                      | Configuration files or API                         | Engine-specific parameter maps validated against schemas                                     |

### Output Data

| Output                   | Format                  | Destination                 | Description                                                                                                                                                           |
| ------------------------ | ----------------------- | --------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Simulation Trajectories  | JSON/HDF5               | API response or file export | Joint angles, muscle activations, forces over time                                                                                                                    |
| Cross-Validation Reports | JSON/PDF                | File export or API          | Engine comparison metrics, error margins, validation status                                                                                                           |
| IK/ID Solutions          | JSON/MATLAB             | API response or file        | Joint angles (IK) and joint torques (ID) with confidence metrics                                                                                                      |
| Optimized Trajectories   | URDF/MATLAB             | File export                 | Trajectory-optimized model definitions with optimal control inputs                                                                                                    |
| Visualization Data       | JSON (Three.js format)  | GUI or web client           | 3D geometry, animation keyframes, and rendering parameters                                                                                                            |
| Launch Monitor Analytics | CSV/JSON/project bundle | GUI, API, or file export    | Treated observations, provenance manifests, association/model results, dispersion, trends, source-backed SG with backing benchmark values, and non-SG outcome proxies |

### Configuration

Configuration is managed through:

- **Environment Variables**: read through `src/shared/python/config/environment.py` and re-exported by `src/shared/python/config/settings.py`, which is the canonical configuration reference. Key variables: `GOLF_API_HOST` / `GOLF_API_PORT`, `GOLF_API_SECRET_KEY`, `GOLF_ADMIN_PASSWORD`, `GOLF_AUTH_DISABLED`, `DATABASE_URL`, `ENVIRONMENT`, `HEADLESS`, `LOG_LEVEL`. `.env.example` documents the deployment-facing set (`API_HOST`, `API_PORT`, …).
- **YAML Config Files**: `src/config/interim_config.yaml` holds the declared defaults for CORS origins, trusted hosts, rate limits, quota tiers, simulation engine order, and video analysis. It documents intent and is not auto-loaded — callers that need its values load it explicitly.
- **API Request Parameters**: Engine selection, model path, solver options passed as JSON
- **Launcher Manifest**: `src/config/launcher_manifest.json` declares discoverable and hidden launcher surfaces, including shared Tools-hosted video/data utilities exposed to UpstreamDrift.
- **Theme API Settings**: `src/api/routes/theme.py` and `ui/src/api/themeClient.ts` expose launcher theme metadata to the desktop/web UI without duplicating theme lists in the frontend.
- **Web Settings**: `src/api/routes/settings.py` persists the validated web preferences document (`WebSettings`: appearance, notifications, simulation defaults) to `~/.upstreamdrift/web_settings.json` (override: `UPSTREAMDRIFT_WEB_SETTINGS_PATH`); `ui/src/pages/Settings.tsx` + `ui/src/api/settingsClient.ts` consume it with localStorage as cache only (#7457).

Excerpt from `src/config/interim_config.yaml`:

```yaml
# Server Configuration
server:
  # Use 127.0.0.1 (localhost) by default for security
  # Set to 0.0.0.0 in Docker or when external access is explicitly needed
  host: "127.0.0.1"
  port: 8000
  reload: true # Auto-reload on code changes (development)
  log_level: "info"

# Database Configuration
database:
  url: "sqlite:///./golf_modeling_suite.db"
  echo: false # Set to true for SQL debugging
  pool_size: 5
  max_overflow: 10
```

## 7. Testing Specification

### Testing Strategy

UpstreamDrift employs a comprehensive test pyramid with multiple specialized categories:

- **Unit Tests**: Test individual engine adapters, utilities, and validators in isolation
- **Integration Tests**: Test workflows combining multiple modules (e.g., load model → simulate → export)
- **Acceptance Tests**: End-to-end scenarios (e.g., full golf swing simulation with visualization)
- **Cross-Engine Tests**: Validate physics consistency across multiple engines with tolerance thresholds
- **Physics Validation Tests**: Verify results against known ground truth (analytical solutions, published benchmarks)
- **Golf Ball-Flight Source Contracts**: Validate documented aerodynamic, impact, and atmosphere assumptions against `docs/physics/GOLF_BALL_FLIGHT_IMPACT_SOURCE_MAP.md`
- **Launch-Monitor Scoring Contracts**: Verify baseline hashing and provenance,
  exact-stratum interpolation, fail-closed extrapolation, identity-safe grouping,
  uncertainty availability, API schemas, and the prohibition on relabeling an
  outcome proxy as strokes gained.
- **Dependency Source Contracts**: Validate generated dependency artifacts against `pyproject.toml` and fail CI when lockfiles or `environment.yml` drift
- **Documentation Governance Contracts**: Validate the canonical `docs/index.md` directory catalog, rendered documentation hub link, Markdown/Quarto size budget, and significant-word title capitalization for changed Markdown, Quarto, LaTeX, Word, and PDF documents.
- **Benchmark Tests**: Performance regression detection and optimization validation
- **Property-Based Tests**: Hypothesis-driven fuzzing for robustness

### Test Organization

| Category                    | Location                                                    | Framework           | Markers                                          |
| --------------------------- | ----------------------------------------------------------- | ------------------- | ------------------------------------------------ |
| Unit                        | `tests/unit/`                                               | pytest              | `@pytest.mark.unit`                              |
| Integration                 | `tests/integration/`                                        | pytest              | `@pytest.mark.integration`                       |
| Acceptance                  | `tests/acceptance/`                                         | pytest              | selected by path (no dedicated marker)           |
| Cross-Engine                | `tests/cross_engine/`                                       | pytest              | `@pytest.mark.gate` + `requires_<engine>`        |
| Physics Validation          | `tests/analytical/`, `tests/integration/conservation_laws/` | pytest              | `@pytest.mark.unit` / `@pytest.mark.integration` |
| Golf Source Contracts       | `tests/unit/shared_python/`                                 | pytest              | source-map contract tests                        |
| Launch-Monitor Scoring      | `tests/unit/launch_monitor/`, `tests/api/`                  | pytest              | source-backed SG domain and API contract tests   |
| Dependency Source Contracts | `tests/unit/scripts/`                                       | pytest              | generated dependency contract tests              |
| Benchmarks                  | `tests/benchmarks/`                                         | pytest-benchmark    | `@pytest.mark.benchmark`                         |
| Property-Based              | `tests/unit/`                                               | hypothesis + pytest | `@hypothesis.given` (no dedicated marker)        |

Issue #3841 moved stable flat tests and the launcher `src/**/tests` package into
topic directories under `tests/`, documented the fixture scopes in
`tests/README.md`, and added `scripts/check_test_layout.py` as the blocking CI
guard against new flat test files, new in-tree `src/**/tests` directories, and
overlapping fixture names in nested conftests.

### Coverage Requirements

| Scope                   | Minimum | Current          | Enforced By                                 |
| ----------------------- | ------- | ---------------- | ------------------------------------------- |
| Overall                 | 75%     | CI baseline      | `pyproject.toml` and `ci-standard.yml`      |
| API routes              | 30%     | Ratchet baseline | `scripts/config/mypy_exclusion_budget.json` |
| Data I/O                | 30%     | Ratchet baseline | `scripts/config/mypy_exclusion_budget.json` |
| Execution/checkpointing | 30%     | Ratchet baseline | `scripts/config/mypy_exclusion_budget.json` |
| Deployment              | 30%     | Ratchet baseline | `scripts/config/mypy_exclusion_budget.json` |
| Optimization            | 30%     | Ratchet baseline | `scripts/config/mypy_exclusion_budget.json` |
| Engine adapters         | 30%     | Ratchet baseline | `scripts/config/mypy_exclusion_budget.json` |

### Required Test Scenarios

- [ ] Unit creation with valid URDF returns expected topology (chain, mass distribution)
- [ ] MuJoCo engine simulation produces reasonable trajectories with gravity effects
- [ ] Cross-engine validation identifies discrepancies >5% between engines
- [ ] IK solver converges within 10 iterations for standard human poses
- [ ] ID computation returns physically plausible torques (within 2-sigma of analytical)
- [ ] Ball-flight atmosphere utilities reject non-finite or out-of-troposphere altitudes and stay traceable to documented golf source contracts
- [ ] Source-backed SG rejects unverifiable baselines, incomplete course states, extrapolation, and untrusted grouped identity while preserving row-level backing evidence
- [ ] Outcome-proxy responses remain explicitly non-SG in both domain and OpenAPI contracts
- [ ] FastAPI endpoints return 200 for valid requests and 400 for invalid schema
- [ ] GUI loads model and renders 3D visualization without crashing
- [ ] Trajectory optimization improves cost function by >20% over initial guess
- [ ] Muscle dynamics simulation produces realistic activation patterns
- [ ] Cross-platform build (Windows, macOS, Linux) produces functional binaries

## 8. Quality Standards

### Code Quality Tools

| Tool       | Version | Purpose                | Blocking? |
| ---------- | ------- | ---------------------- | --------- |
| ruff       | latest  | Linting and formatting | Yes       |
| mypy       | 1.7+    | Static type checking   | Yes       |
| pytest     | 7.0+    | Testing framework      | Yes       |
| pytest-cov | 4.0+    | Coverage measurement   | Yes       |
| bandit     | 1.7+    | Security scanning      | Yes       |
| hypothesis | 6.0+    | Property-based testing | No        |

### Design Principles

- **TDD**: Unit tests written before implementation; the current global coverage floor is 75%, with per-package production ratchets tracked toward higher thresholds (85% for API routes/engine adapters, 70% for shared utilities).
- **Design by Contract (DbC)**: Explicit preconditions and postconditions in engine adapters
- **DRY**: Cross-engine utilities in `src/shared/` prevent code duplication
- **Orthogonality**: Engines are loosely coupled; each can be used independently
- **Explicit is Better**: Function signatures include type hints; no magic string parameters

### Custom Quality Gates (CI)

Beyond standard tools, CI enforces custom checks:

- **Dependency Direction**: No reverse dependencies (leaf → branch → root)
- **SAST Delta Scan**: Pull requests run Semgrep against changed supported
  source/application files and Bandit against changed supported Python
  source/application files, and Trivy against changed supported
  dependency/container/config files while non-PR CI retains the full repository
  scans, keeping new code blocking without letting existing repository baseline
  findings block unrelated PRs.
- **Alembic PostgreSQL Round Trip**: PostgreSQL migration round-trip CI has a
  finite job budget, an explicit SQL readiness probe, isolated pytest plugin
  loading, and verbose duration output so migration hangs produce actionable
  diagnostics instead of opaque cancellation or unrelated desktop-display plugin
  failures.
- **Core Test Relevance Filter**: Pull requests with no Python source, test,
  project metadata, or dependency-file changes skip the expensive Python test
  matrix after checkout so workflow-only and documentation-only CI fixes remain
  finite on constrained self-hosted runners.
- **Suite Marker Ratchet**: `scripts/ci/check_suite_marker_ratchet.py` scans
  pytest source files for tests without recognized suite markers and compares
  them to `scripts/config/suite_marker_baseline.json`. Existing unmarked tests
  may be paid down, but net-new unmarked tests fail CI Standard; the runtime
  collection hook in `tests/conftest.py` can report the same debt or enforce it
  with `UD_ENFORCE_SUITE_MARKERS=1`.
- **File Size Budget**: No module exceeds 500 lines; classes capped at 200
  LOC; oversized grandfathered files must have tracked baseline entries in
  `scripts/config/file_size_budget.json` or the CI gate fails.
- **Module Size Budget**: Python modules under `src/` are capped at 1,500
  lines by `scripts/check_module_size_budget.py`; oversized legacy modules
  require owned, expiring exceptions in
  `scripts/config/module_size_budget_baseline.json`, currently capped at 10
  active exceptions.
- **Architecture Budget**: Changed production Python files are capped at 100
  lines per function and 8 effective parameters per callable by
  `scripts/ci/check_architecture_budget.py`. The gate ignores test/vendor
  paths, excludes receiver parameters (`self`/`cls`) from method counts, and
  requires owned, linked exceptions in
  `scripts/config/architecture_budget.json`.
- **Law of Demeter Ratchet**: `scripts/ci/check_lod.py` scans production
  `src/` Python files and blocks new deep application object chains beyond the
  checked-in `scripts/ci/lod_baseline.txt` path/chain counts while preserving
  documented library API allowances for Qt, numpy, pandas, matplotlib, scipy,
  and engine namespace access.
- **Agent Docs Consistency**: `scripts/check_agent_docs_consistency.py`
  validates literal repo-relative paths documented in agent guidance while
  treating glob/brace references such as `scripts/**` and
  `src/shared/python/codemap/{cli,watcher,mcp_server}.py` as patterns, not
  files that must exist.
- **Root Clutter**: `scripts/check_root_clutter.py` blocks non-allowlisted
  repository-root files; substantive launcher entry points such as
  `launch_golf_suite.py` and `launch_upstream_drift.py` are explicitly
  allowlisted until promoted into packaged scripts.
- **Documentation Catalog and Size Budget**: Every top-level `docs/` directory is listed in `docs/index.md`; oversized Markdown/Quarto docs require owned, expiring exceptions.
- **Import Depth**: Maximum 4 import levels to prevent circular dependencies
- **Physics Fitness**: Cross-engine validation must pass with <5% tolerance
- **Security Audit Isolation**: `pip-audit` runs with `scripts/config/pip_audit_waivers.json` and `scripts/ci/check_pip_audit_waivers.py` so waivers require issue tracking, expiry, and current pip-audit findings before ignore flags are emitted
- **Blocking SAST and Secret Scans**: `ci-standard.yml` runs blocking Bandit, Semgrep, pip-audit, and Trivy filesystem scans for pull requests and pushes
- **Error-Handling Ratchet**: `scripts/ci/check_error_handling_ratchet.py` blocks increases in grandfathered broad catches, unused `noqa` debt, raw `subprocess.Popen(...)`, and `asyncio.gather(...)` calls that omit `return_exceptions=`, including multiline gather calls whose arguments span multiple lines.
- **Type and Coverage Ratchets**: `scripts/check_mypy_exclusion_budget.py` blocks unowned mypy exclusions, non-monotonic exclusion schedules, and missing production package coverage-ratchet metadata. Pull requests and ordinary pushes with a concrete diff base run baseline mypy only on changed `src/` Python files so legacy type drift does not block unrelated work; scheduled/manual full-src mypy still runs through `scripts/ci/run_full_mypy_baseline.py`, which compares `mypy src --config-file pyproject.toml` against `scripts/config/full_src_mypy_baseline.json` and fails on new or stale type diagnostics during explicit full-audit lanes.
- **Docker Size Gates**: The canonical runtime and every modular profile must
  remain within the explicit budget registered for that image. Modular workflow
  budgets must match `docker/profiles.yaml`; slim is currently 900 MB and
  standard is 2200 MB after the governed core runtime added pandas-backed API
  routes.
- **Unit-Gate Quarantine Ratchet**: `scripts/ci/check_unit_gate_quarantine.py` requires every ledgered node ID to resolve to exactly one owned, executable failure cluster. Pull requests compare the current node-ID set with the fetched base branch and reject additions or replacements while allowing removals; duplicate, unassigned, ambiguous, or malformed entries fail closed. The checker can list or run one cluster in bounded batches without changing the Green-Suite-only skip boundary.

### CI/CD Pipeline

| Workflow                       | Trigger                                | Purpose                                                                               | Blocking?          |
| ------------------------------ | -------------------------------------- | ------------------------------------------------------------------------------------- | ------------------ |
| `ci-standard.yml`              | Push/PR (no PR path filter)            | Lint, type check, unit/integration tests, workflow inventory, blocking security scans | Yes                |
| `quality-gate.yml`             | PR/manual dispatch                     | Blocking repo-wide Law-of-Demeter ratchet for production `src/` Python code           | Yes                |
| `docs-ci.yml`                  | PR touching docs/markdown              | Docs governance for docs-only PRs                                                     | No (not required)  |
| `heavy-tests-opt-in.yml`       | Manual dispatch or `/heavy-test` label | Cross-engine and physics validation (long-running)                                    | No (opt-in)        |
| `nightly-cross-validation.yml` | Daily 2:00 UTC                         | Full multi-engine validation suite against all model variations                       | No (informational) |
| `tauri-build.yml`              | Tag release                            | Build desktop apps for Windows/macOS/Linux                                            | Yes (for releases) |
| `vendor-freshness.yml`         | Weekly                                 | Check for stale dependencies and security updates                                     | No (warning-only)  |
| `docker-size-gates.yml`        | Push                                   | Enforce the canonical runtime and per-profile image budgets                           | Yes                |

### Required Status Checks

Branch protection matches required checks by **context name**, so a check name is
a repository-level contract: any job carrying a required name publishes under that
context, and protection is satisfied by whichever job reported. Two rules follow.

**One publisher per required name.** Exactly one job may be named `quality-gate` —
the `ci-standard.yml` aggregate. Three jobs previously shared the name
(`ci-standard.yml`, `quality-gate.yml`, `docs-ci.yml`), which allowed a merge while
the aggregate was failing. `tests/ci/test_ci_infrastructure.py` enforces uniqueness.

**A required check must report on every PR.** A required context that never reports
blocks the PR indefinitely. A job skipped by a job-level `if:` still publishes a
check run and counts as satisfied, but a workflow skipped by a trigger **path
filter** publishes nothing. Required workflows therefore carry no PR path filter and
skip work per job instead: `ci-standard.yml` classifies the diff in its
`changed-paths` job and gates the substantive jobs on
`needs.changed-paths.outputs.code`, so docs-only PRs skip the suite while
`quality-gate` still reports. The aggregate accepts `skipped` gates only on
docs-only changes, and only once `pick-runner` and `changed-paths` themselves
succeeded — otherwise an infrastructure failure that skips everything would read as
a pass.

| Context             | Published by                | Required | Notes                                                          |
| ------------------- | --------------------------- | -------- | -------------------------------------------------------------- |
| `quality-gate`      | `ci-standard.yml` aggregate | Yes      | Also required org-wide by the `Repository_Protections` ruleset |
| `lod-quality-gate`  | `quality-gate.yml`          | Yes      | No path filter, so it reports on every PR                      |
| `docs-quality-gate` | `docs-ci.yml`               | **No**   | Docs-only trigger; requiring it would block every code-only PR |

Repository-specific required contexts belong on the repo-scoped `Protect Main`
ruleset. The organization ruleset `Repository_Protections` applies to every repo in
the org, so contexts added there must exist in all of them.

## 9. Dependencies

### Runtime Dependencies

| Package                        | Version    | Purpose                                                   |
| ------------------------------ | ---------- | --------------------------------------------------------- |
| numpy                          | 1.20+      | Numerical computation                                     |
| scipy                          | 1.7+       | Scientific algorithms (optimization, linalg)              |
| fastapi                        | 0.95+      | REST API framework                                        |
| uvicorn                        | 0.20+      | ASGI server for FastAPI                                   |
| pydantic                       | 2.0+       | Request/response validation                               |
| mujoco                         | 3.3.0+     | Primary physics engine (required)                         |
| PyQt6                          | 6.0+       | Professional GUI framework                                |
| tauri-py                       | 1.0+       | Tauri bridge for Python backend                           |
| pillow, requests, bokeh, flask | CVE floors | Runtime security constraints validated outside dev extras |

### Optional Runtime Dependencies

| Package      | Version | Purpose                                     |
| ------------ | ------- | ------------------------------------------- |
| drake        | 1.0+    | Drake physics engine integration            |
| pinocchio    | 2.6+    | Pinocchio rigid-body dynamics               |
| myosuite     | 2.0+    | MyoSuite muscle simulation                  |
| opensim      | 4.4+    | OpenSim musculoskeletal models              |
| mediapipe    | 0.9+    | Motion capture integration (pose detection) |
| scikit-learn | 1.0+    | RL policy learning and clustering           |
| sympy        | 1.11+   | Symbolic trajectory optimization            |
| pyarrow      | 14.0+   | Parquet IO for compact swing dataset paths  |

### Development Dependencies

| Package    | Version | Purpose                                                      |
| ---------- | ------- | ------------------------------------------------------------ |
| pytest     | 7.0+    | Testing framework                                            |
| pytest-cov | 4.0+    | Coverage measurement                                         |
| hypothesis | 6.0+    | Property-based testing                                       |
| pip-tools  | 7.4+    | Regenerate Python dependency lockfiles from `pyproject.toml` |
| pyarrow    | 14.0+   | Parquet IO test coverage for compact swing dataset paths     |
| ruff       | latest  | Linting and formatting                                       |
| mypy       | 1.7+    | Type checking                                                |
| bandit     | 1.7+    | Security scanning                                            |
| black      | 23.0+   | Code formatter                                               |

### Fleet Dependencies

| Repo  | Relationship                              | Description                                                                                                                                                 |
| ----- | ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Tools | Vendored Python and pinned Rust authority | `vendor/ud-tools` plus the Cargo `tools-core` revision provide reviewed shared contracts and kernels. Ground-model release pins remain pending Tools #4276. |

## 10. Deployment & Operations

### How to Run

```bash
# Prerequisites
- Python 3.11 or later
- MuJoCo 3.3.0+ with license (community or pro)
- Optional: Drake, Pinocchio, OpenSim binaries on PATH
- For Tauri desktop app: Node.js 16+, Rust toolchain

# Installation
git clone https://github.com/D-sorganization/UpstreamDrift.git
cd UpstreamDrift
python -m pip install -e ".[dev]"  # Include dev dependencies
# For Desktop App: Cargo Install Tauri-Cli

# Running the FastAPI Server
uvicorn src.api.server:app --host 127.0.0.1 --port 8000 --reload
# ...Or, Equivalently, Through the Launcher:
upstream-drift --api-only --port 8000

# Running the PyQt6 GUI
upstream-drift --classic
# ...Or Directly:
python launch_upstream_drift.py --classic

# Running the CLI
upstream-drift --engine mujoco --no-browser
python -m sidekick
python -m sidekick run --calculator unit-converter --inputs ./inputs.json

# Building the Tauri Desktop App
cd ui && npm install && npm run tauri build
# Outputs: UpstreamDrift.exe (Windows), UpstreamDrift.app (macOS), UpstreamDrift.AppImage (Linux)

# Running Tests
pytest tests/unit/ -v
pytest tests/integration/ -v
pytest tests/ --cov=src --cov-fail-under=75
```

### Build Artifacts

| Artifact              | Format         | Destination             |
| --------------------- | -------------- | ----------------------- |
| Python Package        | .whl           | PyPI (on release)       |
| FastAPI Server        | Docker image   | Docker Hub (on release) |
| Desktop App (Windows) | .msi installer | GitHub releases         |
| Desktop App (macOS)   | .dmg bundle    | GitHub releases         |
| Desktop App (Linux)   | .AppImage      | GitHub releases         |
| Documentation         | HTML           | GitHub Pages            |

Canonical production artifacts and supported OS/Python/tier/hardware
combinations are defined in `docs/operations/production-readiness.md`. Release
smoke suites live under `tests/smoke/<artifact>/`; the tag release workflow
blocks Python package publication on the built-wheel smoke matrix.

## 11. Roadmap & Open Issues

### Current Phase

**Active Development**: Core engine integrations complete; expanding experimental OpenSim and MyoSuite support. Tauri desktop app in active development. Motion capture integration and RL control schemes are in-progress.

### Planned Work

| Priority | Item                                        | Issue/PR | Target Date |
| -------- | ------------------------------------------- | -------- | ----------- |
| P0       | Complete OpenSim integration (F4)           | #45      | Q2 2026     |
| P0       | Complete MyoSuite integration (F5)          | #46      | Q2 2026     |
| P1       | Motion capture import and tracking (F13)    | #78      | Q3 2026     |
| P1       | RL controller learning framework (F14)      | #92      | Q3 2026     |
| P1       | Tauri desktop app release (F9)              | #101     | Q2 2026     |
| P2       | Extended MATLAB integration (export/import) | #112     | Q4 2026     |
| P2       | Performance profiling and GPU acceleration  | #130     | Q4 2026     |

### Known Limitations

- OpenSim and MyoSuite integrations are experimental; API may change
- Cross-engine validation only enforces tolerances on kinematic outputs; dynamics comparison still in development
- Motion capture import limited to marker-based systems (no IMU data yet)
- RL integration currently supports basic Gym environments; no hierarchical or multi-agent support
- Tauri app Windows builds require MSVC toolchain (no MinGW support)
- Performance scaling beyond 100-muscle models not yet tested
- Ground-model execution is not yet available from the clean UpstreamDrift
  release: the headless consumer gateway exists, but exact Tools pins and
  FastAPI/PyQt/React surfaces await the protected Tools ground merge (#4276).

## 12. Change Log

Rows are keyed by pull request, not by a serial spec version: `| YYYY-MM-DD | #<pr> | summary |`. Add exactly one row for your own pull request and do not renumber anybody else's; the `Spec Version` field in section 1 is release-derived and is never bumped by an individual pull request. See [Repository_Management#1520](https://github.com/D-sorganization/Repository_Management/issues/1520).

Rows dated up to 2026-10-24 (about 1,800 of them), the per-pull-request sections that had accumulated before section 1 and after this section, and the pre-2026-10-12 change-log table live verbatim in [`docs/spec/CHANGELOG_ARCHIVE.md`](docs/spec/CHANGELOG_ARCHIVE.md) (UpstreamDrift#9415, #13095, #14095). This table is the live log: new rows go here, newest first.

<!-- prettier-ignore-start -->

| Date | PR | Changes |
| --- | --- | --- |
| 2026-11-27 | #15841 | Deliver five historical golfer model bundles and catalog-driven batch previews |
| 2026-11-27 | #15839 | Acquire and document private reference clips for five historical golf legends |
| 2026-11-27 | #15838 | Add a visual-only straw hat to the shared golfer head |
| 2026-11-27 | #15840 | Add source-attributed appearance candidates for five golf legends |
| 2026-11-27 | #15827 | Bind explicitly styled native definitions to their exact MuJoCo XML |
| 2026-11-27 | #15826 | Add a visual flat-cap appearance style |
| 2026-11-27 | #15823 | Calibrate native player stature with bounded torso scaling |
| 2026-11-27 | #15831 | Deliver portable player models and hash-bound native review views |
| 2026-11-27 | #15820 | Record historical player reference video source provenance |
| 2026-11-27 | #15828 | Build source-attributed Tiger Woods and Ben Hogan skins and current-model candidates |
| 2026-11-27 | #15818 | Add bounded visual head morphology without changing golfer physics |
| 2026-11-27 | #15812 | New audit_root_wrench (WP-0a) checks all six unexplained root-wrench components against the WP-1 gates (2% body weight, 2% body weight x height, outside impact). It ranks which cause to refit first and returns JSON-ready output. |
| 2026-11-27 | #15810 | Canonical-v2 solution bundles can record a preregistered admission block: controller, interval, per-frame validity, and separate torque channels. |
| 2026-11-27 | #15796 | Implement immutable serializable SimulationOutput (#15731) and DynamicsQuery interface (WP B2, Panel th_bd39271e0dc6) |
| 2026-11-27 | #15791 | Extend SimulationOutput with GRF/CoP/CoG contract fields and add deterministic frame-level replay harness (WP-1) |
| 2026-11-27 | #15778 | Remove the duplicate certifi floor from pyproject runtime dependencies and add a duplicate-dependency test |
| 2026-11-27 | #15807 | Fail closed on simulation WebSocket auth, the LocalUser ADMIN bypass, and legacy REST prefixes |
| 2026-11-27 | #15806 | CI Standard runs workflow pushes, code-quality failures fail the job, and OSV crashes are no longer swallowed |
| 2026-11-27 | #15804 | Keep advertised engines out of unsupported_engines when a qualification receipt is missing |
| 2026-11-27 | #15781 | Compose: container-native PATH, drop obsolete version key, move dev --reload to docker-compose.override.yml, add hygiene test |
| 2026-11-27 | #15782 | Dockerfile: install a pinned, SHA-256-verified rustup-init instead of running the unverified sh.rustup.rs script, and test Dockerfiles for pipe-to-shell |
| 2026-11-27 | #15803 | install.sh runs only after a full parse, and tagged releases publish its SHA-256 checksum instead of an unpinned curl-to-bash from main |
| 2026-11-27 | #15772 | Fail-closed manifest.json verifier, resume key and atomic publish for swing report packages (SRP-6 slice 1) |
| 2026-11-27 | #15742 | Add the engine-agnostic SimulationOutput contract and the analytic hand-load null-space solvers |
| 2026-11-27 | #15761 | Encode the hand-load comparison grid to an H.264 MP4 with imageio and ffmpeg |
| 2026-11-27 | #15760 | Add the face-on 2D tip-to-tail still for midhands ZTCF plus ZVCF equals Total |
| 2026-11-27 | #15774 | Swing report package window model: ticks become CLI flags and the plan preview reuses the command line's parser and planner (no Qt) |
| 2026-11-27 | #15773 | Swing report package runner: a failed render reports the exporter's own error line and keeps its stderr in render.log. |
| 2026-11-27 | #15775 | Swing report package launcher window and tile: pick bundle, package and items, preview the plan, run and stream progress |
| 2026-11-27 | #15755 | Swing report package executor: renders each planned video in its own temporary folder behind a free-disk guard, composes grids and phase sheets, records a resumable manifest, and marks videos the exporter does not accept yet as unavailable before any render (SRP-5 slice 1; CLI and launcher tile follow) |
| 2026-11-27 | #15771 | Swing report package command line: python3 -m src.tools.swing_report_package lists the catalog, dry-runs or runs a default, named or custom package with key phases from the bundle (SRP-5 slice 2) |
| 2026-11-27 | #15727 | Swing report package: catalog of package items (videos, case grids, phase sheets) with a default package and request files that include, exclude and override |
| 2026-11-27 | #15747 | Swing report package: key-phase grid and freeze-frame sheets composited from rendered clips (SRP-3) |
| 2026-11-27 | #15736 | Exported clips write a frame-times sidecar; HUD explains withheld shading at ball contact; colour key rows get solid swatches |
| 2026-11-27 | #15726 | Swing report package: key swing phases (address, shaft parallel, top, lead arm parallel, impact, follow-through) detected from body positions, rules in settings |
| 2026-11-27 | #15759 | Native viewer export: --ztcf-zvcf-hands midhands draws both hands' load on the club as one equivalent force plus couple at the hand midpoint, per ZTCF/ZVCF case |
| 2026-11-27 | #15715 | Dashboard and web ZVCF now plot applied-control acceleration with pointwise ZTCF plus ZVCF closure. |
| 2026-11-27 | #15713 | Make MuJoCo capability probes safe under headless Windows xdist and use CPU-only MuJoCo mode for GUI tests |
| 2026-11-27 | #15699 | Procedure doc: forces and torques for a new best match with the kinetic match |
| 2026-11-27 | #15706 | Native export: --ztcf-arrow-gain lengthens only the tip-to-tail hand-force arrows, and the legend states the gain |
| 2026-11-27 | #15700 | Native export draws the ZTCF/ZVCF hand-on-club force tip to tail (--ztcf-zvcf-hand-force) |
| 2026-11-27 | #15687 | Shared builders for the ZTCF/ZVCF hand-on-club force: a pointwise world-frame drift/control split (hand_force_split) and tip-to-tail arrow glyphs (tip_to_tail). |
| 2026-11-27 | #15695 | Kinetic match K1: forces and torques for a kinematic best match by closure-projected inverse dynamics and allocation, with a configured plausibility gate |
| 2026-11-27 | #15701 | Kinetic match closes each pose onto the hand-on-club weld before inverse dynamics; an open weld turned the grip force into a fake external moment (driver peak grip 14.5 kN to 74 N) |
| 2026-11-27 | #15707 | Kinetic-match bundles declare replay_mode inverse_dynamics, so export clips label them honestly instead of Unknown Replay Mode |
| 2026-11-27 | #15686 | The current golfer model (full_body_skinned_flex_v2) carries the flexible Stiff chain shaft by default; rigid is a logged ballpark fallback and the canonical gate refuses it; reference specs regenerated. |
| 2026-11-27 | #15704 | Flex sweep reports the peak shaft bend up to impact; the extrapolated window after impact gave about 300 mm instead of about 105 mm |
| 2026-11-27 | #15698 | Add grip-driven shaft head-kinematics simulation for the flex study |
| 2026-11-27 | #15696 | Add club_fitting grip-driven flexible-shaft simulation (same hand motion, settings in club_fitting.json) |
| 2026-11-27 | #15702 | Add club_fitting flex sweep and CLI (same hand motion, every flex) |
| 2026-11-27 | #15683 | mirror_spec_to_left_handed reflects a right-handed full-body spec through the sagittal x-z plane; the right hand carries the club |
| 2026-11-27 | #15680 | The Model Explorer demo swing (trunk_visuals/driver_v2_bundle.npz) no longer falls over about 0.8 s in. Its v2 spec now carries the run's hip, ankle, shank and ground calibration (carry_calibration), so the pelvis stays within 2.3 cm (height) of the run's target. The evidence generator's repository root is fixed as well. |
| 2026-11-27 | #15668 | Canonical golfer gate refuses capsule, loft and unrevised specs before simulation; Solution Bundles carry a plant/controller/solver model lock and unlocked bundles are replay-only |
| 2026-11-27 | #15656 | Pose the skinned hand pair from the spec's grip_config (strength, hand spacing, style, palm diagonal, lead thumb); owner grip unchanged without one |
| 2026-11-27 | #15677 | The spec builder moves specs with physical grip picks to the current golfer model, posing the skinned hands from subject.grip_config; only left-handed specs keep the deprecated fallback. |
| 2026-11-27 | #15705 | Spec builder writes left-handed golfers on the current model as the exact sagittal mirror of the right-handed spec (--handedness left); an unmirrored left label is refused |
| 2026-11-27 | #15655 | Left-handed club and skinned hand pair: the right-handed ones mirrored in the swing plane (slice 1) |
| 2026-11-27 | #15658 | Ratchet test: committed specs and bundles on a deprecated golfer model part may only leave src/config/golfer_model_legacy_assets.json, never join it. |
| 2026-11-27 | #15653 | Resolve four mypy arg-type and operator errors in cross_engine_replay.py that blocked pre-push hooks |
| 2026-11-27 | #15678 | Current-model driver and 7-iron reference specs: a hash-pinned overlay on the legacy specs, read with golfer_reference_specs.reference_spec and listed in the golfer model registry. |
| 2026-11-27 | #15651 | Golfer model registry names the skinned hands and body as current and deprecates capsule hands and loft body |
| 2026-11-27 | #15657 | build_anthropometric_spec writes right-handed specs on the current golfer model (skinned hand wrists, skinned body); left-handed specs log the deprecated fallback until left-handed skinned hands land. |
| 2026-11-27 | #15541 | Wait for async results load without spinning the Qt event loop (#15539) |
| 2026-11-27 | #15542 | Project playback ball overlay using the view look-at (#15538) |
| 2026-11-27 | #15589 | Require SEPARATED termination as well as completed contact before releasing an audited post-impact state |
| 2026-11-27 | #15626 | Add an impact-zone slow-motion toggle to the results PlaybackBar: disabled until the run has an impact window, emits impact_zone_slow_toggled, and unchecks itself when availability is lost, and availability resets whenever a different session is bound. |
| 2026-11-27 | #15548 | Normalize impact-factor club speed before building playback shot summaries; cover real metric and imperial cards, missed contact, and unavailable speed. |
| 2026-11-27 | #15572 | Add a Qt-free ImpactZoneClock that plays the results playback slower around the contact instant, clamped to the run, rebase-safe on start and speed changes. |
| 2026-11-27 | #15615 | Qt-free ImpactZonePlayback switch: toggle impact-zone slow motion live without jumping the frame or changing speed |
| 2026-11-27 | #15598 | Derive the impact-zone slow-motion window from a qualified contact-window summary, failing closed otherwise. |
| 2026-11-27 | #15581 | Preserve the simulation time origin when exporting contact-interval playback frames. |
| 2026-11-27 | #15596 | Classify ground-first iron strikes from sampled sole-height traces |
| 2026-11-27 | #15606 | Export strict JSON iron divot diagnostics with explicit heuristic status and null no-contact offsets. |
| 2026-11-27 | #15583 | Apply optional pre-ball divot speed and spin retention in the swing-to-flight pipeline |
| 2026-11-27 | #15617 | Pin the iron divot model to its closed-form pre-ball energy integral, clean/fat boundary and linear scaling with tests |
| 2026-11-27 | #15545 | Add iron divot model with fat-shot pre-ball turf contact (physics/divot_model.py) |
| 2026-11-27 | #15608 | Add headless QTest E2E coverage of the Unified Physics Dashboard with a real MuJoCo hinge; clear pause state on reset and stop the simulation thread on close. |
| 2026-11-27 | #15644 | Cover the Training Controller dashboard with headless QTest E2E (submit, run, pause/resume/cancel, close) and surface submit-dialog validation and scheduler errors in the dialog instead of only the log. |
| 2026-11-27 | #15607 | Exercise Tour Matching Viewer archive loading, model rendering, playback, error recovery and close cleanup with native headless QTest. |
| 2026-11-27 | #15591 | Exercise all Terrain Engine presets with headless QTest and synchronize query bounds with custom loaded terrain extents. |
| 2026-11-27 | #15639 | Add native headless QTest launcher E2E coverage for Swing Objective Lab selection, shared budgets, real comparison workers, result tables and disposal. |
| 2026-11-27 | #15588 | Add headless QTest launch, preset, engine-selector, run, unit-switch and window coverage for the swing-to-flight pipeline GUI. |
| 2026-11-27 | #15638 | Cover Golf Model Suite launcher routing and recovery with headless QTest; repair consolidated module entry points. |
| 2026-11-27 | #15627 | Add native headless QTest coverage for Starting-Pose Matcher transforms, export, rotation locks and CSV playback; stop standalone playback on close. |
| 2026-11-27 | #15605 | Add headless QTest receipt-to-load-heatmap E2E coverage for Spine Viewer and clear stale study results after rejected runs. |
| 2026-11-27 | #15579 | Exercise the Simulation Backends launcher with headless QTest and stop active physics workers on window close. |
| 2026-11-27 | #15599 | Add native headless QTest launch, seven-model comparison, preset/edit/rerun, clear and modal-warning recovery coverage for the Multi-Model Shot Tracer launcher. |
| 2026-11-27 | #15601 | Add headless native QTest coverage of Shot Pattern Analysis using its real physics child process, saved carry results and previews, invalid-output rejection and recovery; clear stale presentation when starting a new analysis. |
| 2026-11-27 | #15645 | Headless PyQt6 QTest launch-and-interact E2E for the Shadow Tracker review workbench (#15522) |
| 2026-11-27 | #15643 | Cover Rate of Closure Impact Explorer input-to-metrics flows with headless QTest |
| 2026-11-27 | #15563 | Exercise the putting GUI with real headless QTest interactions and keep playback usable without OpenGL. |
| 2026-11-27 | #15612 | Exercise Pose Studio with headless QTest and rebind the viewport when switching physics engines. |
| 2026-11-27 | #15636 | Add headless QTest E2E for the Pinocchio Golf window; fix its launch crash (meshcat Visualizer) and stop the physics timer on close. |
| 2026-11-27 | #15561 | Add headless QTest launch, simulation, analysis, playback and reset coverage for double/triple pendulums; publish completed trajectories before notifying GUI consumers. |
| 2026-11-27 | #15637 | Exercise the engine Driven Pendulum Explorer with headless QTest and fix the Triple model view crash. |
| 2026-11-27 | #15621 | Add headless QTest E2E for the MyoSuite dashboard (probe click, failure surfacing, read-only usage pane, close cleanup) and fix its submodule check looking above the repo root. |
| 2026-11-27 | #15618 | Exercise native MuJoCo Advanced Golf Analysis with headless QTest and release simulation resources on window close |
| 2026-11-27 | #15649 | Add headless QTest end-to-end flows (typed search, combo keys, row clicks, GIF playback buttons, receipt dialog) for the Matched Swing Results Browser. |
| 2026-11-27 | #15614 | Exercise the lower-body MuJoCo panel with headless QTest and stop physics and telemetry on close. |
| 2026-11-27 | #15640 | Add headless QTest E2E coverage of the JaxSim dashboard: real main() launch, capability indicators, read-only click/key interaction and phone-width docking. |
| 2026-11-27 | #15628 | Exercise native MuJoCo Humanoid Launcher controls, configuration, process streaming and shutdown with headless QTest; preserve selected control mode and stop the owned worker on close. |
| 2026-11-27 | #15593 | Add headless QTest E2E for the Grip Wrench Plots tool: JSON open, couple-frame toggle, typed frames, Run/Cancel clicks, failure and cleanup. |
| 2026-11-27 | #15630 | Exercise the Golfer Upper Body model with native headless QTest and preserve polynomial torque presets |
| 2026-11-27 | #15641 | Headless QTest launch-and-click E2E for the Golf Suite Launcher (MuJoCo/Drake/Pinocchio buttons). |
| 2026-11-27 | #15622 | Add headless native QTest launcher flows for Golf Environment Viewer, course dimensions and trajectory cleanup |
| 2026-11-27 | #15634 | Add native headless QTest launch and interaction coverage for the Exercise Dashboard and cross-engine lift receipt panel. |
| 2026-11-27 | #15633 | Add native headless QTest launch, edit/run, re-run, refusal and reopen coverage for the Cross-Engine Perturbation Comparison Dashboard, and release the theme singleton's reference to a closed dashboard so reopening no longer raises RuntimeError. |
| 2026-11-27 | #15647 | Headless QTest E2E for the Config Setup Wizard widget (#15522) |
| 2026-11-27 | #15568 | Add headless QTest launch-and-interact coverage for BunkerShot3D and clear stale evaluations after invalid input. |
| 2026-11-27 | #15574 | Add headless QTest end-to-end tests for the Impact Parameters panel; disable the explorer button on a freshly launched empty panel |
| 2026-11-27 | #15577 | Add headless QTest E2E for the Putting Analytics window: typed inputs, study selection, Run click, busy/done/rejected states. |
| 2026-11-27 | #15631 | Add headless QTest E2E for the OpenSim Golf GUI (launch, load, run, help) |
| 2026-11-27 | #15543 | Add headless Qt end-to-end tests driving the Ball Flight GUI Simulate click through real physics |
| 2026-11-27 | #15586 | Render guarded flight and green rollout plots in web workbench results |
| 2026-11-27 | #15623 | Validate bunker flight integration time steps before simulator construction |
| 2026-11-27 | #15629 | Reject refused or incoherent flight visualization traces when loading saved workbench evaluations |
| 2026-11-27 | #15597 | Reject flight visualization outcomes with refused shot or carry verdicts |
| 2026-11-27 | #15604 | Explain missing bunker flight and green rollout traces at the model boundary |
| 2026-11-27 | #15590 | Reject malformed bunker flight and rollout traces before visualization |
| 2026-11-27 | #15619 | Derive display-neutral apex, descent, rollout and lateral readout numbers from a BunkerFlight |
| 2026-11-27 | #15559 | Desktop ball-flight, landing and green-rollout view in the bunker workbench |
| 2026-11-27 | #15512 | Connect bunker release to ball flight and exploratory green rollout |
| 2026-11-27 | #15555 | Expose digest-covered bunker flight and rollout traces in workbench API records |
| 2026-11-27 | #15562 | Add sampled torque-history margin validation (limits, slew, work) for feasible strategies. |
| 2026-11-27 | #15569 | Add hash-verified export manifest for synchronized null-space strategy replay bundles (Slice C) |
| 2026-11-27 | #15741 | Add the invariant hand-load allocation dashboard with unavailable-data and provenance checks |
| 2026-11-27 | #15751 | Fixture-driven baseline versus least-force comparison frames with a ZTCF, ZVCF and Total grid |
| 2026-11-27 | #15611 | Add sampled feasible component-range classification (model invariant, prior-constrained narrow, unmoved, variable) with tolerance dependence (Slice B) |
| 2026-11-27 | #15750 | Add fixture-driven 3D tip-to-tail stills for midhands ZTCF plus ZVCF equals Total |
| 2026-11-27 | #15600 | Reject solution bundles without a recorded interval or with impact outside its time support |
| 2026-11-27 | #15552 | Add sampled total applied torque and slew feasibility margins for controller-based swing optimization. |
| 2026-11-27 | #15565 | Require explicit per-quantity replay tolerances and matching runtime pins |
| 2026-11-27 | #15573 | Add fresh-backend closed-loop candidate replay orchestration with fixed-rate ZOH controls |
| 2026-11-27 | #15625 | Add a recorded Solution Bundle CLI for canonical total applied torque and sampled slew margins, with explicit joint limits and machine-readable violations. |
| 2026-11-27 | #15624 | Add bracketed approaching signed-distance contact root and finite missed-contact penalty |
| 2026-11-27 | #15595 | Compare recorded optimization bundles with explicit missing evidence and separate rollout metrics |
| 2026-11-27 | #15564 | Add versioned Solution Bundle schema and strict JSON+NPZ codec for replayable optimized swings (Slice 2). |
| 2026-11-27 | #15550 | Regression test and citation tightening for wind consumers in the flight shortcomings register (#15482 review) |
| 2026-11-27 | #15534 | Codex #15464 review follow-up: tip-slope regression and narrow acceptance reference |
| 2026-11-27 | #15525 | Normalize MuJoCo geom_rgba ndarrays before MeshCat material binding (#15444). |
| 2026-11-27 | #15749 | Runout bounce is now Penner's (2002) spin-aware first bounce with cited coefficients in src/config/runout_bounce.json (model sg_runout_v2); the wedge run/carry strict xfail stays, since the landing simulator clamps every skill's spin to the driver envelope. |
| 2026-11-27 | #15496 | Shot-shape views aim at the finish: plan view, side figure and wide-view ground line run from the ball to where the ball finishes; --aim-line address keeps the target line |
| 2026-11-27 | #15475 | Shot dispersion figure and record: distance labels in yards by default (display_units) with --distance-unit; JSON keeps SI values plus unit names |
| 2026-11-27 | #15486 | Shortcomings register: wind entry names both consumers that set wind (ball flight GUI and shot-model landing simulator); the native export flight runs calm. |
| 2026-11-27 | #15646 | Shot card gear spin uses the rigid-contact law with per-club head inertia settings |
| 2026-11-27 | #15502 | Replace from-memory flight reference rows with values read from the published Trackman tour-average tables and add 5 more rows |
| 2026-11-27 | #15506 | Refit the zero-spin drag crisis of the Rust flight kernel and the Python fallback to Choi et al. 2006 (centre Re 7.59e4, width 0.065, floor 0.187, recovery 2.81e5; rms 0.008), re-derived in a test from the wind-tunnel fixture; physics revision 3 |
| 2026-11-27 | #15454 | Native export labels distances in yards by default (display_units settings) and shows the model smash factor on the impact card and factors panel |
| 2026-11-27 | #15468 | Native export flight takes head mass, inertia and COR from the struck club and passes the strike offset to the impact model |
| 2026-11-27 | #15466 | Launch-spin validity envelope per club class from ball_flight_validity_settings.json, so irons and wedges are no longer refused by the driver cap |
| 2026-11-27 | #15757 | Landing simulator passes each skill's club to the flight pipeline, so long iron to wedge use their own launch spin caps instead of the driver's 3500 rpm; wedge run/carry now falls below the short iron's |
| 2026-11-27 | #15490 | Label flight registry presets as not the published models (F6) |
| 2026-11-27 | #15748 | Iron COR follows the sourced ball-on-rigid-plate law e = 0.86 - 0.0029 v_n (Penner 2001, Am. J. Phys. 69, 563, Eq. 5) evaluated per strike, replacing the unsourced driver 0.83 |
| 2026-11-27 | #15499 | Hole view honours the aim line: with the finish aim the tee-to-finish line runs along the hole centre line, sides and the title report the aim. |
| 2026-11-27 | #15492 | Hole view draws the roll to the rest point and labels carry, side, roll and total at the landing |
| 2026-11-27 | #15474 | Hole length presets (par 3/4/5) and display-unit labels (yards by default, --distance-unit) in the shots-on-a-hole figure |
| 2026-11-27 | #15744 | Hold the older driver flight benchmarks to the sourced PGA tour carry and apex bands; three alternative models are strict xfails (F7) |
| 2026-11-27 | #15473 | Guard the optional Rust flight kernel with a PHYSICS_REVISION attribute (minimum 2) so a pre-#15460 wheel falls back to Python with a warning |
| 2026-11-27 | #15460 | Flight kernel drag is now spin-dependent: Cd(Re, S) = Reynolds crisis curve on a 0.20 production-ball floor (Lyu et al. 2018) plus 0.18 per unit spin ratio (Smits & Smith 1994); Rust kernel, Python fallback and enhanced engine changed together |
| 2026-11-27 | #15488 | Flight inset draws the roll after landing to the rest point, with carry, roll and total labels kept clear of the plot titles. |
| 2026-11-27 | #15489 | Fix spring-damper impact model: COR-derived damping and Coulomb spin (F5) |
| 2026-11-27 | #15501 | F1 drag-law investigation: digitised wind-tunnel drag data (Choi 2006, Bearman and Harvey 1976, Lyu 2018 check) and held-out launch-monitor results in the shortcomings register; no wind-tunnel fit clears the wedge carry band without breaking the 6-iron, so the kernel is unchanged |
| 2026-11-27 | #15500 | Export Clips dialog gains distance and speed unit combo boxes; REST and MCP unit options pinned by tests |
| 2026-11-27 | #15770 | Add the showcase clip assumptions and known shortcomings README (epic child 9) |
| 2026-11-27 | #15482 | Add the flight and impact shortcomings register (what the pipeline does not model) |
| 2026-11-27 | #15498 | Add spin-versus-spin-loft regression table and closed-form oblique-impact check for the impact models |
| 2026-11-27 | #15450 | Add reference-shot regression for the ball-flight model: published driver/iron/wedge launches with carry, apex and descent bands; rows the model misses are strict xfails with measured errors |
| 2026-11-27 | #15544 | S4 angmom independent oracle; ball excluded from whole-body H; root_body_id deprecated |
| 2026-11-27 | #15527 | Reject non-finite flight inset positives; pin headless native verification clip |
| 2026-11-27 | #15431 | dE/dt diverging segment shading, interface transfer glyphs, swing-derived limits |
| 2026-11-27 | #15409 | S4: straight angular-momentum arrows (whole-body + groups, fixed scale) for MuJoCo/MeshCat |
| 2026-11-27 | #15400 | Engine-agnostic segment angular-momentum frame and MuJoCo provider (about whole-body COM, world frame) |
| 2026-11-27 | #15427 | Segment kinetic-energy surface shading (cividis, fixed limits); demote KE globes to KE proxy debug overlay |
| 2026-11-27 | #15403 | Generalize segment tension/compression shading into quantity-agnostic scalar series and colour scale |
| 2026-11-27 | #15393 | Robertson–Winter interface power (F·v + M·ω), per-segment balance residual, MuJoCo adapter |
| 2026-11-27 | #15391 | Segment kinetic-energy globes, per-frame KE time series API, and translational/rotational split |
| 2026-11-27 | #15392 | Measure native skinned body in showpiece lighting checks |
| 2026-11-27 | #15537 | Bundle adjustment FC-011 guards, feasible tangent projection, bounded FD, and positive prior sigmas |
| 2026-11-27 | #15530 | Guard degenerate GP radius window in compute_correlation_dimension |
| 2026-11-27 | #15531 | Guard hysteresis, bound power durations, defensive work-metrics cache copies |
| 2026-11-27 | #15513 | Require a list for subject.dropped_markers in marker_selection; dict, int, bool, tuple and stringified values now raise ValueError |
| 2026-11-27 | #15334 | C3D viewer embed loader registers the tool again when the registry was reset after the first import |
| 2026-11-27 | #15362 | Set metacarpal arch for the skinned hand: per hand and ray, flexion and lean of a metacarpal about its base within cited joint ranges, never about its own length; nothing set as shipped, so every hand is drawn as before (appearance only) |
| 2026-11-27 | #15377 | Fifth selectable trail-hand seat covered_square: palm kept over the lead thumb (40.0 mm from its base joint, crown gap 1.9 mm) with the middle and ring curl planes 19.8 and 28.5 degrees off square (48.4 and 47.7 on the default); a hand may now abduct named knuckles toward the little finger, held inside the flexion-dependent sideways range (side_close.knuckle_abduction_deg, none set); default seat unchanged (appearance only) |
| 2026-11-27 | #15368 | The posable grip hand (_GripHand, _straight_angles, flat_hand_landmarks and their constants) moves out of skinned_human into grip_hand; skinned_human imports them back under the same names (pure move, no behaviour change) |
| 2026-11-27 | #15364 | Fourth selectable trail-hand seat arched_square: the club 20 degrees across the hand with the middle, ring and little metacarpals leaned toward the little finger (curl planes 11.5 and 18.4 degrees off square, knuckles 3.0 and 4.0 mm off the shaft line; lead thumb tip left bare by 12.6 mm); a seat may now set metacarpal_arch; default seat unchanged (appearance only) |
| 2026-11-27 | #15372 | A hand may be given a thumb target of its own (thumb.toward_index_target_of, none set): the trail thumb can close a V on its forefinger while the lead thumb keeps its azimuth. A hand's thumb may be held flexed, a short thumb (thumb.held_flexion_deg_of, none set): tried for the lead thumb under the squarer trail seats and not set, because the raised knuckle lifts the trail palm off the thumb (crown gap 12.6 to 15.3-17.9 mm); drawn hands unchanged (appearance only) |
| 2026-11-27 | #15556 | Pelvis skin map scales lateral hip spacing to match subject hip_half_spacing |
| 2026-11-27 | #15311 | Skinned-hand forearm ends at the wrist joint over a wrist ball on the hand, meets the upper arm at the elbow, and flat textures are one colour (appearance only) |
| 2026-11-27 | #15326 | Widen the drawn pelvis at the belt line to the measured body and the belt markers, and hang the trouser legs with ease below a fitted thigh; visual only |
| 2026-11-27 | #15305 | Skinned-hand forearm tapers to a wrist of human girth at the wrist joint (appearance only) |
| 2026-11-27 | #15363 | Skinned body: the forearm keeps its depth behind a turned hand; the wrist blend is shortened from 70 to 35 mm (whole from 12 mm) so a twisted or bent wrist no longer wrings the forearm thin, with a depth check at swing wrist poses |
| 2026-11-27 | #15349 | Skinned CC0 body: surface checks at swing-like poses (folded and stretched faces within bounds) and a shared-infrastructure entry |
| 2026-11-27 | #15339 | Skinned CC0 body: each limb fitted to its own side and the forearm shaped to lie 2 mm under the skinned hand's wrist section |
| 2026-11-27 | #15341 | Skinned CC0 body clothes: chest evened and shirt pulled taut so no pectoral relief shows, softened sleeve caps, straight trouser legs |
| 2026-11-27 | #15347 | Skinned CC0 body: a slim build stored as a vertex offset in the asset and mixed in by the slim_share fit setting (showpiece profile: 1) |
| 2026-11-27 | #15379 | Skinned body: the drawn hand ends in a sleeve on the forearm skin's end ring (at most 2 mm proud, was 3.7 mm with a ring line), with no wrist ball (appearance only) |
| 2026-11-27 | #15369 | Drape the CC0 body skin's trousers over the tucked shirt by a named waist gap so the shirt no longer comes through at swing poses, and taper the trouser leg tube |
| 2026-11-27 | #15353 | Skinned body: the forearm's end follows the hand on the club, so the wrist stays closed at any bend; trail wrist ring unmirrored |
| 2026-11-27 | #15360 | Skinned body clothes: a smooth collar line measured from the exact skin crossing, and sleeve hems held 5 mm off the arm |
| 2026-11-27 | #15385 | Skinned CC0 body: the head model's neck stub is held on the head base's ellipse up to a tilted jaw-line plane (export_settings.json head_base jaw_height_m, jaw_slope, flare_m; narrower ellipse) and the neck's end is drawn 20 mm in, so stub and neck skin no longer cut each other in a ragged line under the jaw; loft backend unchanged |
| 2026-11-27 | #15376 | Skinned CC0 body: the bare skin carries the shirt's hem lines (collar, sleeves) as edges of its own (dress_settings.json, hem_seam), so a hem's rim and the skin under it are the same vertices and no longer part at a swing pose; see-through pixels at the collar in the showpiece neck close-ups 32 to 2 (none at the neck) |
| 2026-11-27 | #15356 | Skinned body: the head model's base is held in an ellipse inside the skinned neck and drawn down it, with turn and join checks; a slit behind the jaw remains |
| 2026-11-27 | #15375 | Skinned CC0 body: a second, setting-controlled smoothing of the thorax, clavicle, shoulder and upper-arm weights round the shoulder joint (pose_settings.json), so a turned arm shears the shirt's armpit web less; bone count unchanged, 0 switches it off |
| 2026-11-27 | #15371 | Skinned CC0 body: the skin's ragged ankle rim is drawn down to one level and the trouser leg cut below the ankle joint (dress_settings.json ankle_end_fraction, trouser_end_fraction 1.05), so the hem hangs over the shoe with no strip of bare ankle; loft backend unchanged |
| 2026-11-27 | #15365 | Skinned CC0 body: the skin's neck end is drawn in under the jaw and closed by a plug that follows it (dress_settings.json neck_cap), so no camera sees between neck and head model; loft backend unchanged |
| 2026-11-27 | #15307 | Size the drawn CC0 head from the subject's stature (menton to vertex 0.132 of stature); visual only, the old size stays one setting away |
| 2026-11-27 | #15386 | Skinned body's shirt bridges the armpit fold instead of crossing itself there, so no cloth face is inside out behind the armpit (appearance only) |
| 2026-11-27 | #15308 | Shared MakeHuman reader for the hand, head and body builders, with a morph target reader and macro mix |
| 2026-11-27 | #15370 | MuJoCo scene lights and shadow quality now come from scene_lighting.json: only the key light casts a shadow, a larger shadow map with a set extent and depth range removes the saw-tooth fringes on lit skin, and lower light levels stop the skin clipping to white (appearance only) |
| 2026-11-27 | #15336 | Re-seat the drawn thigh on the hip joint and add a buttock to the pelvis (visual only) |
| 2026-11-27 | #15313 | Pose-independent cross-sections of the MakeHuman skin along each bone axis, chosen by skin weight |
| 2026-11-27 | #15338 | MuJoCo export of the skinned CC0 body behind subject.body_visual_backend (default off) |
| 2026-11-27 | #15328 | Mesh steps for the body skin layers: normals, open edges, relaxation and a level-set cut |
| 2026-11-27 | #15309 | Draw the thighs and shins at the girths of the CC0 athletic male body: stature-scaled leg radii, a calf behind the shin, quadriceps ahead of the thigh, a knee held to the joint; visual only |
| 2026-11-27 | #15310 | Golfer torso second pass: chest forward of the trunk axis (less hunch), deeper chest, fuller waist, and yokes and deltoids derived from the neck and shoulder joints (visual only) |
| 2026-11-27 | #15303 | Golfer thorax: upper back slopes into the neck (no hump at address), chest as wide as the hips with a waist taper, and measured trunk acceptance bands (visual only) |
| 2026-11-27 | #15366 | Golfer face: eyeballs seated behind the CC0 head's open lids, thin arched brows, and a haircut cut on a refined scalp with a corner-free hairline and smooth shading |
| 2026-11-27 | #15367 | Golf-shoe shape of the procedural foot: toe spring, sole with heel, shank and welt ledge, saddle, heel counter, laces and toe-cap seam from shoe_settings.json (appearance only) |
| 2026-11-27 | #15316 | Committed MakeHuman body section table (numbers only) with source hashes, licence notice and contract tests |
| 2026-11-27 | #15331 | Clothing layers of the body skin: skin, shirt and trousers cut on level sets, with a clean wrist ring |
| 2026-11-27 | #15384 | CC0 head hair: coarse hidden lining frees triangles for a finer combed crown, softer fringe and nape (appearance only); Grow the golfer's hair on a refined scalp (edge-length midpoint splits, a setting) under the owner-approved 32,000 head triangle budget, with outline, hairline and comb-ridge checks |
| 2026-11-27 | #15314 | Build script and settings that turn the MakeHuman body into loft section tables (torso, neck, limbs, shoulder, head) for a neutral and a male athletic mix |
| 2026-11-27 | #15335 | Body skin bones for native skinning: group-to-body shares and bind poses |
| 2026-11-27 | #15321 | Add the runtime fit of the CC0 body skin to a subject's joint centres, with named hip and shoulder anchor corrections (opt-in, no default uses it) |
| 2026-11-27 | #15317 | Add the continuous CC0 body skin asset (athletic MakeHuman trunk, arms and legs as one weighted surface) with its build script, provenance and tests; not yet used by any appearance |
| 2026-11-27 | #15324 | Add linear blend skinning of the CC0 body skin with a continuous shoulder: relaxed weights over thorax, girdle link and upper arm, tested on the girdle poses (opt-in, no default uses it) |
| 2026-11-27 | #15325 | Add a chest depth scale and a thigh-front shift to the CC0 body skin fit as named settings, neutral by default and set by the showpiece profile; Add named profiles to the CC0 body skin fit settings, with a showpiece profile that raises the shoulder anchor 25 mm (opt-in by name, default fit unchanged); Body skin asset keeps the neck 90 mm above the neck joint in its own skin groups; Skinned neck shares a head turn between thorax and head |
| 2026-11-27 | #15312 | Thigh, shank and hip spacing as optional subject-preset settings; tour-average preset gets symmetric 441 mm thighs with the trunk re-split |
| 2026-11-27 | #15358 | Soft stance anchor of the full-capture solve: settable slide weight and slide allowance, off by default |
| 2026-11-27 | #15315 | Pipeline fit honours the subject preset's leg marker seeds and dropped markers (--leg-seeds), with a reproducible preset fit receipt |
| 2026-11-27 | #15330 | Opt-in swing-solve settings: iteration cap, spin prior weight, free stance slide, shoulder-girdle range; neutral address bounds skip coordinates the model lacks |
| 2026-11-27 | #15318 | Opt-in knee axial rotation setting (knee_axial_rotation_deg, default off): one bounded tibial rotation coordinate per knee, carried by the MuJoCo, Drake, Pinocchio and OpenSim emitters and refused by name-mapped consumers |
| 2026-11-27 | #15348 | Opt-in --bundle-adjust stage in the fit pipeline with held-out markers and a receipt block |
| 2026-11-27 | #15354 | Fit-path record of the bundle-adjust stage, the bundle-adjusted runs, the shoulder-girdle excursion and the term-by-term comparison with the experiment |
| 2026-11-27 | #15332 | Engine-agnostic multi-frame marker-offset bundle adjustment core (opt-in wiring follows) |
| 2026-11-27 | #15337 | Bundle adjustment solves by frame-wise elimination with exact offset derivatives, an optional caller pose Jacobian and constraint residuals; converges at driver-fit size |
| 2026-11-27 | #15346 | Bundle adjustment lane adapter: frame selection, sigma table, weld and ground terms, receipt block |
| 2026-11-27 | #15340 | Bundle adjustment core: held offsets and coordinates, frame-indexed constraint, per-frame pose settling, offset reach cap, marker weights and progress log |
| 2026-11-27 | #15351 | Bundle-adjust stage settings: start poses, address repeats, pose prior, offset reach, held markers, lane weights, plant penalty, seed-free held-out scatter |
| 2026-11-27 | #15361 | Address pose prior of the bundle stage and soft-anchored consistency re-solve, off by default; fit-path record of the soft stance anchor and address pose prior |
| 2026-11-27 | #15320 | Address ground pin is the club sole stated in the document (club.sole_point_m from the subject preset's address lie), not the club-body origin; documents without it are unchanged; execution.driver honours --address-only |
| 2026-11-27 | #15304 | Add the tour_average_driver subject preset (--subject-preset), a shoulder drop setting and a butt to sole club length; the default build is unchanged |
| 2026-11-27 | #15302 | Add a selectable club-only driver club marker registration (club_only); the default driver.json and the committed documents are unchanged |
| 2026-11-27 | #15294 | Visual neck solid for the CC0 head and neutral trunk-profile options (slant, squareness, forward shift, fine rings); no change to the trunk geometry |
| 2026-11-27 | #15300 | Neck dome, collar squareness, forward shift and neck shape settings for the golfer (visual only) |
| 2026-11-27 | #15298 | Slanted crew-neck collar and shoulder caps lowered below the neck point (trunk, yoke and upper-arm geometry) |
| 2026-11-27 | #15281 | Hide contact spheres by default, light golf shoes with dark sole, tapered legs |
| 2026-11-27 | #15283 | Upper-body builder can take the clavicle link mass out of the upper trunk so the shoulder girdle is not counted twice |
| 2026-11-27 | #15282 | Trunk solids follow a waist-to-neck profile and shoulders are a yoke with a deltoid, not eggs and balls |
| 2026-11-27 | #15290 | Shoulder caps sit lower and smaller so the shoulders read as shoulders, not pads |
| 2026-11-27 | #15287 | Golfer head: dirty blonde short-crop hair with a natural taper, eyes, brows and mouth |
| 2026-11-27 | #15284 | Add per-frame swing wrist and forearm readout (flexion/extension, radial/ulnar deviation, pronation/supination) and 3-row plot script |
| 2026-11-27 | #15248 | Remove unused numpy import from motion_pipeline resample preprocessing (ruff F401) |
| 2026-11-27 | #15247 | Conflict Disarm starts again: pass only the secrets the pinned provider declares |
| 2026-11-27 | #15570 | Derive matched swing qualification ladder from AcceptanceGates + ledger receipts |
| 2026-11-27 | #15243 | Preserve JSON recording files on serialization or publication failure by reusing the atomic text writer. |
| 2026-11-27 | #15242 | Honor package anchors in safe_import relative module resolution |
| 2026-11-27 | #15239 | Split positive and negative work and impulse at the zero crossing instead of clipping the trapezoid |
| 2026-11-27 | #15237 | Reject unsupported analysis report formats before creating directories or capturing provenance, preserving JSON and HTML exports. |
| 2026-11-27 | #15560 | Unify spatial_algebra jcalc on Featherstone passive X_J for revolute and prismatic joints |
| 2026-11-27 | #15234 | Motion Pipeline Resample Keeps the 1/target_fps Step and Rejects Invalid target_fps |
| 2026-11-27 | #15567 | Fix replay impact_to_send_latency_ms (replay quantization plus detect-to-send overhead) |
| 2026-11-27 | #15230 | RQA determinism counts diagonal lines in both triangles and excludes the main diagonal by its content |
| 2026-11-27 | #15229 | compare_scalars no longer reports 0% for opposite-sign or NaN values |
| 2026-11-27 | #15228 | Pair Tools cache count-pressure correction while preserving integrity and minimum-age checks |
| 2026-11-27 | #15224 | SwingComparator no longer scores 100 when the reference peak speed, club head speed or tempo ratio is zero. |
| 2026-11-27 | #15222 | Handle overflow through safe numeric conversion fallback and strict contracts |
| 2026-11-27 | #15220 | Preserve fresh caller defaults after JSON and YAML load failures |
| 2026-11-27 | #15217 | Floor grid indices so points just below the raster origin are off-grid |
| 2026-11-27 | #15575 | Adopt Tools cumulative integral initial offset via coherent provider pin and consumer regressions |
| 2026-11-27 | #15215 | compute_screw_axis refuses non-finite twists, bad thresholds and bad endpoint lengths instead of returning NaN screw axes. |
| 2026-11-27 | #15211 | Reject NaN environment floats when numeric bounds are supplied; pair Tools#6083 |
| 2026-11-27 | #15210 | Spectral arc length now uses the adaptive cut-off from Balasubramanian 2015, so it no longer depends on fc |
| 2026-11-27 | #15235 | Capture an independent deep snapshot of provenance parameters so caller mutations cannot rewrite run metadata or later export headers. |
| 2026-11-27 | #15208 | Use transverse spin in the Python Magnus/lift force laws (BallFlightSimulator, LiftModel/MagnusModel, ODE flight models) as #15042 did for Rust. |
| 2026-11-27 | #15207 | Reject zero-row CSV frames and trajectory arrays before reporting successful loads |
| 2026-11-27 | #15203 | Preserve exact NumPy integer values and JSON integer types in output exports |
| 2026-11-27 | #15201 | Stage legacy launcher configuration copies so partial failures remain retryable |
| 2026-11-27 | #15198 | Validate JSON and YAML serialization before changing destination files |
| 2026-11-27 | #15195 | Resolve dotted import names and version checks on the requested module |
| 2026-11-27 | #15194 | Reject invalid seed types before mutating global RNG state |
| 2026-11-27 | #15190 | Report filesystem errors through async and background save callbacks |
| 2026-11-27 | #15188 | Refresh the Full-Source Mypy Diagnostic Baseline and Mark Its Regression Test |
| 2026-11-27 | #15743 | ZTCF/ZVCF hand arrows draw each hand in its own colours from a settings file, with the colour key naming Lead and Trail |
| 2026-11-27 | #15709 | ZTCF-only, ZVCF-only and total arrow views (force and torque) and a drawn colour key panel for the drift/control renders (Track Z, Z3a) |
| 2026-11-27 | #15503 | with_shaft_model resolves a named club through the document's club record, so a subject-preset club length no longer fails with 'club body does not carry the rigid driver solids' (C21) |
| 2026-11-27 | #15708 | Two-hand ZTCF/ZVCF split: lead and trail hand force and torque on the club, drift (gravity, momentum, passive) and control (applied torques alone) parts, with the club load summed over flexible-shaft links (Track Z, Z2) |
| 2026-11-27 | #15359 | Third selectable trail-hand seat square_on_thumb: square_wrap with the palm rolled 22 degrees round the grip back onto the lead thumb (crown gap 4.8 mm against 19.0, curl planes 25 and 30 degrees off square); a seat may now set palm_centre_wrap_deg; default seat unchanged (appearance only) |
| 2026-11-27 | #15355 | Trail-hand seat on the grip is a named setting (owner_trail_seat): palm_on_thumb stays the default and draws as before; square_wrap wraps the middle and ring fingers 29 degrees off square (48 before) with the knuckles on the shaft line, and gives up the palm's cover of the lead thumb's base (appearance only) |
| 2026-11-27 | #15350 | Trail-hand grip at address is measured (wrist arch, finger squareness, knuckles on the shaft line, heel on the lead thumb); the owner's targets are recorded as settings and are not yet met (appearance QA only, nothing drawn changes) |
| 2026-11-27 | #15416 | Tracer launches from the contact-instant state and time; wide flight view fills more of the frame, extends the ground, and lays out HUD text and panels from text sizes |
| 2026-11-27 | #15717 | Torque arrows in the ZTCF/ZVCF part views use the N m visibility floor, not the force floor |
| 2026-11-27 | #15505 | Split OverlayFeed and default_glyph_style out of native_viewer_export core.py into overlay_feed.py (pure refactor, file-size budget) |
| 2026-11-27 | #15301 | Spec builder passes the shoulder_girdle_mass rule through (kwarg and --shoulder-girdle-mass); default spec unchanged |
| 2026-11-27 | #15729 | Slim arrow style: thinner force arrows from a named setting (--arrow-style), shared by MuJoCo glyphs and the native viewer export |
| 2026-11-27 | #15404 | Skin pieces: three segments in one face now meet where their three weights are equal, not at the face centroid (review of #15388) |
| 2026-11-27 | #15388 | Skin pieces are cut along the line of equal segment weight (piece_settings.json border_method iso_line; neighbour_majority kept), so the borders between coloured segments are smooth lines instead of saw-teeth; the drawn surface is unchanged at every pose |
| 2026-11-27 | #15382 | Skin load shading settings: impact blanking on or off, root-segment load alias, materials that keep their colour |
| 2026-11-27 | #15442 | Native viewer export: showpiece lighting retuned (settings values only) - key above the ambient term so the shirt and skin keep form without clipping, key raised to 52 degrees with tighter copies for one short cast shadow; default studio look unchanged |
| 2026-11-27 | #15419 | Shot tracer respects scene depth, landing marker with carry label, ball record reports the contact instant |
| 2026-11-27 | #15451 | Shot dispersion core: ten replays with small random club roll and ball position, per-shot impact factors and flight, summary and joint-fit sensitivity (plot and CLI follow) |
| 2026-11-27 | #15459 | Shot dispersion figure and CLI: overlaid plan view and side profile of the shots, zoomed landing points with the one-sigma ellipse, summary table (shot_dispersion_cli writes dispersion.json and dispersion.png) |
| 2026-11-27 | #15197 | Shared hand_backends registry and conformance test every hand visual backend must pass |
| 2026-11-27 | #15737 | Shaft torsion from a torque rating (--shaft-torque-rating, degrees under 1 ft lbf) instead of the bending flex (C17) |
| 2026-11-27 | #15801 | Shaft report shows the single-mode bend-rate check (C18): clear or flagged line with peak bend rate, single-mode limit and ratio, plus a centrifugal-loading note when flagged |
| 2026-11-27 | #15777 | Shaft report (C12): per-flex lead/droop page, impact and flight table, from the flex sweep |
| 2026-11-27 | #15679 | Add an opt-in tip_slope_exact shaft lumping rule (--shaft-lumping) that makes the chain tip slope and twist exact at the same link count; midpoint stays the default |
| 2026-11-27 | #15780 | Shaft loads in the ZTCF/ZVCF split (Z9): axial force, shear, torsion and bending moment at each flexible-shaft joint, per part, from the existing split solve |
| 2026-11-27 | #15463 | Shaft flex rating, stiffness scale and link count as spec and same-input bundle settings (--shaft-flex, --shaft-stiffness-scale, --shaft-links); defaults unchanged, refused with a rigid club |
| 2026-11-27 | #15675 | Move flex-rating cpm to a settings file at the cited mid-range of two driver tables (Stiff 280 to 258 cpm at 45 in) with the cited length slope (C19) |
| 2026-11-27 | #15380 | Shade per-segment MuJoCo skin pieces by axial load, with a skin opacity setting |
| 2026-11-27 | #15425 | Settings, layout and geometry half of the native flight inset (side profile and plan view); nothing is drawn yet and the inset ships disabled |
| 2026-11-27 | #15712 | Research reference: ZVCF is the applied torques alone (control part, gravity counted once in the ZTCF); the gravity-only quantity is the zero-velocity, zero-torque acceleration (Track Z, Z1) |
| 2026-11-27 | #15378 | Redact a private capture directory name from four development-log reconciliation evidence files and refresh their recorded hashes |
| 2026-11-27 | #15477 | Read tile maturity in the launcher loader and filter by one min_maturity setting in the loader, the native launcher and the API; one ordered maturity scale (E7, slice G13) |
| 2026-11-27 | #15514 | PyQt6 playback labels: plain replay title, file-name-only source label, platform-derived runtime badge, discoverable Model Explorer tile |
| 2026-11-27 | #15511 | PyQt6 Model Explorer opens the user-configured default matched swing from the launcher, lists matched swings under File > Open Matched Swing (labelled demo fallback), and an offscreen launcher-to-playback pipeline test covers it |
| 2026-11-27 | #15480 | PyQt6 launcher tiles draw a fixed-height maturity chip (G13) |
| 2026-11-27 | #15536 | Model Explorer teardown flushes only queued signals, so deleting an explorer no longer leaks the widgets and timers deleted after it (fixes the unit-gate shard 2 failure on main) |
| 2026-11-27 | #15553 | Standalone Model Explorer opens the default matched swing on launch |
| 2026-11-27 | #15529 | Model Explorer Results Playback docks a Shot card beside the playback: the native exporter's impact factors (club speed, face to path, attack angle), launch (ball speed, launch angle, spin rate, spin axis) and flight (carry, total, apex, side) in yd/m and mph/m/s; no contact and a missing flight wheel are stated, never shown as numbers |
| 2026-11-27 | #15557 | Model Explorer caches built golfer scenes on disk (content key plus a dependency manifest of loaded repository modules, their data files and the declared asset and grip configuration), so a reopened matched swing skips the grip-hand solve; the status bar says whether the scene is being built or read from the cache |
| 2026-11-27 | #15547 | Model Explorer gains Tools > Run Simulation: a dock showing engine availability and the pinned sim_run golden cases (golf shot, ZTCF) that runs them in a background QThread through the same service as the MCP tools, shows the result summary and auto-plays any returned results archive |
| 2026-11-27 | #15566 | Register the Model Explorer Run Simulation dock in the parity and capability ledgers |
| 2026-11-27 | #15540 | Model Explorer Results Playback hides the segment editor and Properties docks and gives the render about 70% of the panel height, with sizes from playback_view_settings.json |
| 2026-11-27 | #15549 | Model Explorer playback camera sits closer (golfer about 75% of the render height) and the render follows the view label's aspect, re-rendered on a debounced resize, so no grey side gutters |
| 2026-11-27 | #15642 | Model Explorer club-speed plot titles and marks the Shot card's impact speed |
| 2026-11-27 | #15516 | Model Explorer loads matched swings in a background QThread with a status-bar busy indicator; first frame shows before club-head speed, which joins the plot when ready |
| 2026-11-27 | #15730 | Plant the feet in the ZTCF/ZVCF split: GroundedProvider adds per-foot ground weld rows after the hand-club closure so drift and control each carry their own ground reaction |
| 2026-11-27 | #15752 | Plant the feet as reactions in the export's ZTCF/ZVCF hand split (split_provider, split_glyphs) and add MujocoOverlaySource.closure_from_multiplier (Track Z, Z5) |
| 2026-11-27 | #15785 | Pinocchio shaft stations and per-link loads for the Z9 shaft-load split, checked against RNEA at every shaft joint |
| 2026-11-27 | #15745 | Pin that club roll, ball placement, the impact card and the ball flight read the bent chain-shaft tip, not the rigid club root (C4) |
| 2026-11-27 | #15508 | Pin SHAFT_FLEX_DATA cpm against a cited driver frequency source; R/S/X means are 14/22/29 cpm high, recorded as strict xfail pending a refit (C19) |
| 2026-11-27 | #15440 | Native viewer export: opt-in showpiece lighting for the MuJoCo scene (--lighting showpiece or --lighting-settings PATH) from a validated settings file; display only, default studio look unchanged |
| 2026-11-27 | #15430 | Opt-in flight inset for native flight clips: side profile and plan view of the ball flight, revealed with the tracer, placed clear of the panels and HUD |
| 2026-11-27 | #15405 | Opt-in face roll calibration mode that sets the club head roll from the design loft at address |
| 2026-11-27 | #15406 | Opt-in club head seat that draws the head with its sole where the shaft axis meets the ground |
| 2026-11-27 | #15414 | Opt-in club face score lines and face colour of the drawn head (club_face_marking) |
| 2026-11-27 | #15792 | Open-loop replay horizon search backward from impact (D2): earliest start whose open-loop delivery keeps face, path and head speed within tolerance, with a non-contiguous check |
| 2026-11-27 | #15438 | Flight inset is not drawn on a clip too short to show the flight (impact-window clips), so it no longer hides the clubhead |
| 2026-11-27 | #15504 | No contact draws no ball flight: the factors panel and the flight share one contact verdict; a failed strike placement records the address-ball fallback. |
| 2026-11-27 | #15756 | Native viewer: --segment-shading-part shades the segments by the ZTCF drift, ZVCF control or total section loads (feet planted, hands re-solved) with a HUD note (Track Z, Z4b) |
| 2026-11-27 | #15461 | Native viewer exporter request schema derived from its parser, with group maturity and path sandboxing, describe and validate functions; shaft options listed as bundle-build stage (G7, C11) |
| 2026-11-27 | #15467 | Native viewer exporter describe and validate exposed through the agent capability layer: MCP tools on ud-sim-mcp and REST /tools/agent-sim-run/native-export/* with remote-mode Bearer auth (G8) |
| 2026-11-27 | #15517 | Native viewer export: shared prepare_shot, shot-shape club roll, public aim paint, near-plane clip for tracer lines, spin axis in the flight report, and GolferPlayback scene hooks for the live playback overlays |
| 2026-11-27 | #15769 | Native viewer export: --force-part {recorded,total,ztcf,zvcf} draws one ZTCF/ZVCF case's net planted-foot ground reaction at its centre of pressure in the hand case colour, keeping only that case's force kinds (Z4c) |
| 2026-11-27 | #15718 | Native viewer export draws the ZTCF/ZVCF hand forces of both hands with part views (ZTCF, ZVCF, total, tip to tail), torque arrows and a drawn colour key |
| 2026-11-27 | #15418 | native viewer export: a rendered frame on the exact contact instant (HUD, panel and tracer count from it, held N frames in the impact window) and a directional sun that lights the far ground |
| 2026-11-27 | #15509 | Native viewer export: a chain shaft draws its links and head on their own bodies in the plain MeshCat scene, and the hands close-up reads the club-body grip, not the bent tip link (C4) |
| 2026-11-27 | #15483 | Native flight export reports roll and total after the carry from the existing sg_runout_v1 flat-fairway model (HUD, inset ground track, manifest), labelled as a model assumption (#15443) |
| 2026-11-27 | #15779 | Native export writes a schema-versioned model card (replay kind, fit error, golfer, club and shaft, shot setup, impact model, each tagged measured, fitted, assumed or unknown with its source) into every clip manifest (E2) |
| 2026-11-27 | #15401 | Native export: optional fixed-size impact factors panel, frozen at impact and kept to the end of the clip |
| 2026-11-27 | #15453 | Native export: opt-in --shot-shape {straight,draw,fade} solves the club roll in the hands from the flight model, with a Setup HUD line |
| 2026-11-27 | #15484 | Native export: opt-in --hole-view writes a plan-view hole still of the flight (fairway, green, trace, landing, carry) reusing golf_environment |
| 2026-11-27 | #15469 | Native export: model smash factor row on the impact card and factors panel, --distance-unit/--speed-unit flags, unit names in the flight manifest |
| 2026-11-27 | #15790 | native export: model card drawn on request in the clip (--model-card-panel, off by default; E2) |
| 2026-11-27 | #15424 | Native export: a kinematic replay (all efforts zero) draws no effort or contact force vectors unless asked, with a HUD note |
| 2026-11-27 | #15410 | Native export: --impact-factors flags, live pre-impact mode and the closest approach, no contact label of the impact factors panel |
| 2026-11-27 | #15426 | Native export ellipsoids: per-point display scale, nested alpha and minimum semi-axis settings so every point shows both kinds |
| 2026-11-27 | #15420 | Native export ellipsoids are evaluated at the pose of the frame they are drawn on (they were read at the source state of the same index), a feed that cannot follow a clip is refused, and long HUD lines wrap to the frame width |
| 2026-11-27 | #15421 | Native export: ellipsoid values move from wrapped HUD rows to a compact side panel opposite the impact factors panel |
| 2026-11-27 | #15799 | Native export draws the chain shaft's internal bending moment or shear at each shaft joint (--shaft-loads, --shaft-loads-part; Z9c) |
| 2026-11-27 | #15433 | Native export: carry label returns on the 2x2 grid tile (suppressed only where the flight inset is drawn); Impact Parameters reasons wrap instead of ending in an ellipsis |
| 2026-11-27 | #15402 | Native export: ball flight playback from the swing's own impact state (model prediction) and validated tracer settings |
| 2026-11-27 | #15411 | Native export: --ball-flight draws the model-predicted ball flight with a shot tracer, holds the clip until landing; wide down_the_line_flight view |
| 2026-11-27 | #15455 | MuJoCo render applies a textured garment colour once: the material rgba is white and the texture carries the colour |
| 2026-11-27 | #15387 | MuJoCo native export shades a skinned body by segment axial load: skins cut per segment, load alias, hair and face details kept |
| 2026-11-27 | #15408 | MuJoCo hand mobility and capacity ellipsoids agree with Drake and Pinocchio again: the mobility closure is a rigid weld where the grip sites are apart, and torque limits are paired with their own degrees of freedom (acceleration- and force-capacity ellipsoids were computed with 24 of 44 limits on the wrong joint) |
| 2026-11-27 | #15470 | Monolith register rows for physics_engine.py and native export core.py match their line counts on main |
| 2026-11-27 | #15532 | Model Explorer: waiting on a results load polls its state, so a load that finished before the wait began no longer stalls until the timeout |
| 2026-11-27 | #15519 | Model Explorer: Qt-free Shot card rows (impact factors, carry, total, apex, side) computed through the exporter's shared shot preparation, with units and no-contact handling |
| 2026-11-27 | #15526 | Model Explorer playback opens behind the golfer (default_view setting) and behind views can aim along the ball-to-feet midpoint line |
| 2026-11-27 | #15528 | Model Explorer live playback draws the export's ball at address, ball flight with straight/draw/fade shot shape and finish aim line (Ball, Ball flight, Aim line, Shot controls; flight off by default and computed only when checked; disabled with the reason without the Rust flight wheel) |
| 2026-11-27 | #15520 | Model Explorer: live ball overlay module (ball at address, background flight trace per shot shape, finish aim line) reusing the exporter's shot preparation; flight solved only on request |
| 2026-11-27 | #15533 | Model Explorer behind views now centre on the run's ball-to-feet midpoint, computed during the background load |
| 2026-11-27 | #15422 | Landing readability in the wide flight clip: optional ground track, drop line and carry label (settings in flight_tracer_settings.json) |
| 2026-11-27 | #15719 | Kinetic match solves the passive flexible-shaft rows before allocating the applied torques (Z6b) |
| 2026-11-27 | #15728 | Kinetic match: shaft_source reference keeps the measured shaft bend and reports the shaft rows' torque mismatch instead of writing it as an effort (Z6c) |
| 2026-11-27 | #15784 | Kinetic match over REST (POST /tools/agent-sim-run/kinetic-match) and the MCP tool kinetic_match, both delegating to run_kinetic_match, the function the CLI calls (D10) |
| 2026-11-27 | #15464 | Kinematic shaft-bend fit: solve chain-shaft bend coordinates so the club head markers match while the shaft markers stay matched (C10) |
| 2026-11-27 | #15434 | Impact panel shows the full failure reason, wrapped |
| 2026-11-27 | #15415 | Impact card reads toe and high along the head's own heel-to-toe and crown axes, not axes across the shaft (34 deg off on the driver) |
| 2026-11-27 | #15412 | Impact card reads the club where its face reaches the ball (pre-contact fit, not a sample early or across the strike) and keeps its target line when the drawn head roll changes |
| 2026-11-27 | #15739 | Impact card and flight read the contact state from samples before the recorded strike, so club path no longer steps when the ball moves forward |
| 2026-11-27 | #15716 | Hands' club load (ZTCF/ZVCF split) excludes the hand solids welded into the club body; chain clubs pass the partition mass check |
| 2026-11-27 | #15436 | Grid exports place the impact panel in one tile's corner at HUD text size and keep the carry label inside its tile, off the golfer (settings in impact_factors_settings.json and flight_tracer_settings.json) |
| 2026-11-27 | #15456 | Golf environment tile: wrap ground triangle soups as faces so pyqtgraph draws them; declare pyqtgraph and PyOpenGL in gui-tools |
| 2026-11-27 | #15457 | Golf environment: shots CLI that computes model flights through the exporter and writes the hole figure |
| 2026-11-27 | #15449 | Golf environment: model shots on a hole, headless hole figure |
| 2026-11-27 | #15374 | Docs and the tour_average_driver preset name the marker placement review generically, with no capture-system name; Add marker attachment seeds from the marker placement review and the dropped marker list to the tour_average_driver subject preset (marker_seed_overrides, dropped_markers); the default build is unchanged |
| 2026-11-27 | #15437 | Ball flight: the flying ball is shaded as a lit sphere (settings ball_shading in flight_tracer_settings.json; off gives the flat disc) |
| 2026-11-27 | #15428 | Flight inset plot geometry: profile and plan plots sharing a down-range scale, curve fitted inside by construction (not drawn yet) |
| 2026-11-27 | #15714 | Flexible shaft is passive in the force adapters: shaft springs and dampers enter the Pinocchio and MuJoCo bias (drift, ZTCF) and the MuJoCo allocator no longer actuates the shaft (Track Z, Z6a) |
| 2026-11-27 | #15795 | Flex sweep records the shaft chain shape at impact in a shared club frame (shapes key in flex_sweep.json); the flex comparison sheet draws lead and droop centrelines per flex with a deflection exaggeration setting (C5b) |
| 2026-11-27 | #15487 | Feature-parity registry: exempt entries for the setup wizard, the pose subscriber demo and the sibling-repository tiles (with capability migration rows) replace the test allow-list; native export entry notes the Model Explorer Export Clips dialog. |
| 2026-11-27 | #15478 | Feature parity registry: add the golf environment tile (gap) and record the native viewer exporter as a web gap with its REST describe and validate surface |
| 2026-11-27 | #15740 | Exporter colour key names tension and compression shading in their colours instead of hex codes in the HUD |
| 2026-11-27 | #15753 | Export hole still draws the --dispersion-traces samples thin beneath the shot; the shot_dispersion_cli --hole still emphasises the nominal (base setup) shot over its samples; warn when no requested view shows the sample traces |
| 2026-11-27 | #15754 | Export clips: the flying ball is drawn at least 5 px in radius (min_ball_radius_px) and the grid impact panel text scales with tile height (grid_font_tile_fraction, 16 px floor) |
| 2026-11-27 | #15746 | Export clips draw all dispersion sample flights thin and translucent beneath the nominal tracer on the wide view, with the carry and side spread in the HUD (--dispersion-traces) |
| 2026-11-27 | #15481 | Export Clips dialog in the PyQt6 Model Explorer: pure request mapping, queue submit and status polling (G11) |
| 2026-11-27 | #15515 | Export Clips dialog generates one collapsible control group per request-schema group and pre-fills bundle and swing from the loaded run (G6) |
| 2026-11-27 | #15465 | Export camera flags --camera-lookat, --camera-height and --camera-distance; default look-at height moved to a settings file |
| 2026-11-27 | #15407 | Mobility and force ellipsoids on the skinned golfer: wrist points sit on their specification frames (lead wrist was drawn 1.07 m away), the clubhead is a selectable point, unknown point bodies are rejected, and --ellipsoid-color-by kind tells mobility from effective mass (off by default) |
| 2026-11-27 | #15413 | Ellipsoid feet group resolves both feet from contact spheres; empty point groups now raise ValueError |
| 2026-11-27 | #15432 | Driver head: rounded body (Taubin, face pinned) and a blended hosel that reaches the heel and meets the shaft tip; face frame, seat, mass unchanged |
| 2026-11-27 | #15417 | Draw a slim tee from the ground to a lifted native-export ball (visual only, settings in ball_tee_settings.json) |
| 2026-11-27 | #15510 | Down-the-line views put the camera behind the golfer on a line midway between the ball and the feet at address (configurable fraction, per bundle) |
| 2026-11-27 | #15681 | The grip-roll wording guard treats the yearly development log archives as history, like DEVELOPMENT_LOG.md, so archiving log entries no longer fails it. |
| 2026-11-27 | #15798 | D2: MuJoCo same-input adapter and horizon CLI for the open-loop replay horizon search |
| 2026-11-27 | #15802 | D2: a diverged open-loop replay is a failed horizon candidate with a reason; the horizon command defaults to a cross-engine replay and flags a self-replay as exact by construction |
| 2026-11-27 | #15381 | Cut MuJoCo skins into one piece per segment with straightened borders (body_skin_pieces) |
| 2026-11-27 | #15479 | Cover the remaining models.yaml launcher tiles in the feature-parity registry (E9) |
| 2026-11-27 | #15394 | Decorative ball of a replayed swing is drawn where the face centre passes (strike placement, settings in model_appearance/ball_strike_settings.json); impact card reads the strike point where the travelling face meets the ball |
| 2026-11-27 | #15674 | Label every native-viewer clip (HUD and manifest) as kinematic replay, feedback-tracked dynamics, open-loop dynamics or unknown replay mode (D3) |
| 2026-11-27 | #15458 | C6: validate the chain shaft against Euler-Bernoulli statics, flex clamp frequencies, RK4 stability, energy and Saint-Venant torsion |
| 2026-11-27 | #15789 | C5 flex comparison sheet: every flex's ball flight overlaid on a side and plan view with a head speed, ball speed, carry, side and face table; the sweep now stores flight series (club_fitting --comparison) |
| 2026-11-27 | #15783 | C23: apply_shaft_chain re-attaches the shaft markers to chain link 0 (ClubheadShaft frame) so a bend past joint 0 no longer carries them with the head |
| 2026-11-27 | #15797 | C18: the full-body chain run's near-impact bend rise is the bend vector turning through zero under real loads (butt Newton check within 0.33 of 43 N m, ball not in the window); new bend_rate_check flags a bend faster than one mode at the rated frequency can reach, so a peak is load-checked before it is quoted |
| 2026-11-27 | #15472 | Bound the combined per-plane shaft-bend tip slope, not each shape amplitude, in fit_shaft_bend |
| 2026-11-27 | #15738 | Ball position in the stance: sweep CLI reporting impact factors, flight and straight club roll per ball position |
| 2026-11-27 | #15423 | Ball flight marker is depth-tested per pixel, so the club hides the part of it that is nearer the camera |
| 2026-11-27 | #15758 | B1: dispersion sample/nominal key on clips and hole stills, sample traces cut at the hole bounds, nominal-only hole still when no sample flies |
| 2026-11-27 | #15476 | Asynchronous native viewer export: native_export_run queues a validated request and returns a job id, native_export_status reports the state and clip manifest, over REST and MCP (G8) |
| 2026-11-27 | #15192 | ADR-0057 amendment: shared hand_backends interface, registry API and conformance contract |
| 2026-11-27 | #15441 | Add opt-in club roll in the hands and ball position shift to the native viewer export |
| 2026-11-27 | #15507 | Add a dispersion-on-the-hole still (--hole, --hole-preset) to the shot dispersion CLI |
| 2026-11-27 | #15288 | Skinned human hand visual backend: MakeHuman CC0 rig and weights, hierarchical LBS, shared curl-to-contact posing, EGL evidence renders.; Skinned human hands selectable on the golfer's club, squared to the clubface (subject.hand_visual_backend); Spec revision that moves the golfer's wrist joints to the skinned hands' wrists; skinned club hands cut and capped at the wrist; Arm refit that returns the club to its pose after the wrist joints move to the skinned hands, with optional trunk coordinates; Arm scale estimated from capture marker distances with stated skin-to-joint offsets; Draw the forearm as one continuous tapered shape across its rotation joint, so the golfer no longer appears to have two elbows; Size the forearm's wrist end from the skinned hand's wrist when the skinned hands are drawn; Rest the trail palm on the lead thumb: owner trail cross angle, thumb contact check; Skinned hand: palm fold joint so the trail palm closes on the lead thumb; Skinned hand: typed landmarks and joint frames export for the other hand tracks; Arm refit takes posture targets; address posture is a neutral lumbar joint with a slight thoracic bend; Knuckle sideways range as a setting (off by default): a bent knuckle's sideways swing is held to a range that shrinks with flexion; Thumb joints no longer bend back past straight on either hand: lower limit of the second thumb joint 0 (was -10), floor checked on the posed bones; Trail forefinger is a trigger finger, held apart up to 30 degrees and brought back until its tip seats; Trail thumb set 40 degrees to the target side of the shaft (was 20) |
| 2026-11-27 | #15147 | Calibrate MyoHand anatomical contact solver, bilateral mirroring, skeleton JSON export, and 74% Z-buffer framing |
| 2026-11-27 | #15139 | HRG-GB1b: per-hand shaft roll on grip attachment via apply_shaft_roll and cross-engine parity. |
| 2026-11-27 | #15132 | Local desktop API app requires the launcher capability token on API requests |
| 2026-11-27 | #15136 | HRG-GB5b: offline grip-loss evaluator with configurable hysteresis and committed-series prediction reports. |
| 2026-11-27 | #15137 | HRG-GB2 engine-free flat-hand curl builder and build receipt stacked on GB-1 GripSpec; HRG-GB3 palm wrap, thumb press, trail overlap/interlock/ten-finger linking, golden checksums |
| 2026-11-27 | #15133 | HRG-GB1: versioned engine-free GripSpec, GripPose projection, force/contact providers, ADR-0057 Proposed addendum. |
| 2026-11-27 | #15357 | Pragmatic Programmer review 2026-11-20 of grip epic #15122: three curl-to-contact solvers, grip_build unconsumed with drifted copies; pathways proposed to the Board (docs only) |
| 2026-11-27 | #15352 | Fleet Critic 2026-11-20: grip epic critique (builder capsule clearance uses max not min; grip-loss shear estimate drops axial pull; near-circular null result). |
| 2026-11-27 | #15119 | Record the reviewed GAAI policy-test retirement for merge-group CI; Remove the retired vendored GAAI framework tree, its launcher and slash commands; .claude/ is now the canonical agent configuration root |
| 2026-11-27 | #15110 | Prune dead testpaths/LEGACY_SRC_TEST_DIRS, enable green tests/* suites in unit-test-gate, and enforce unrun suite exclusions (#15106) |
| 2026-11-27 | #15157 | Guard drain_process_streams against infinite MagicMock readline loops in launcher pipe drains |
| 2026-11-27 | #15168 | Guard pytest makereport and teardown against leaked os.name patches |
| 2026-11-27 | #15167 | Restore per-workflow Docker CI concurrency groups and per-run image tags in docker-smoke (fix-forward). |
| 2026-11-27 | #15162 | Wave-0 budget expiry cohort closure tests; confirm gates past 2026-11-30. |
| 2026-11-27 | #15163 | Close #15022 — conformance template registry test after #15073 landed FastMCP |
| 2026-11-27 | #15170 | Align two_window_fit pelvis-yaw metrics with replay_metrics (NaN when unmeasured). |
| 2026-11-27 | #15171 | Document --shooting-fit as pelvis ILC passes; add --pelvis-ilc-passes alias. |
| 2026-11-27 | #15178 | Prefix-fit returns NaN and fail-closed acceptance when terminal markers or pelvis-yaw are unmeasured. |
| 2026-11-27 | #15172 | Pelvis yaw error pct uses a fixed 90° reference; G1 5% gate is 4.5°. |
| 2026-11-27 | #15160 | Archive run-102 evidence with source-path probes and script early exit. |
| 2026-11-27 | #15173 | Archive native evidence run 101 with manifest and script early exit. |
| 2026-11-27 | #15078 | Align GATES.md with AcceptanceGates, disambiguate A..G order, and add --pelvis-ilc-passes |
| 2026-11-27 | #15088 | Guard cross-repo humanoid_character_builder imports, update anthropometrics docs, distinguish intrinsic-XYZ vs Drake RPY, and document 6 Hz apply_filter default |
| 2026-11-27 | #15159 | Pin Dempster/Zatsiorsky coarse-table masses; drop legacy segment_name_map footgun. |
| 2026-11-27 | #15156 | Document strokes-to-green MDP scope and distinct Broadie shot-pattern putting curve versus SG logistic; add #15013 regression tests. |
| 2026-11-27 | #15060 | Pin-only strategy view labels expected strokes to the pin cell, not the green |
| 2026-11-27 | #15084 | Reconcile ball-flight, aerodynamics, and impact-model docs/metadata with runtime physics, local temperature, rotational friction mass, and illustrative presets |
| 2026-11-27 | #15580 | Bind trunk evidence migration to the input bundle embedded source spec and record lineage hashes. |
| 2026-11-27 | #15576 | Report unavailable instead of a perfect 0.0 for empty-mask tour metrics (strict-JSON null at persistence), and refuse all-invalid captures. |
| 2026-11-27 | #15578 | Step-size convergence now rejects non-finite q/qd and supports an opt-in qd tolerance; default q threshold unchanged (#14756 P7) |
| 2026-11-27 | #15602 | render_best_matches binds each ledger row to the verified input hashes and rejects a same-engine wrong-run ledger; SUMMARY records the binding (#14756 P3) |
| 2026-11-27 | #15594 | Preserve original tracking targets and clocks separately from same-input rollout evidence. |
| 2026-11-27 | #15613 | Label supplied-pose parity reports as forward kinematics in JSON and Markdown; preserve unspecified operations for legacy reports and state replay and physical-acceptance limits |
| 2026-11-27 | #15587 | Bind parity-report candidate fingerprints to full candidate provenance and array evidence. |
| 2026-11-27 | #15373 | Drake/Pinocchio tree-equivalence CI fixture: DOF/floating-base order, inertia frames, gravity, damping, wrenches, ADR-0059 coupling and the #10350 negative. |
| 2026-11-27 | #15165 | Cross-engine replay parity reports use aligned marker trajectories, not aggregate RMSE deltas. |
| 2026-11-27 | #15176 | Record first green scheduled CI Optional Stack after launcher processes fix (#15089) |
| 2026-11-27 | #15158 | Refresh Optional Stack runbook and CI contract tests with Nov 2026 scheduled-run evidence |
| 2026-11-27 | #14999 | Retire Jules push/PR noise workflows and use FLEET_GENERAL_AGENT App credentials for fleet policy gates. |
| 2026-11-27 | #15319 | Unit-test gate runs in three shards; leg two of two was cancelled at its 35 minute limit |
| 2026-11-27 | #15554 | Correct the GS3DX design report: the committed Simscape golfer ships a rigid shaft, and a test pins the claim to the model. |
| 2026-11-27 | #15571 | Preserve smooth CC0 hair shading in shared native-viewer OBJ exports, matching MuJoCo's hair selection |
| 2026-11-27 | #15174 | Regression: 16 anatomical torque-capacity slots are VERIFIED or ASSUMED with rationale.; Wave-0 architecture_budget rows cite issue #15029 via structured issue field. |
| 2026-11-27 | #15850 | Add WP-0 F0 reference baseline documents and test record for BunkerShot3D gaps (docs/bunkershot3d/baselines/) |
| 2026-11-15 | #15118 | Desktop UI sends the launcher capability token on backend API requests through one shared fetch helper |
| 2026-11-15 | #15116 | Local API app applies the shared allowed-host policy |
| 2026-11-15 | #15114 | Fail closed on per-crate maturin build errors in Dockerfile and enforce in check_dockerfile_contracts.py. |
| 2026-11-15 | #15109 | Scope tests/unit/conftest.py engine MagicMocks to tests/unit and guard OpenSim dynamics parity (#15108) |
| 2026-11-15 | #15113 | Fix broken repo paths in curated testing, architecture, and manual docs and enforce in check_spec_paths.py. |
| 2026-11-15 | #15102 | Join or retain retiring BinderThread and CameraWorker instances until Qt finishes thread teardown so Capture Rig preview never aborts in ~QThread. |
| 2026-11-15 | #15099 | Isolate sidekick sys.modules and sys.meta_path state across overlay tests (#15097) |
| 2026-11-15 | #15092 | Drain child output streams before transitioning ManagedProcess exit state and exposing exit_code |
| 2026-11-15 | #15090 | Align SPEC Section 4 G(x)u control input notation, launcher manifest tile honesty, and ch10 canonical ZVCF call |
| 2026-11-15 | #15072 | Restore UdAttachmentManifestMixin so rejected file_upload clears dedup SHA and retry sends WebSocket again; re-add reject-then-retry regression tests.; Reconcile SG putting logistic with registry; require launch-monitor length units; document green-terminal expected strokes scope; wire chat file-upload rejection to WebSocket errors and release dedup manifest on reject. |
| 2026-11-15 | #15083 | Inscribed friction cone + Euclidean projection, floating-base RL obs/action dimensions, inertia-coupled opt-in domain randomization, offline GAIL honesty, and documented WBC/learning defaults |
| 2026-11-15 | #15082 | Recompute candidate AcceptanceGates from stored metrics, catch unanchored host paths, and ratchet ledger counts. |
| 2026-11-15 | #15120 | Honest candidate acceptance flags and fail-closed gates_imply_accepted guard (#14935) |
| 2026-11-15 | #14850 | Redact host/home literals in batch 5 docs and add shell placeholder regression test |
| 2026-11-15 | #14849 | Parameterize remote evidence runners and finish batch 3 host redaction |
| 2026-11-15 | #15100 | Guard NP-09 lexical test against collated changelog fragment removal |
| 2026-11-15 | #15098 | Headless Qt/matplotlib teardown after each test and MuJoCo offscreen renderer release (#14310) |
| 2026-11-15 | #15089 | Preserve running_processes fallback in LauncherService.get_running_processes when list_processes is auto-mocked |
| 2026-11-15 | #15076 | Add HILL_MTU drive mode to 3DOF FTLE study with matched nominal excitation and four-mode receipt. |
| 2026-11-15 | #15075 | ML-WS-5 MuJoCo corpus run receipt, manifest-verified loader, and CI evidence |
| 2026-11-15 | #15086 | Bump dnspython to 2.9.2 and tornado to 6.6.1; remove stale tornado pip-audit waivers. |
| 2026-11-15 | #15077 | Regression-test address reserve share; wire study allow_implausible and OS-9 asset gate |
| 2026-11-15 | #15085 | Ratify ADR-0061 realtime provider split ruling, replace sunset_date with adr_ruling in shadow_modules.yaml, and verify ADR references |
| 2026-11-14 | #15096 | Fix SwingMetricsMixin test harness after velocity delegation and add unit marker (#15095) |
| 2026-11-14 | #15094 | Guard NP-05 lexical test against collated changelog fragment removal (#15093) |
| 2026-11-14 | #15052 | SCI-10/12/13/14: shaft FEM scope docs, pendulum inertia param, static-opt cost, spatial ordering |
| 2026-11-14 | #15054 | Hill f_v zero beyond Vmax; exponential activation substeps for mocap dt |
| 2026-11-14 | #15056 | SO(3) quat_inverse_distance (relative-quaternion angle), interpolated ball-flight ground landing |
| 2026-11-14 | #15051 | Align rigid-body off-center COR impulse with validator budget via club torque; solver integration test. |
| 2026-11-14 | #15053 | Use transverse spin in Magnus/lift magnitude; document frame and parity fixtures (#15042). |
| 2026-11-14 | #15049 | Evaluate constrained per-actuator columns at measured (q, v) with ZTCF baseline |
| 2026-11-14 | #15048 | Fix turf contact impact: joule energy loss, receding guard, coupled friction-spin; release-safe mass/radius validation |
| 2026-11-14 | #15069 | Quantize spatial model canonical hashes for cross-runtime manufactured authority parity, regenerate publication evidence, and re-pick optional-stack shooting defect floor after #14227 gravity alignment. |
| 2026-11-14 | #15074 | Wave 0.1: independent triage of 67 budget exceptions that expired 2026-11-30 (measured sizes, regression tests). |
| 2026-11-14 | #15073 | Agent API v1 conformance CI and FastMCP migration for ud-sim-mcp |
| 2026-11-14 | #15061 | Expose ZTCF and golf-simulator golden capabilities via sim_run with REST/MCP parity and 64 KiB artifact spill. |
| 2026-11-14 | #15079 | Align ZVCF user-manual formulas, _dynamics_interface q-shape docstring, and chapter 64 OpenSim geometry link |
| 2026-11-14 | #15080 | Update user-guide install/launcher/examples docs, knowledge pack includes, and root README CLI/engine documentation for #15016. |
| 2026-11-14 | #15063 | Link tile help to AffineDrift theory; register six provisional core calculations and dedupe registry blocker ids |
| 2026-11-14 | #15037 | Fail-closed motion-matching gates; archive run-102 evidence script with restore ref. |
| 2026-11-14 | #15035 | URDF/MJCF converter preserves joint and visual rotations; Simscape translation import matches export header. |
| 2026-11-14 | #15036 | Fix Dempster/Zatsiorsky segment mass expansion and C3D export placeholder (part a) |
| 2026-11-14 | #15025 | Fix WBC zero torques with contact and hierarchical task enforcement |
| 2026-11-14 | #15026 | Correct putting slope rolling (5/7 g), unify stimp friction, impact club spin, flight spin sign docs, Rust air temperature K |
| 2026-11-14 | #15081 | Track WSL/MATLAB/Docker child lifecycles, surface fast-fail stderr diagnostics without false Running state, log observer errors via narrow_catch, and add container naming/PID labels, port avoidance, stop-on-close, and startup orphan sweep. |
| 2026-11-14 | #14956 | Managed local child-process lifecycle; concurrent stdout/stderr drain avoids pipe deadlock (Refs #14949). |
| 2026-11-14 | #15004 | Wire UD_REQUIRE_ENGINES makereport hook and fail-closed JUnit floor |
| 2026-11-14 | #15007 | MuJoCo/Pinocchio gravity-only shims, MuJoCo export definition_version, motion_matching export_stamp (#14943 follow-on); MuJoCo ZVCF at-state kernels treat tau as nv generalized force, not nu actuator ctrl (#15007 review) |
| 2026-11-14 | #14973 | Regression tests for MuJoCo nu==nv control-at-state and pendulum counterfactual exports |
| 2026-11-14 | #15005 | State-aware counterfactual defaults, simscape lifecycle, putting control (#14943 follow-up) |
| 2026-11-14 | #14961 | EngineManager reloads LOADED engines; cleanup resets status (#14942). |
| 2026-11-14 | #15017 | EngineManager reloads LOADED engines; cleanup resets status and closes active engine (#14942). |
| 2026-11-14 | #14959 | AIP JSON-RPC stubs return not_implemented; capabilities self-check (#14940). |
| 2026-11-14 | #14966 | MuJoCo canonical I/O: preserve imported qacc and data.time on round-trip; Wire canonical-v2 get/set on BasePhysicsEngine; checkpoint engine_type guard |
| 2026-11-14 | #15038 | JaxSim canonical-v2 round-trip; rename velocity constant to SPATIAL_WRENCH_REPRESENTATION |
| 2026-11-14 | #14960 | Committed evidence scan calls receipt taxonomy validation; missing fields and conflicts are tested (#14935). |
| 2026-11-14 | #14825 | NP-09 policy input-output sensitivity at stated operating points (#14502) |
| 2026-11-14 | #14834 | Event-relative time normalisation (101-point resampling) between named swing events |
| 2026-11-14 | #14836 | GM-3 Cheetham X-factor stretch and kinematic sequence (#14426) |
| 2026-11-14 | #14837 | GRF and COP observability, event-anchored peaks, and normalisation contracts (GM-2). |
| 2026-11-14 | #15062 | Add Hill MTU joint actuator (agonist/antagonist, compliant tendon, linearisation API). |
| 2026-11-14 | #15059 | ML-WS-4 native MuJoCo episode corpus generator, manifest hashes, and CI fixture |
| 2026-11-14 | #15066 | NSX-98: document A(t)/B(t) assembly in derivative conformance harness |
| 2026-11-14 | #15068 | NSX-95 campaign catalogue, JSON strategy mirror, first toy matched-CHS campaign |
| 2026-11-14 | #15067 | NSX-94: commit cross-engine co-contraction trade-off evidence JSON and validation harness |
| 2026-11-14 | #15065 | R9c: catalog MATLAB R2025b appearance acceptance as deferred; extend headless export and MATLAB consumer contract tests. |
| 2026-11-14 | #15064 | Verify hip adduction and rotation torque capacities from Swake 2026 and Gonçalves 2021. |
| 2026-11-14 | #14929 | Interim 30-day realtime shadow ledger sunset (#12046) so hygiene tests pass pending Tools migration |
| 2026-11-12 | #15057 | README onboarding: venv-first install, toolchains, ud-sim, engines, layout tree. |
| 2026-11-12 | #15031 | Renew or delete 67 budget exceptions expiring 2026-11-30 (Wave 0 #15028). |
| 2026-11-12 | #15032 | Re-bootstrap pip with ensurepip before force-overlay-parity engine installs (#15027). |
| 2026-11-12 | #15033 | Label injury spinal-load heuristics honestly; disclaim unvalidated screening bands. |
| 2026-11-12 | #15024 | Fix OpenSim IAA gravity sign and moment-arm mapping; MuJoCo constraint-consistent control acceleration; minor docs/dead code |
| 2026-11-12 | #14957 | Agent control stubs return honest not_implemented results (#14939). |
| 2026-11-12 | #14828 | NP-05 benchmark localized edit vs constrained fine-tune (#14480) |
| 2026-11-11 | #15023 | Register ud-sim-mcp console script, generated capability inventory, and Agent API auth docs. |
| 2026-11-10 | #15000 | AIP JSON-RPC stubs return not_implemented; capabilities self-check (#14940). |
| 2026-11-10 | #14962 | BallFlightSimulator reports per-step forces from the Rust integrator with legacy post-hoc path tagged |
| 2026-11-10 | #14995 | Remove default-true success flags on solver and calc outputs with Oracle 1 and 8 AST gates |
| 2026-11-10 | #15001 | Replace simulation boolean soup with lifecycle reducer, stale-socket identity guard, and ordered speed control |
| 2026-11-10 | #14998 | CounterfactualKind/Result, simscape/putting defaults, conformance (#14943 slices 1–4) |
| 2026-11-10 | #14992 | Enforce Tauri Cargo.toml version parity, correct production readiness doc, and add frontend dynamic port resolution |
| 2026-11-10 | #14990 | Typed non-finite failure for syngas water router and canonical lifecycle vocabulary gate |
| 2026-11-10 | #14993 | Wire engine lane guards into nightly, enforce MuJoCo in CI, and remove dead MATLAB job |
| 2026-11-10 | #14986 | Enable UD_AUTO_MARK_BY_DIRECTORY in unit-test-gate and enforce suite marker reach gate in CI |
| 2026-11-10 | #14988 | Tauri BackendState supervisor with ephemeral port and stderr tail (Part of #14951). |
| 2026-11-10 | #14985 | Add per-repo stdlib lifecycle transition kernel and contract tests |
| 2026-11-10 | #14979 | Implement ZTCF RNEA joint reaction contract and honest scope docs |
| 2026-11-10 | #14977 | Enforce required physics engine execution, JUnit floor checks, and JaxSim heavy test lane |
| 2026-11-10 | #14967 | Simulation lifecycle reducer with runId and stale-socket guard; Simulation WS error frame handling and isPaused reset on stop (Part of #14950). |
| 2026-11-10 | #14981 | Add sharded coverage collection, combination, and per-package ratchet gate |
| 2026-11-10 | #14976 | Fix syngas water unit conversions and router fallback on 60F_14.696psia basis (paired with Tools#6009) |
| 2026-11-10 | #14980 | Add directory-based suite marker inference, opt-out marker, gate selectability summary, and audit utility (Part of #14947, Part of #14934) |
| 2026-11-10 | #14963 | Workspace synchronous optimization returns explicit synthetic placeholder; RECEIPT registration refused for synthetic results |
| 2026-11-10 | #14974 | \ Marker IK exposes convergence status,reports NO_MARKERS and NaN RMS for empty frames,and routes LM with finite bounds to TRF\ |
| 2026-11-10 | #14972 | Make coverage truth explicit in CI summary and remove dead cov-fail-under flags |
| 2026-11-10 | #14958 | Simulation WS error frame handling and isPaused reset on stop (Part of #14950). |
| 2026-11-10 | #14954 | Make architecture and file-size budget expiry evaluation deterministic |
| 2026-11-10 | #14953 | ZTCF: guard multi-body misuse of compute_ztcf_forces; double-pendulum regression (#14944, Part of #14934) |
| 2026-11-10 | #14923 | Document CI Optional Stack slice 1 (Pinocchio gravity) and add runbook contract tests |
| 2026-11-10 | #14924 | Contract tests: Bruno B2, Pearcy P1, Hosea G1 provenance flags (#12737) |
| 2026-11-10 | #14930 | NSX salvage tracker: unit receipts for merged NSX-22/NSX-24 rows on main (#13604) |
| 2026-11-10 | #14933 | Redact fleet host and home literals batch 4 recovery |
| 2026-11-10 | #14926 | UD docs and CI contract tests reaffirm PR size is advisory only (Dieter 2026-11-06) |
| 2026-11-10 | #14925 | NSX-04 verification status doc plus registry inventory contract test |
| 2026-11-10 | #14931 | Align realtime shadow-ledger sunset_date with Q4 baseline and validate against UTC date (#14928, #12046) |
| 2026-11-10 | #14921 | Explorer contract: engine-tagged playback archives and per-engine MP4 distinctness test (#12878 workstream C) |
| 2026-11-09 | #14920 | Correct SHOW-A10 evidence provenance manifest and summary attribution without regenerating artifacts |
| 2026-11-08 | #14916 | CI: qualify job-specific checkout depth, transfer budgets, and sparse-state regression contracts |
| 2026-11-08 | #14914 | Assets: selective LFS policy, source-asset inventory contracts, and fail-closed hydration verification |
| 2026-11-08 | #14912 | Research artifacts: checksum-bound durable storage contracts and evidence policy |
| 2026-11-08 | #14910 | LIFT-6: OpenSim lift composition, 80-muscle count, and static hold contracts |
| 2026-11-08 | #14908 | Preserve #14733 proposal durable change-history evidence across normal change-fragment collation and log archival |
| 2026-11-08 | #14901 | Point driver motion-matching smoke to canonical capture-fit spec (full_body_spec_anthro_driver_capture.json) and align anthro_driver receipt base_spec_file metadata |
| 2026-11-08 | #14890 | SHOW-A19: re-characterise wrist and scapula ROM from evidence and evaluate option (c) address reachability |
| 2026-11-08 | #14900 | SHOW-A10: styled full-swing render evidence and summary comparing improved model against baseline |
| 2026-11-08 | #14888 | Proposal (write-up only): #13560 OpenSim net-moment gap - recorder inconsistency finding, conditioning math, options |
| 2026-11-08 | #14898 | Build the D51 reference from the Drake IK q_track migrated onto the v2 spec, keeping the observed face at impact and the hand closure inside the 5 mm gate (step 2) |
| 2026-11-08 | #14824 | NP-07 loop-constraint projection of policy output (grip loop, diagnostic) (#14500) |
| 2026-11-08 | #14839 | NP-02 demonstration fixture and behavior-cloned 64x64 MLP baseline (#14477) |
| 2026-11-08 | #14899 | physics_spec_sha256 and the saved-comparison receipts compare floats at a canonical precision (12 significant digits, 1e-12 absolute) so BLAS/libm last-bit drift cannot move them (owner option A) |
| 2026-11-08 | #14902 | Grip Contact: verify MuJoCo and OpenSim net-moment parity gap closure and remove strict xfails |
| 2026-11-08 | #14907 | OSL-19: grip closure contracts and OpenSim reach hook on back-squat bundles |
| 2026-11-08 | #14903 | OSL-17: put back-squat bar on BackTop high-bar rack, verify lead-in settle and whole-window OpenSim Hicks and marker gates |
| 2026-11-08 | #14904 | OSL-15: verify bar-load balance in IK provenance (combined CoM over mid-foot) on back squat barbell and source bundles |
| 2026-11-08 | #14909 | LIFT-5: four-engine bar path parity contract and tests covering MuJoCo, Drake, Pinocchio, and OpenSim |
| 2026-11-07 | #14886 | SHOW-A18: ROM diagnostic decomposing A2 trail-wrist excursions against pre-A2 capture and G2 options |
| 2026-11-07 | #14883 | SHOW-A20: refit capture club pose per trail-grip option removing copy-grip bias |
| 2026-11-07 | #14877 | Refs #11745: Add reproducible back-squat trajectory metrics and sourced comparison limits |
| 2026-11-07 | #14882 | SHOW-A21: evidence-based grip guards (dorsal separation >= 90 deg and trail V-offset bound in [-75, 75] deg grounded in biomechanical literature and tour data) |
| 2026-11-07 | #14880 | Key-frame PNG writer and grip-clock inset helper for styled renders (SHOW-A10) |
| 2026-11-07 | #14878 | SHOW-A9: Refit best-match MuJoCo driver on A7 grip + A8 trunk spec; record candidate receipt and baseline comparison |
| 2026-11-07 | #14875 | Fleet grip guard: PR-tier test that every model and binding reads 15° ± 1° under A7 convention (SHOW-A13, #14738) |
| 2026-11-07 | #14873 | Apply A7 grip roll zero to Drake, Pinocchio, OpenSim and MyoSuite via the shared metric |
| 2026-11-07 | #14869 | SHOW-A11: Validate active MuJoCo spec and grip bindings against A7 grip roll convention (+15 deg neutral) |
| 2026-11-07 | #14832 | Add GM-5 posture, translation, club-at-impact, and Han et al. (2019) GRF pivoting moment metrics. |
| 2026-11-07 | #14863 | Split address-relative and target-line/lab-frame shoulder and hip turn conventions with declared segment proxies and Chu 2010 event reporting (GM-1c). |
| 2026-11-07 | #14865 | Re-zero grip roll to the owner's A7 convention: wrists on top of shaft, + CCW toward target |
| 2026-11-07 | #14788 | Optional-stack CI runs loop_nullspace snapshot vs spatial fixture with real pinocchio |
| 2026-11-07 | #14862 | SHOW-A17: mirror the right arm in full_body_spec_anthro_iron7 and regenerate its two ground-support receipts |
| 2026-11-07 | #14858 | Orient the drawn grip hands from the wrist follower frames: the drawn dorsum shell now lies on the wrist dorsal axis (was 35 deg lead / 75 deg trail off) |
| 2026-11-07 | #14855 | SHOW-A8: v2 lumbar+thoracic trunk into best-match mujoco_driver model with styled render |
| 2026-11-07 | #14856 | Controller synergy audit slice 2: minimum-intervention TVLQR and full-state LQR on the #13837 plant with the seeded discrimination test |
| 2026-11-07 | #14842 | Catalog exact existing regression nodes and merged provenance for six resolved board findings |
| 2026-11-07 | #14852 | B5: the lie spin factor now reaches the ball flight in a B3 table (with_spin on the lie modifiers, spin_factor on the pipeline and landing simulator) |
| 2026-11-07 | #14819 | G2: trail-hand grip option (b15) with explicit 15 deg alpha and widened trail V-offset bound |
| 2026-11-07 | #14827 | Calibrate tour, scratch, 10, and 20 handicap putting skill presets against published reference make-rate tables and validate tour make rates and expected putts against Broadie (2014) |
| 2026-11-07 | #14843 | Reload pinocchio in OpenSim dynamics parity when unit mocks left stubs in sys.modules |
| 2026-11-07 | #14809 | Native viewer export: bootstrap imports and lazy modules so --help works without matplotlib in minimal envs. |
| 2026-11-07 | #14784 | TableShotModel reads the dispersion cell for the shot's lie and the conditions' wind/slope bins (CourseConditions gains wind/slope, default calm/flat); absent wind/slope bins are rejected instead of silently using calm/flat. |
| 2026-11-06 | #14833 | SHOW-B3b: omit ground_model from carry-only dispersion tables and deduplicate runout entry points |
| 2026-11-06 | #14820 | PR changed-line count is advisory-only in CI: warnings, optional size:large label, allowlist; --strict for optional enforcement (RD #4118 parity) |
| 2026-11-06 | #14813 | CI: Lighthouse mobile baseline runs in its own lighthouse-mobile job on d-sorg-fleet-docker (fork-PR guarded, informational) |
| 2026-11-06 | #14823 | NP-08: offline SVD-direction ablation vs high-frequency jitter benchmark (#14501) |
| 2026-11-06 | #14818 | Map X-factor variants to literature families and add publish payload + unit tests (GM-1b). |
| 2026-11-06 | #14768 | Controller synergy audit slice 1: ControllerAuditSpec, #13837 trace adapter and ControllerAuditReport (UCM, TNC fail-closed below 30 trials, null-space gain norm) with an analytic Lyapunov golden |
| 2026-11-06 | #14802 | OSL-14 scoping: osl_scoping.osl14 fixture and lift-body contract tests; OSL-15 scoping: load balance IK provenance contract and tests; OSL-17 scoping: rack + lead-in bundle provenance tests; OSL-19 scoping: grip closure tests and OpenSim receipt hook |
| 2026-11-06 | #14805 | LIFT-5 epic evidence contract (bundles + parity JSON); LIFT-6 OpenSim lift composition/kinetics contracts |
| 2026-11-06 | #14815 | rewrite pose_studio test_widgets against real Qt widgets with qapp fixture (#14812) |
| 2026-11-06 | #14811 | pose_studio test_gui requests a real QApplication via an autouse qapp fixture, so it no longer crashes an xdist worker when no QApplication exists yet |
| 2026-11-06 | #14808 | Drake UI abort regression tests request qapp via an autouse fixture, so they no longer crash an xdist worker when no QApplication exists yet |
| 2026-11-06 | #14783 | Leaderboard freshness gate moved to scripts/ci/check_leaderboard_freshness.py; a PR that changes no motion_matching solver input passes despite a squash-orphaned git_head, solver changes still need a rerun. |
| 2026-11-06 | #14770 | P5: parity report candidate resolution fails closed; canonical checksum/schema/manifest failures never fall through to legacy loading, legacy numeric archives detected explicitly, no allow_pickle=True |
| 2026-11-06 | #14793 | strategy CLI: --shot-table / --shot-model inject the selected shot model into the personal solve and report its provenance in text and HTML |
| 2026-11-06 | #14785 | Commit the v1 source spec of the trunk_visuals driver v2 bundle and pin the generator against the committed rollout on its true inputs (step 1) |
| 2026-11-06 | #14639 | Re-base HX grip alpha to face-on zero at flagship address; preserve fitted Euler triples. |
| 2026-11-06 | #14641 | Flight model validity: launch spin cap, trajectory guard, pipeline metadata |
| 2026-11-06 | #14817 | NP-10 offline weight inspector and lexical CI guardrail (#14503) |
| 2026-11-06 | #14791 | Bump PR Body Lint caller pin to the post-RM#2697 reusable workflow (RM#2427) |
| 2026-11-06 | #14803 | docs: ADR-0060 OpenSim scaling and fit plan (#13991) |
| 2026-11-06 | #14775 | MJX L-BFGS: parameter scale, SciPy ftol/gtol/pgtol, receipt stop_reason and gradient norm (#13779) |
| 2026-11-06 | #14806 | NSX-55: document DV-12583 as present on main, add catalog regression test, fix publication_gate checklist |
| 2026-11-06 | #14787 | Document Anderson 2007 Table 3 scope for hip adduction/rotation torque slots and extend UNVERIFIED notes |
| 2026-11-06 | #14777 | Ground-support segment-scale tie-break, receipt canonical compare (#14771) |
| 2026-11-06 | #14759 | NSX-13 spatial-fixture test double builds the R11 shaft springs like NativePinocchioModel (rigid club), so test_snapshot_vs_spatial_fixture is green again |
| 2026-11-06 | #14762 | SHOW-G1: mirror the right-arm joint axes in driver v1/v2 (R scapula, shoulder, forearm, wrist) so positive L and R coordinates give mirrored motion |
| 2026-11-06 | #14774 | Add PR size gate workflow and git numstat checker (500-line cap, exemptions). |
| 2026-11-06 | #14642 | SHOW-B3b: bounce/roll ground model, slope bins, lie modifier, club column on dispersion tables |
| 2026-11-06 | #14778 | NP-03/04 toy MLP rank-1 edit and LoRA comparator (#14478 #14479) |
| 2026-11-06 | #14776 | Add Pydantic golf metric-definitions registry schema (GM-1a) with filter descriptor. |
| 2026-11-06 | #14761 | S6 catalogue reason now names the missing arm on the NSX-97 UCM split |
| 2026-11-06 | #14779 | xfail placeholder for anthro noise-aware receipt (#12721) |
| 2026-11-06 | #14782 | event_outcome_rows refuses a near-grazing impact (transversality below GRAZING_TRANSVERSALITY) instead of returning unreliable linear rows |
| 2026-11-06 | #14773 | Manual ch. 67 quotes the five-engine R11 chain receipt; previous run keeps its engine block |
| 2026-11-06 | #14769 | native_viewer_export CLI explains a foreign shared package shadowing the vendored Tools tree |
| 2026-11-06 | #14772 | Simscape grip docs state the SHOW-A7 grip zero (#14731); a MATLAB test checks the gs3dx topology frames; the R2025b address-roll check is cataloged as deferred |
| 2026-11-06 | #14711 | OpenSim grip net_moment_com: restore Simbody patch torque (drop #14354 lever), derive static friction by least-squares fit of the Hollars curve to the shared law, run the slow OpenSim parity tests in CI, integrate swings at accuracy 5e-10 and holds at 5e-8 (chosen by motion) so all six net-moment cases pass with the xfails removed |
| 2026-11-06 | #14760 | SPN-0b data_extraction.md: DOIs and full author lists for Pearcy 1984, Fujii 2007, Wilke 1999 and Wu 2002 from Crossref; no verified_from_primary flag changed |
| 2026-11-06 | #14758 | Pin the R4 capture-mode address knee on the canonical receipts and record their marker RMS before/after (acceptance 6) |
| 2026-11-06 | #14766 | OSL-7 predictive deadlift receipt now records the tracked comparison as unavailable (non-converged solve) via a no-solve --refresh-comparison mode; lift_models.tex notes the exploratory status. |
| 2026-11-06 | #14752 | Fix lod-quality-gate regression: TableShotModel asks DispersionTable.club_label instead of reaching into provenance (Law of Demeter) |
| 2026-11-06 | #14709 | Putting studio: exact imperial ft factor, a parity test for the core green edge clamp, and locked slope sliders that read the core green's slope at the ball |
| 2026-11-06 | #14726 | SHOW-B3b remainder: dispersion_table --ground CLI (rest positions, lie model, slope bins), per-skill club labels, convergence in provenance |
| 2026-11-06 | #14723 | knot_gradient_optimiser: lbfgs_minimise records a per-evaluation objective versus gradient timing split and the projected-gradient norm (per evaluation and at SciPy's final point) so a max_iterations stop is diagnosable; results are pinned bit-for-bit |
| 2026-11-06 | #14730 | lifting: the four strict residual-gate xfails (deadlift, bench press, snatch, clean and jerk) now cite #13057, the hip and pelvis rebuild that owns the residual excess, instead of #13041 |
| 2026-11-06 | #14725 | NSX-04: forearm supination torque capacity sourced from Gulecyuz 2017 Table 4 (LFInput+ 10.68, RFInput- 11.33 N m); pronation direction stays assumed |
| 2026-11-05 | #14722 | SHOW-C5: ladder binding report classes every cited-source side (D34a), Part of #14561 |
| 2026-11-05 | #14721 | Guard test: showpiece spec reads a square face at the A2 neutral address (face-frame consistency, D44/D45) |
| 2026-11-05 | #14717 | Add the Lighthouse mobile baseline receipt (loopback fixture server and egress proxy, report validator, CI steps on the fleet runner) as the follow-up to #14270; scores informational, no threshold. |
| 2026-11-05 | #14708 | SHOW-B3b: bounce/roll rest positions (sg_runout_v1) on the B6 slope bins, CRN lie modifier for dispersion tables |
| 2026-11-05 | #14716 | SPN-14a: fixture_peak_spread_table serialises law drive residuals and lumbar compression spreads; the invented-fixture table is committed as a CI golden (tests/fixtures/spine/spn14a_fixture_peaks.json) |
| 2026-11-05 | #14713 | shoulder declared_rom_deg: per-side cited (Gill 2020 flexion, ER) vs assumed ROM; v2 envelope builds without unbounded shoulders (D39) |
| 2026-11-05 | #14707 | Source skilled-male peak angular velocities for velocity limits (SOURCED_WITH_ASSUMED_MARGIN) |
| 2026-11-05 | #14712 | putting parity matrix: units.react and units.tauri move to present, citing the React units selector that #14458 landed (PR #14489); no putting gaps remain in the matrix (Part of #14452) |
| 2026-11-05 | #14705 | putting_dynamics: the post-impact hop reflects the vertical speed relative to the green, so a downhill putt settles in under 0.1 s instead of skipping for about 5 s; the studio long-downhill read is back in core parity |
| 2026-11-05 | #14704 | NSX-04/D35: PhysiologicalEnvelope.from_spec falls back to the spec's soft_limits_deg (v2 trunk) when no hard range exists, labelled soft_rom_slots (Part of #12553) |
| 2026-11-05 | #14670 | C7 slice 2: address-pose stills, capture-fit vs neutral showpiece grip (Part of #14563) |
| 2026-11-05 | #14695 | Putting studio: the E vs capture-speed panel draws the core's expected strokes per pace (optimize.evaluate_actions on the solved E(d)) from core_sg.js and names the core's best entry speed; the strokes_gained studio cell is present |
| 2026-11-05 | #14692 | R11: per-engine chain-shaft impact-window receipt and overlay now cover drake and pinocchio, with an engine-free gate |
| 2026-11-05 | #14699 | NSX-24: unify ContactForceAllocator and MultiEngineTorqueAllocator on allocate_contact_frame conic path |
| 2026-11-05 | #14696 | NSX-04 D34: lumbar carries the upper cited trunk limit (Ishida 2019), Pan 2025 is exposed as the lower reference band, thoracic is an assumed share so the whole-trunk limit is not applied twice (Part of #12553) |
| 2026-11-05 | #14693 | SHOW-C3c D32: assumption-limited vs probable-miscalibration wording for torque and velocity bindings; search/replay disagreement claim |
| 2026-11-05 | #14690 | NSX-04: cited trunk torque capacity (Pan 2025) for the lumbar and thoracic slots of the v2 spec, so PhysiologicalEnvelope.from_spec builds on it (Part of #12553) |
| 2026-11-05 | #14688 | sg_optimizer: common random numbers for an injected ShotOutcomeModel so the scalar backup converges |
| 2026-11-05 | #14689 | Putting studio: batch strokes gained, the E(d) chart and the optimal pace read the core's solved player E(d) from core_sg.js (service_sg.sg_study, tour-average player, side-slope grid), replacing the hand-tuned comeback fit |
| 2026-11-05 | #14686 | Name shot presets by face-to-path (D30); issue example is a strong draw |
| 2026-11-05 | #14685 | SHOW-C3c: a rung demoted for a search-only ROM/velocity breach is no longer worded as torque-binding |
| 2026-11-05 | #14684 | NSX-04 slice 1: verified subtalar inversion/eversion and MTP flexion torque capacities (da Fonseca 2025, Saeki 2021); hip and MTP-extension slots keep ASSUMED with stated reasons |
| 2026-11-05 | #14678 | Putting studio: the skid ends at the core roll-start speed from core_impact.js and the speed solve inverts the same table, replacing the uncited 0.96 derate; flat roll-out matches the core within 3% |
| 2026-11-05 | #14683 | Putting studio: Auto-Solve runs solveAimCore, a port of the core solve_aim (pace bisection and heading secant) golden-pinned to the core read on the core greens, and the batch strikes at the solved head speed while the read is current |
| 2026-11-05 | #14674 | Fix shaft_state_series: shaft axis from chain joint anchors, not the Clubhead face-frame site y; C4 toe-down is -32.4 mm and axial foreshortening ~-7 mm |
| 2026-11-05 | #14659 | SHOW-B8: strategy CLI and HTML view with tour vs personal strokes, shot options and dispersion ellipses |
| 2026-11-05 | #14681 | Make ROM and velocity hard constraints on accepted speed-ladder rungs (D29) |
| 2026-11-05 | #14680 | SHOW-C3c slice 3b: per-speed full-fidelity verification and verdict of the full-body ladder (D29 ROM hard constraint, D24 guard) |
| 2026-11-05 | #14644 | Neutral address grip: flagship driver grip set to the HX-canonical grip (alpha -10.73, psi 40, gamma 0) so both hands read 15 deg face-on (was 98/108 deg); address and swing fixtures re-solved. Deferred to A6 (#14555): at address the RW wrist reads -41.8 deg (range -40..25) and the driver swing leaves the wrist ranges (RWInputY 691 frames to -130 deg, RWInputX 66 frames, LWInputY 216 frames); numbers in neutral_grip.json. Capture-matching receipts keep chaining to full_body_spec_anthro_driver_capture.json (the pre-A2 fitted grip, fitted to the capture and not a grip recommendation): on the neutral grip the seeds receipt fails the gates (IK closure 3.9 -> 76.8 mm vs 5 mm, IK RMS 29.5 -> 55.3 mm, backswing min weight fraction 0.0 BW, address-to-impact 64 mm vs 34 mm), the A6 problem statement |
| 2026-11-05 | #14676 | Putting studio: Green Type selector for every core green preset (undulating included), height grids generated from GreenSpec into core_greens.js and read with the core bilinear lookup |
| 2026-11-05 | #14673 | Per-step report adds face, path and AoA error and the deviation norm (C5 acceptance gap 1) |
| 2026-11-05 | #14663 | SG optimizer: common random numbers and pin-relative aims so HoleMDP value iteration converges (cap is a safety bound only) |
| 2026-11-05 | #14671 | Units core/API: units.py gains small-length helpers and display_unit_table; GET /tools/putting-green/units serves it, and the studio generator and desktop strike/undulation spins use it |
| 2026-11-05 | #14667 | Putting studio: the strike slider spans heel to toe over the desktop range, offsets every batch strike, and a toe strike opens the face as in the core strike() |
| 2026-11-05 | #14655 | SHOW-C3c slice 3a: guarded full-body speed ladder (baseline-physical precondition, MuJoCo impact reader, per-rung ROM/velocity bindings) |
| 2026-11-05 | #14666 | Cross-frontend putting golden: shared-core fixture, React/Tauri replay parity tests and a generated parity report |
| 2026-11-05 | #14662 | Putting studio: the skid-to-roll transition ends where the core simulate_strike skid ends for the ball speed, and the telemetry shows the core launch angle |
| 2026-11-05 | #14658 | Head-CG offset (opt-in) and toe_down_m shaft metric for the C4 shaft state (Refs #14600) |
| 2026-11-05 | #14498 | Clarify the fixed-state ZTCF drift and ZVCF control component definitions |
| 2026-11-05 | #14656 | React/Tauri putting page: export and import the shared core's JSON setup document (and studio files) from the Saved Scenarios panel |
| 2026-11-05 | #14395 | R9a: commit Drake and Pinocchio MeshCat appearance stills and evidence test (#12688); Regenerate matched_swing_ledger after R9a receipt byte update (#12688) |
| 2026-11-05 | #14654 | Putting studio: a Metric/Imperial selector; distance, speed and strike labels come from the shared units table generated into core_units.js |
| 2026-11-05 | #14653 | Add continuation_report: markdown table of a 100-125 mph run with torque, ROM and velocity bindings and limit provenance |
| 2026-11-05 | #14651 | Replace wall-clock speed-up ratio in test_topology_contact_batched with a deterministic per-pair kernel call count |
| 2026-11-05 | #14636 | Align MuJoCo counterfactuals zvcf() and the MATLAB ZVCF comments with the control-component contract |
| 2026-11-05 | #14637 | React/Tauri putting page: saved scenarios and comparison over the shared core, golden-pinned (part 1 of #14472) |
| 2026-11-05 | #14420 | Avoid merge_group changed-paths checkout hang and sync admission publisher |
| 2026-11-05 | #14418 | Sync the admission publisher workflow and provenance digest with the canonical provider |
| 2026-11-05 | #14645 | Putting: the Strokes Gained chart title fits the phone-width window and the Holed check box reads on the dark controls panel |
| 2026-11-05 | #14628 | SHOW-B6: slope/stance bins and wind bins in the dispersion tables (slope_wind_bins.py), labelled assumptions |
| 2026-11-05 | #14620 | SHOW-C7 flight report and measured-swing flight card (Part of #14563) |
| 2026-11-05 | #14638 | SHOW-C3c: full-body window rollout adapter for the impact optimiser (slice 2) |
| 2026-11-05 | #14430 | Avoid OpenSim classify checkout hang with shallow fetch |
| 2026-11-05 | #14634 | Drake IK now implements the club-sole ground term (base was a no-op), fixing the 126.7 mm address hover |
| 2026-11-05 | #14629 | Putting Green Simulator: Scenarios panel saves the dialled green as named scenarios (each runs a dispersion batch on a worker), compares them in a unit-aware table, and exports or imports the shared JSON setup document, studio exports included |
| 2026-11-05 | #14623 | SHOW-B4: physics backend on dispersion tables, EB shrinkage, personalised vs tour strategy |
| 2026-11-05 | #14625 | SHOW-C3c: ROM and velocity binding report from rollout joint angles |
| 2026-11-05 | #14626 | Putting simulator: the counter-torque panel bounds the gust input by the core's GUST_RANGE_NM instead of the preload range |
| 2026-11-05 | #14624 | Add npm run tauri:artifact: a local Tauri installer named with version and commit, plus a sha256 file, never published |
| 2026-11-05 | #14618 | SHOW-C6 shot-shape presets, ball-flight curvature sign tests and swing-variant artefact with run identity |
| 2026-11-05 | #14615 | Putting analytics: versioned setup document (the studio's schema_version 4.0.0) with export/import (studio exports load their green and distance), named scenarios with their dispersion result and a comparison against the first, as a shared service and /scenario, /scenario-compare, /setup-export and /setup-import routes |
| 2026-11-05 | #14354 | OpenSim topology grip rebuilds club moment at mid-penetration lever; overlap hold net_moment_com xfail removed. |
| 2026-11-05 | #14616 | SHOW-B7: fit a SkillFamily from launch-monitor shot data, shrunk toward a preset |
| 2026-11-05 | #14613 | SHOW-B5: parametric lie/rough impact-condition modifier (physics/lie_interaction.py) with labelled assumptions |
| 2026-11-05 | #14611 | React putting simulator gains the counter-torque stabilization explorer (sliders, putter preset, hand-couple chart, impact readouts) over the core /counter-torque route |
| 2026-11-05 | #14608 | SHOW-B3: cached, versioned MC dispersion tables (CRN) + pipeline landing adapter |
| 2026-11-05 | #14403 | Guard root Docker context secret-exclusion rules |
| 2026-11-05 | #14606 | SHOW-C5 speed continuation 100-125 mph with Pareto front and binding report |
| 2026-11-05 | #14601 | Add golf-language face-on address grip roll metric (0 deg vertical, + strong) with flagship measurement and overlay render |
| 2026-11-05 | #14609 | Putting Green Simulator: Counter-Torque Stabilization panel charts the shared core's hand couples and gust twist (preload held vs slack grip) on the shared balance heads, with force and torque display units (N, lbf, N·m, in·lbf) in the shared units module |
| 2026-11-05 | #14598 | SHOW-C4: shaft_state_series reports MuJoCo chain-shaft tip deflection, lead/droop, deflection rate and strain energy through impact, with R11-window evidence on the best-fit driver |
| 2026-11-05 | #14603 | SHOW-A5: trunk observability report (marker Jacobian SVD), ADR-0059 and coupled-by-default showpiece spec |
| 2026-11-05 | #14578 | SHOW-A4: cited neck ROM (neck_rom.py, single source for range_of_motion) enforced as MJCF joint limits on NeckInput X/Y/Z |
| 2026-11-05 | #14604 | React putting simulator gains the desktop Auto-Solve Read: /solve-aim-3d pace and aim written into the controls, the solved putt simulated, and the read shown in the chosen units |
| 2026-11-05 | #14597 | CI Standard sets PIP_RETRIES=10 and PIP_DEFAULT_TIMEOUT=60 workflow-wide and passes pip-audit --timeout 60, so transient PyPI read timeouts no longer fail CI |
| 2026-11-05 | #14602 | Putting: POST /tools/putting-green/counter-torque serves the shared core's two-hand couple model (hand couples, forces and gust response over the stroke) |
| 2026-11-05 | #14590 | SHOW-B2: SkillFamily schema (impact-condition mean/cov + provenance), assumption-marked presets, registry, PlayerProfile link |
| 2026-11-05 | #14596 | SHOW-C3b: trust-region torque optimiser with warm start and spline_trust_region backend entry |
| 2026-11-05 | #14592 | Size-aware development-log archiver: archive oldest terminal entries when the log nears the byte cap |
| 2026-11-05 | #14594 | Putting Green Simulator: the ud.putt_scene/1 export writes and reads impact_toe_m (optional on read, default 0.0, range-checked against IMPACT_TOE_RANGE_M), so a toe or heel strike round-trips |
| 2026-11-05 | #14593 | React web UI: one command (npm run local) builds from the lockfile and serves it through the API from a clean checkout; CI Build Check runs the same clean-build check; README run steps; a test bars paid-API hosts and keys |
| 2026-11-05 | #14589 | SHOW-C3a: SplineTorqueControl piecewise-linear torque parameterisation |
| 2026-11-05 | #14577 | SHOW-A3: optional lumbar:thoracic regional-split coupling (trunk_coupling, off by default) for the full-body-v2 trunk, MuJoCo joint equalities, and trunk joint-tree/mass/ROM contract tests |
| 2026-11-05 | #14588 | Putting API: POST /solve-aim-3d solves the pace and line that hole a /simulate-3d putt on that route's own surface and head (core solve_aim, like the desktop Auto-Solve); the 3-D request models move to src/api/models/putting_green_requests.py |
| 2026-11-05 | #14584 | WSCG update manuscript draft on the best-match MuJoCo ZTCF/ZVCF run, citing the pinned run_id |
| 2026-11-05 | #14581 | SHOW-B1: ShotOutcomeModel protocol + backend registry; tour baseline is the default quick_sg backend |
| 2026-11-05 | #14579 | SHOW-C2: ImpactConditions + evaluate_rollout facade for optimiser loops (face, path, AoA, speed, strike) over impact_parameters |
| 2026-11-05 | #14586 | React putting page: Green Type selector on the core green presets (/simulate-3d green spec) |
| 2026-11-05 | #14580 | SHOW-C1: ImpactTarget, TrustRegion and PhysiologicalEnvelope contracts (impact_optimization package; face:path 10:1; NSX-04 torque limits; cited velocity YAML) |
| 2026-11-05 | #14583 | Putting API: /simulate-3d accepts the core green shape (green: GreenShapeRequest, a preset or slope, tier and bumps) and rolls on its GreenSpec height field, reporting that spec's grade and aspect, and strikes along aim_heading_deg (was always +x), so the React page can send the core presets and an aimed putt |
| 2026-11-04 | #14576 | React putting page: desktop camera views and jumps to the core phase marks |
| 2026-11-04 | #14548 | Putting dynamics: counter-torque stabilization model (two-hand couples, off-plane preload, noise, gust, lie, putter) in the shared core, reading the shared putter presets, drift-gated against the studio |
| 2026-11-04 | #14573 | React putting page: strokes-gained readout and expected-putts curve from the shared core's /strokes-gained |
| 2026-11-04 | #14543 | Analytic and diagram figures in the proximal-distal release are labelled with their code evidence instead of citing a run |
| 2026-11-04 | #14546 | Putting: camera presets (orbit, down the line, face on, overhead), play/pause, a scrubber and jumps to the core phase marks on the PyQt6 tile |
| 2026-11-04 | #14542 | Putting: Strokes Gained panel on the PyQt6 tile (player E(d) on the dialled green from the shared service_sg study, each putt scored on the cached curve, in the chosen units) |
| 2026-11-04 | #14547 | React putting page: Balance Type selector over the core putter presets with head mass and MOI inputs; balance_type React/Tauri parity cells now present |
| 2026-11-04 | #14539 | The proximal-distal release now maps every figure to the real stored run that wrote it (data/figure_run_map.json), recording what differs where the run's bytes do not match the release |
| 2026-11-04 | #14540 | React putting page: seven core noise channels, 40/100/1000-putt dispersion batches with a rest scatter, and the 0-45 ft make-% spread from the shared core (PUTT-SHARE b-web) |
| 2026-11-04 | #14537 | Putting dynamics: per-sample ball mode on /simulate and phase marks (hop, skid, roll, rest starts) on /simulate and /simulate-3d from the shared core, for playback jumps |
| 2026-11-04 | #14532 | Putting page groundwork: the seven core noise channels, the simulator-to-core dispersion arguments and the /dispersion and /make-spread client, pinned to the shared core by a golden file (PUTT-SHARE b-web part 1) |
| 2026-11-04 | #14528 | ud-sim preset-run stores a release preset run and ud-sim reproduce reruns it; preset commands run with a pinned SOURCE_DATE_EPOCH and PYTHONHASHSEED |
| 2026-11-04 | #14534 | sim_run.figure_run_map maps each release figure to the stored run that wrote it, explaining any byte mismatch from the matplotlib version both copies embed |
| 2026-11-04 | #14524 | Run release presets through the run store: sim_run.preset_run records which files a preset wrote, copies them into a run directory and emits a reproducible run manifest |
| 2026-11-04 | #14515 | ZVCF is the control component M^-1 tau (constrained: P_c tau with the reaction change); gravity-only term renamed zero_velocity_zero_torque_acceleration with a one-release deprecation path; analysis schema 4.0.0 |
| 2026-11-04 | #14510 | Superposition residual for forward counterfactual trajectories: ZTCF + ZVCF matches the base only at the fork; integrated sums report their residual |
| 2026-11-04 | #14512 | drift_and_control_reactions: closure reactions split into drift (gravity, velocity) and control (load only) parts that sum to the total, on the KKT projector |
| 2026-11-04 | #14508 | Golden ZTCF/ZVCF contract tests: drift + control = total with gravity counted once, on the analytical and MuJoCo double pendulum |
| 2026-11-04 | #14533 | Putting: PyQt6 tile readouts and panel style move out of gui.py into _scene_text and _style (no behaviour change; keeps gui.py under the monolith threshold) |
| 2026-11-04 | #14527 | Putting analytics: player-specific Bellman expected putts on the caller's green (optimal pace per distance, shared skill roll model) and one putt's strokes gained against it, on /tools/putting-analytics/strokes-gained |
| 2026-11-04 | #14531 | Putting: Auto-Solve Read on the PyQt6 tile (core solve_aim off the GUI thread, writes pace and aim into the controls) and one-call aim+pace on /read-green |
| 2026-11-04 | #14521 | Putting core: shared GreenSpec (slope, two-tier step, seeded undulation, named presets) used by /simulate, /scatter, /read-green and /contours, plus GET /green-presets |
| 2026-11-04 | #14526 | Putting desktop: Green Type selector (cross slope or any core GreenSpec preset), seeded undulation in mm or in, and a green seed |
| 2026-11-04 | #14511 | Putting core: toe/heel strike scatter now costs pace through the collision model's effective head mass (off_centre_speed_retention); /variance-study offers a strike factor and strike_toe_sd_mm, which /simulated-curve also accepts; a centred striker's default study is unchanged |
| 2026-11-04 | #14519 | Putting Green Simulator: heel/toe strike and putter balance controls with an impact readout (launch angle, spin, skid, face twist, energy loss) from the shared strike() report |
| 2026-11-04 | #14516 | Putting core: named putter balance presets (toe-hang, face-balanced, zero-torque, counterbalanced) over PutterState; GET /tools/putting-green/putter-presets lists them and /simulate-3d accepts balance_type |
| 2026-11-04 | #14513 | Putting Green Simulator batch panel takes all seven core noise channels (path, strike, read slope, fall line and speed added); cluster (b) parity cells flipped to present |
| 2026-11-04 | #14504 | Putting studio: the 6-channel strokes-gained attribution now shows the shared core's variance_study gains (face, path, speed, grade/aspect/stimp read) for the tour-average player from a generated distance x side-slope fixture; counter-torque, impact spot and roughness stay as labelled illustrative rows |
| 2026-11-04 | #14506 | Putting Green Simulator: Batch Dispersion panel (stroke noise, 40/100/1000-putt batch scatter, 0-45 ft make-% spread) on the dialled green via the shared dispersion service |
| 2026-11-04 | #14487 | Putting analytics: dispersion batch (up to 2000 putts) and 0-45 ft make-spread services and routes on the caller's green, from the shared skill roll model |
| 2026-11-04 | #14489 | React putting page: Metric/Imperial units selector mirroring units.py (SI internally), golden parity with the Python core |
| 2026-11-04 | #14485 | Putting Green Simulator: Metric/Imperial units selector that converts controls and metrics in place and persists the shared unit preference |
| 2026-11-04 | #14483 | Putting feature parity matrix: 13 advanced features x core/API, PyQt6, React, Tauri, studio with file evidence; registry test tracks 53 gaps as strict xfails |
| 2026-11-04 | #14455 | Putting Green Simulator: python -m launch entry point with --smoke (one putt, clean exit) and a clear exit-2 message when the putting core is missing |
| 2026-11-04 | #14507 | Add append-only model-matching metrics trend file and daily-report delta snippet |
| 2026-11-04 | #14505 | Add headless best-model render script (SHA-256-pinned MuJoCo and OpenSim OS9 inputs, per-model summaries) |
| 2026-11-04 | #14509 | Add the OpenSim segment scaling-check command: gates scale factors and rigid residuals on the #13991 length-plausibility bounds and writes metrics JSON plus a run-manifest-v1 |
| 2026-11-04 | #14484 | Add per-engine model-matching status report (ledger, generator, STATUS.md) marking unverified numbers |
| 2026-11-04 | #14529 | Additivity charts for the pinned WSCG run: ZTCF, ZVCF, their sum and the full response per lead-arm joint, with the residual against its declared tolerance band and event markers, written as SVG and PNG on demand (scripts/research/proximal_distal_energy/wscg_ztcf_additivity_charts.py). |
| 2026-11-04 | #14525 | Render force and torque vectors at swing events of a manifest run (src/sim_run/vector_overlay.py), with legend lines that state each reference's drawn size, and keep the Matplotlib legend text inside its inset. |
| 2026-11-04 | #14523 | Assert ZTCF + ZVCF = full (canonical ZVCF control component, gravity once, pointwise only) and the ZTCF velocity drift on the pinned WSCG model, with saved residual series |
| 2026-11-04 | #14488 | Add the WSCG best-match MuJoCo model selection record (structural feature score, runner-up, run-manifest pin) |
| 2026-11-04 | #14522 | OpenSim, Drake, Pinocchio and MyoSuite runs emit the shared run manifest; absent engines skip with a reason; reproduce fails closed on git revisions and missing parameters |
| 2026-11-04 | #14520 | RUN-4: ud-sim reproduce reruns a stored run from its model file with the recorded seed and parameters, compares each output within an absolute tolerance and reports engine version mismatches; the run store now closes copied files and reports corrupt records cleanly |
| 2026-11-04 | #14517 | RUN-3: content-addressed run store (run_id = SHA-256 of the canonical manifest, outputs stored once by hash) with ud-sim runs add, list and show; store root from --store or $UD_RUN_STORE |
| 2026-11-04 | #14514 | Emit a run manifest from the MuJoCo run path, with output artifact hashes and a shared engine-neutral emitter |
| 2026-11-04 | #14454 | Add the run-manifest v1 schema and validator: model id and immutable revision, parameters, input-data digest, seed, engine and version, UD commit and created_at; mutable refs and missing provenance fail |
| 2026-11-04 | #14481 | Install Trivy from checksum-verified GitHub releases in CI. |
| 2026-11-03 | #14414 | Config/secret separation and upgrade/rollback guarantees |
| 2026-11-03 | #14402 | \ Define and implement clean-environment install smoke test\ |
| 2026-11-03 | #14413 | Versioned releases with verifiable artifacts and SBOM |
| 2026-11-03 | #14410 | Redesign Home with pipeline and truthful engine readiness |
| 2026-11-03 | #14101 | Record E1 review evidence, arithmetic limits and pinned-source corrections without closing the epic |
| 2026-11-03 | #14405 | Add report-only pr-body-lint pull_request_target caller (RM reusable workflow) and contract test. |
| 2026-11-03 | #14408 | Title-case gate treats the middle dot as a heading segment boundary, so collated DL headings starting with an article pass |
| 2026-11-03 | #14391 | Release companion-protected-main attestations retry once after a transient OIDC token failure |
| 2026-11-03 | #14393 | Playwright mobile layout smoke with ratchet allowlist for six core routes. |
| 2026-11-03 | #14394 | The web app has a Putting Analytics page at /tools/putting-analytics that runs the best-aim-and-pace, misread-cost and putt-class library studies through the API and shows the desktop tool's rows; the parity entry is now parity. |
| 2026-11-03 | #14399 | Record putting studio offline bridge evaluation and PyQt6 parity exemption |
| 2026-11-03 | #14392 | Report the expected-strokes cost of green-reading errors per putt class over a library |
| 2026-11-03 | #14400 | Pin ci-standard hosted runner to ubuntu-24.04 so the ubuntu-latest 26.04 rollout stops ejecting merge groups (migration tracked in #14397) |
| 2026-11-03 | #14401 | Document variance attribution study inputs, Sobol indices, and factor elimination |
| 2026-11-03 | #14371 | Add theme tokens codemod tool, unit tests, CI ratchet in colorGuard.test.ts, and migrate Settings page to semantic tokens |
| 2026-11-03 | #14386 | tests: remove the preload_engines workaround from the hand-consistency and palm-thumb pad parity integration suites; #14382's _protect_engine_modules fix makes it redundant. |
| 2026-11-03 | #14382 | tests: _protect_engine_modules keeps genuine pinocchio/pydrake modules first imported during a test (their native extensions cannot be re-imported once discarded); stubs and src.engines additions are still discarded and replaced modules restored. |
| 2026-11-03 | #14373 | Grip hand mesh gains a dorsum (metacarpal block) riding on the palm out past the knuckles, clear of the grip; OpenSim hand STLs and the GS3DX grip topology regenerated (slice 1 of 3) |
| 2026-11-03 | #14379 | Palm-thumb pad parity across MuJoCo, Drake, Pinocchio and OpenSim: the shared pad law on each engine's grip-hand frame kinematics along a trail-wrist circle matches the spec reference within the shared parity tolerances |
| 2026-11-02 | #14377 | Fix CANONICAL_ENGINE_TESTS path for opensim in test_fit_result_contract and add pytestmark unit. |
| 2026-11-02 | #14375 | HRG-Q1 close-out: MyoSuite mass/gravity cell reported exempt with its reason (thorax-only IK mapping); stale 'remain open' notes removed from the full-body-v2 qualification modules. Every engine x quantity cell now has a test, an exempt-with-reason cell, or a strict xfail with measured numbers (joint limits). |
| 2026-11-02 | #14366 | Mobile-friendly long-running job status view |
| 2026-11-02 | #14372 | HRG-Q1 inverse-dynamics row: full-body-v2 generalized forces along a seeded reference trajectory match a spec-only recursive Newton-Euler reference on MuJoCo, Pinocchio, Drake and OpenSim (1e-12 relative; measured 6.2e-16). |
| 2026-11-02 | #14369 | HRG-Q1 contact row: full-body-v2 foot-sphere contact matches an independent spec-law reference on MuJoCo, Pinocchio, Drake and OpenSim (penetration 1e-12 m, forces 1e-12 relative). |
| 2026-11-02 | #14364 | Adapt controls for touch and small screens |
| 2026-11-02 | #14367 | Cross-engine hand-frame test (HRG-HX7 slice 2): each engine's hand-on-forearm rotation matches the specification within 0.5 deg over seeded configurations |
| 2026-11-02 | #14358 | Cross-engine hand mass and length consistency test (HRG-HX7 slice 1): MuJoCo, Drake, Pinocchio and OpenSim hand body masses match the separated-hand spec; visual-only hand length is measured where exported and reported elsewhere |
| 2026-11-02 | #14363 | HRG-Q1 anatomical-angles row: full-body-v2 wrist and forearm angles from the same q(t) match a spec-only reference on MuJoCo, Pinocchio, Drake and OpenSim to 1e-12 rad. |
| 2026-11-02 | #14352 | Shared ToolShell with persistent navigation, breadcrumb, and actions slot for tool pages |
| 2026-11-02 | #14351 | OpenSim net_moment_com diagnosis artifact and decomposed trace helpers |
| 2026-11-02 | #14357 | HRG-Q1 loop-closure row: full-body-v2 grip weld qualified against a spec-only reference on MuJoCo, Pinocchio, Drake and OpenSim (zero set and weld distance/angle to 1e-12). |
| 2026-11-02 | #14359 | Document a bounded local-only Grok Bot simulation caller path |
| 2026-11-02 | #14347 | MuJoCo scripted swing grip-margin receipt with grip_force_limit_n gates |
| 2026-11-02 | #14353 | Record evidence-based deployment boundary |
| 2026-11-02 | #14355 | Define mobile workflows and server-side runtime boundary |
| 2026-11-02 | #14349 | Delete drifted local themes.json copy and consume Tools theme catalog with legacy id migration |
| 2026-11-02 | #14345 | Fast-tier unit gate runs matched-swing README freshness test when ledger changes. |
| 2026-11-02 | #14343 | Gate JaxSim/Pinocchio free-body parity on strict engine outputs and a rotated inertial oracle |
| 2026-11-02 | #14342 | Workspace cards show authored tool names and one-line summaries instead of a template sentence, and both card actions share one primary button style labeled Open or Open in Window. |
| 2026-11-02 | #14344 | Web launcher resolves models.yaml logo paths and hides ROC tile when bundle absent. |
| 2026-11-02 | #14212 | Attach OSMesa MuJoCo address/top/impact trunk still evidence and receipt for HRG-D3 (#13174). |
| 2026-11-02 | #14339 | Canonical-core estimation and comparison are marked planned: they leave home and the Results & Compare workspace, stay reachable from Developer & Research, and the desktop chip reads Planned instead of Ready |
| 2026-11-02 | #14336 | First-run onboarding is a non-blocking docked panel instead of a full-screen modal, so home content is usable immediately |
| 2026-11-02 | #14332 | Non-JSON API responses raise a typed ApiError and describeApiError maps them to plain-language copy; Golf Simulator shows 'Simulator API not reachable' with Retry and explains its disabled controls |
| 2026-11-02 | #14331 | Wire dashboard Help and F1 to the global HelpPanel with focus-safe close and mobile layout |
| 2026-11-02 | #14329 | Replace undefined Tailwind gray shades with supported palette utilities across the model explorer and workspace UI |
| 2026-11-02 | #14327 | Keep the dashboard launch footer clear of the floating diagnostics badge: the footer reserves DIAGNOSTICS_BADGE_CLEARANCE and the badge is icon-only below md |
| 2026-11-02 | #14322 | rust_adapter joins the stream worker QThread after its event loop quits (pair of Tools#5951) |
| 2026-11-02 | #14325 | Use a local CC0 HDR with fallback scene lighting on all three affected pages |
| 2026-11-02 | #14324 | Controls get a 44px hit area on coarse pointers (touch-target utility, primitives and a native-control base rule), and arbitrary text sizes under 12px are raised to text-xs |
| 2026-11-02 | #14319 | Wide content on Lift Baseline, Analysis Tools, Terrain, Data Explorer and Golf Simulator now scrolls or wraps at phone width instead of being clipped |
| 2026-11-02 | #14318 | Normalize terrain preset loading and preserve concurrent API errors. |
| 2026-11-02 | #14311 | Pinned offline embedding tests fail on bad retrieval and unexpected initialization |
| 2026-11-02 | #14315 | Dashboard header wraps with icon-only actions below md and the Task Workspaces links wrap instead of clipping, so every action is reachable at 390 and 768 |
| 2026-11-02 | #14313 | Stop the deprecated-DynamicsProvider scan from timing out and killing an xdist worker: only files containing the name are parsed (42.8s to 2.3s). |
| 2026-11-02 | #14312 | Conflict Disarm now calls the public fleet-workflows reusable workflow pinned to 367b182c instead of an inlined sweep; dry_run and the PR 12634 exclusion are unchanged, and a contract test guards the uses: ref and the full-SHA pin |
| 2026-11-02 | #14306 | Simulation, Model Explorer and Character Builder move onto WorkspaceShell: below lg the 3D view fills the width and side panels open as drawers from 44px toggles; the Scene3D view toolbar wraps on phones |
| 2026-11-02 | #14301 | Pinocchio inverse-dynamics tests fail on a broken real constructor |
| 2026-11-02 | #14300 | Pinocchio kinematic audit fails on missing URDF/joint/frame instead of skipping |
| 2026-11-02 | #14305 | Real ChatSessionManager lifecycle, signal and fault tests |
| 2026-11-02 | #14304 | MuJoCo dependency tests check qpos contract and rendering API symbols |
| 2026-11-02 | #14302 | RAG embedding determinism checked against an explicit drift tolerance |
| 2026-11-02 | #14299 | Live-view controller tests fail on loader import or C3D parse errors; skip only on absent fixture or ezc3d |
| 2026-11-02 | #14298 | PCA/Kalman tests fail on product import errors; skip only when the pinned Tools tree is absent |
| 2026-11-02 | #14287 | Add the 5 missing tool routes to KNOWN_APP_ROUTES and a vitest guard that fails when App.tsx routes and the canonical list diverge |
| 2026-11-02 | #14228 | Pinocchio swing model uses the shared GRAVITY_M_S2 constant, so its RNEA agrees with the CasADi symbolic model again after #13799 |
| 2026-11-02 | #14239 | skills_manager reads workflows only from .agents/workflows (mirrors Tools#5910, RM #2567); vendor/ud-tools bumped 0616724 -> 0b5a1eb so the chat child copy stays byte-identical to the pin |
| 2026-11-02 | #14231 | sg_optimizer putting provider: selectable logistic (default) or simulated skill-conditioned putting curve |
| 2026-11-02 | #14230 | putting_variance_attribution MCP tool: strokes gained per class and per round by removing or cutting each putting error source |
| 2026-11-02 | #14218 | putting_library_study MCP tool: weighted putting report over a caller-supplied putt-class library |
| 2026-11-02 | #14237 | PyQt6 Putting Analytics window: runs best aim and pace, misread cost and putt-class library studies on a worker thread |
| 2026-11-02 | #14238 | Putting Analytics desktop tool and launcher tile over the shared putting service, with a feature-parity entry (web page tracked in #14235) |
| 2026-11-02 | #14236 | Pure-data layer of the putting analytics desktop tool: form parsing into shared putting-service arguments and result rows |
| 2026-11-02 | #14242 | Putting analytics API: variance-study and simulated-curve routes; curve service that round-trips into the optimizer's simulation provider |
| 2026-11-02 | #14233 | Putting analytics API routes: optimize, misread cost, library study and limits over the shared putting service |
| 2026-11-02 | #14245 | Keep every published putting make-rate table (tour and by handicap) as cited reference data with a typed loader |
| 2026-11-02 | #14247 | Calibrate the simulated putting curve to the published PGA Tour make-rate table (RMS 0.6 points) and add a TOUR_AVERAGE preset |
| 2026-11-02 | #14232 | Refresh project status from current merged work and add DV-14176 to the charter projection. |
| 2026-11-02 | #14248 | Putting MCP tools on the shared core: simulate_putt, read_green, stimpmeter and capture_speed on SimulationMcpServer |
| 2026-11-02 | #14246 | Putting studio: offline size and startup budget test, headless smoke harness, README and parity-ledger gap entry (#14200) |
| 2026-11-02 | #14244 | Putting v4 step 8k: studio green3d.js (Monte Carlo green dispersion batch, SG capture analytics) computed at load instead of placeholder stats |
| 2026-11-02 | #14243 | Putting v4 step 8j: studio charts2d.js (torque strip charts, 2D green roll, capture-speed chart) |
| 2026-11-02 | #14241 | Putting v4 step 8i: studio scene3d_b.js (green, hole, flagstick, putter and vector meshes) |
| 2026-11-02 | #14240 | Putting v4 step 8h: studio scene3d_a.js (three.js scene, textures, camera, environment) |
| 2026-11-02 | #14234 | Putting v4 step 8g: studio controls_c.js (aim solve, green presets, resize, animation loop) |
| 2026-11-02 | #14229 | Putting v4 step 8f: studio controls_a.js (scenario table, UI sync, grip sweep, strike map) and controls_b.js (UI event wiring); no baked-in baseline results |
| 2026-11-02 | #14226 | Putting v4 step 8e: studio state.js (stroke kinematics, putter presets as model inputs) and io.js (JSON export/load, window.PuttingSimulatorAPI, bootstrap) |
| 2026-11-02 | #14224 | Putting v4 step 8d: studio markup part 2 (green roll, video, turnover views) and studio.css; corrected chord capture formula; no unsupported result claims |
| 2026-11-02 | #14285 | Legacy putting_green duplicate physics deleted (roll, stroke, simulator core); surface authoring and the shared-core engine adapter remain |
| 2026-11-02 | #14284 | ADR-0045 F4 Tools drift gates run on the shared putting core; the 2.854 legacy ratio pin becomes a same-law roll-out agreement gate |
| 2026-11-02 | #14278 | Practice feedback and fail-closed putt-result documents ported onto the shared putting core (putting_dynamics.practice) |
| 2026-11-02 | #14277 | ADR-0058 retires ud-legacy-roll/1 (supersedes ADR-0045 decision 4); manifest, parity and capability references point at the shared putting core |
| 2026-11-02 | #14249 | Putting Green engine loader returns SharedPuttingEngine, a PhysicsEngine adapter over the shared putting_dynamics core |
| 2026-11-02 | #14286 | Putting docs describe the one shared putting core (ADR-0058) instead of the retired legacy engine |
| 2026-11-01 | #14219 | Conflict Disarm App token scoped to UpstreamDrift and Repository_Management with contents read, pull-requests write and issues write |
| 2026-11-01 | #14220 | Skill-Profile Roll Model Adapter for Putting Variance Attribution |
| 2026-11-01 | #14221 | Putting v4 step 8c: standalone studio markup part 1 (header, 3D studio view) with a model-output validation notice and no baked-in result values |
| 2026-11-01 | #14217 | Development log reconciled: 51 active entries whose PRs all merged and issues closed move to shipped (75 to 24 active), unblocking the WIP ceiling |
| 2026-11-01 | #14207 | Conflict Disarm runs its job inline (reading RM's conflict_disarm script via an App-token checkout) instead of calling an internal Repository_Management reusable workflow, which a public repo cannot do, so it no longer fails every run with 0 jobs |
| 2026-11-01 | #14211 | Guard the removed legacy .agent/ tree and fence the GAAI ci-watch-and-fix skill in project rules (RM #2567). |
| 2026-11-01 | #14208 | putting_dynamics: resolve roll onset when initial slip is within one step, preventing zero-friction RK4 chattering |
| 2026-11-01 | #14182 | docs: root REVIEW.md with UpstreamDrift review rules (RM #2565 rollout) |
| 2026-11-01 | #14179 | CI apt installer bounds each apt-get attempt (APT_ATTEMPT_TIMEOUT, default 420s) and sets 30s acquire timeouts, so a stalled mirror download is retried instead of holding a merge-queue job to its 150-minute timeout |
| 2026-11-01 | #14203 | Putting Optimizer and Misread-Cost MCP Tools |
| 2026-11-01 | #14198 | Add Putting Reference Data and Validation Harness |
| 2026-11-01 | #14196 | Add Putting Analytics Variance Attribution and Error-Source Elimination |
| 2026-11-01 | #14197 | Add Putting Analytics Putt Library and Aggregate Report |
| 2026-11-01 | #14199 | Plan on the Perceived Green and Execute on the True Green |
| 2026-11-01 | #14192 | Add Putting Analytics Stochastic Green Sampler |
| 2026-11-01 | #14194 | Add Vectorised Batch Roll Integrator |
| 2026-11-01 | #14195 | Add BatchRollModel PuttOutcomeModel Adapter |
| 2026-11-01 | #14181 | Add putting_analytics: skill-conditioned expected-putts curve solved exactly, aim and pace optimiser for strokes-gained and must-make objectives, and strokes gained against both the player's own curve and a tour reference (epic #14168) |
| 2026-11-01 | #14188 | Add putting_analytics skill profile (stroke face, path, speed, strike and green-read dispersion) and a per-channel seeded Monte Carlo sampler whose single-channel ablations leave other draws identical (epic #14168) |
| 2026-11-01 | #14165 | Docker size gates tag each build per run, label it, and always remove the run's image plus this workflow's dangling images, so the shared runner disk no longer fills |
| 2026-11-01 | #14153 | Docker size gates measure compressed content size via the Engine API instead of .Size, whose meaning changed between Docker Engine 29.1.3 and 29.9.2 |
| 2026-11-01 | #14215 | Putting v4 step 8b: vendored three.js r128 and a precompiled Tailwind subset for the offline studio, with recorded provenance hashes |
| 2026-11-01 | #14213 | Putting v4 step 8a: temporary studio JS physics checked against the shared fixtures under node, with a written sunset criterion |
| 2026-11-01 | #14210 | Putting v4 step 7d: the PyQt6 putting scene builder runs on the shared putting_dynamics core (USGA roll law); roll-model id and typical putter defaults owned by the shared core |
| 2026-11-01 | #14209 | Putting v4 step 7c: /read-green runs on the shared simulation-based green reading; no route runs the legacy roll law |
| 2026-11-01 | #14191 | Putting v4 step 7 prep: scalar finiteness fast path in the putting_dynamics inner loop (aim solves about 2.8x faster) |
| 2026-11-01 | #14202 | Putting v4 step 7b: simulation-based green reading (read_line, solve_aim) and simulate_strike from any start and heading |
| 2026-11-01 | #14187 | Putting v4 step 7a: /simulate, /scatter and /contours run on the shared putting core (usga-stimp-roll/1) |
| 2026-11-01 | #14184 | Putting v4 step 6: offset-aware chord capture bound and lip-out regressions |
| 2026-11-01 | #14167 | Putting v4 step 5b: engine-to-shared parity tests, permanent non-port list, Drane fixtures kept pending as an artificial-turf domain mismatch |
| 2026-11-01 | #14166 | Slide-to-roll transition conserves contact angular momentum; removes the energy-injection finding from step 1 (putting v4 step 5a) |
| 2026-11-01 | #14163 | Shared turf model (grass type, condition, grain, presets) on the USGA stimp law; legacy 0.196/stimp law not ported (putting v4 step 4b) |
| 2026-11-01 | #14160 | Shared virtual USGA Stimpmeter: ramp release-speed closed form and two-direction stimp measurement (putting v4 step 4a) |
| 2026-11-01 | #14205 | Implements declarative segment intersection extraction and point mobility evaluation across kinematics frames, adds condition number cutoff pruning to eliminate near-singular glyph clutter, and exposes --mobility-points, --max-mobility-points, and --mobility-condition-cutoff CLI flags in native viewer export. |
| 2026-11-01 | #14189 | Hand-club mobility parity for Pinocchio: label kinematic manipulability analyzer, route native viewer export through Pinocchio capability source, and add TDD parity tests |
| 2026-11-01 | #14162 | Unified cross-engine perturbation study: in-house and MuJoCo canonical triple pendulum on one setup, committed measured receipt and doc; #2021 closure evidence |
| 2026-11-01 | #14190 | Benchmark harness gains an mjx-warm-start arm scored only on shared-simulator replay RMS with the L-BFGS-60 iteration and wall-clock budget; stub-only until #13783-#13785 |
| 2026-11-01 | #14185 | MuJoCo grip samples read zero-slip pairs frictionless, matching the shared law's zero friction at rest; the ten_finger hold net_moment_com xfail is removed |
| 2026-11-01 | #14157 | Anatomical event table desktop launcher tile (dock opens an event-table JSON export); parity entry set to parity with tile anatomical_event_table |
| 2026-11-01 | #14183 | OSL-5: bench-press joint reactions use the shared bench back-sphere contact wrench; receipt covers all five lifts |
| 2026-10-31 | #14159 | Route putter COR and green restitution through shared constants; centre-strike ratio closed form with off-centre limits (putting v4 step 3) |
| 2026-10-31 | #14155 | Add remaining externally sourced putting reference fixtures: USGA ball limits, Penner/Holmes capture, Drane/Whiston/Quintic skid-roll, Broadie ShotLink, putter COR pending (putting v4 step 2b) |
| 2026-10-31 | #14152 | MuJoCo static-hold mu_crit calibration of the pad contact (Euler, implicitfast: hold/slip at 1.001 mu_crit, no declared bias) and GripMarginReport mu_bias_bound validation |
| 2026-10-31 | #14149 | Add shared putting reference-fixture schema, loader and first externally sourced fixtures (putting v4 step 2a) |
| 2026-10-31 | #14148 | Pure two-hand grip-margin metric: per-pad Coulomb margin, UNLOADED floor, slip events, grasp-map internal wrench and GripMarginReport |
| 2026-10-31 | #14145 | Characterize putting_dynamics contracts with invariant tests and postconditions (putting v4 PR 1) |
| 2026-10-31 | #14144 | Grip-size sweep CLI and receipt: hand length to Golf Pride bins (stylion-to-crease corrected), per-hand radius, squeeze, torque branch, governing branch and pad normals |
| 2026-10-31 | #14140 | Per-hand grip radius: contact_topology(grip_geometry=...) places every pad on GripGeometry.radius_at(s) at its own station, with per_hand_required_squeeze_n (HRG-GD4 PR 1) |
| 2026-10-31 | #14138 | ci: OSV Monitor uses the runnable osv-scanner-action subpath; findings no longer fail the monitor step |
| 2026-10-31 | #14134 | Live cross-engine address knee harness: same spec and q through each installed engine's FK vs MuJoCo at 0.1 deg. |
| 2026-10-31 | #14133 | Install Spec Kit Antigravity skills for all speckit Gemini command TOMLs. |
| 2026-10-30 | #14127 | Add engine limit qualification with numeric hard-range gap diagnostics and separate report-only trunk checks. |
| 2026-10-30 | #14128 | Expose the API-backed anatomical event table on the Analysis Tools page with explicit calibrated-frame submission and refusal feedback. |
| 2026-10-30 | #14126 | Install Pinocchio runtime library for parity CI |
| 2026-10-30 | #14125 | Explain unverified torque-capacity proxies without changing values or verification status. |
| 2026-10-30 | #14116 | Encodes the per-hand neutral transform M_0 and explicit left/right mirror involution in grip_contract, adds an optional geodesic neutral prior to ExcessObjective and fit_grip_rotation with DbC validation, and adds observability, neutral-envelope regression, and wrist child_to_follower contract unit tests. |
| 2026-10-30 | #14117 | Add the grip_contact hand_on_club_acceptance module: one shared numeric hand-on-club acceptance evaluator (palm gap, lead finger wrap, V and thumb azimuth, trail gap, wrist residual, wrench feasibility, render contact sheet) with a per-engine report where unavailable engines are never reported as zero (#13998); Adds the shared numeric hand-on-club acceptance evaluator covering palm-to-grip gap (at most 3 mm), lead finger wrap (at least 240 deg), lead thumb and V azimuth prior conformity, trail-hand gap series (at most 5 mm), wrist-to-template attachment residual (at most 3 mm), per-hand wrench feasibility, and render contact-sheet specification across engines. |
| 2026-10-30 | #14114 | Per-hand force and mobility ellipsoids at hand-club interface in MuJoCo videos |
| 2026-10-30 | #14119 | Attach visual grip hands to wrist follower frame and scale wrist-to-grip origins by hand length |
| 2026-10-30 | #14112 | Add SAP-4b drive-mode switch and paired STM sensitivity receipt |
| 2026-10-30 | #14113 | Adds an optional --event-captions flag to src.tools.native_viewer_export (and ExportSettings.event_captions / HudInfo.event_caption) that draws the active anatomical swing event line (Event: address, Event: top, Event: pelvis reversal, Event: impact, Event: finish) along the bottom HUD when enabled. |
| 2026-10-30 | #14111 | Disarm the root conftest hang watchdog in pytest_unconfigure (ignore SIGUSR1, close the dump pipe, and terminate/reap the watchdog subprocess) and exit the watchdog immediately on stdin EOF so late SIGUSR1 signals during interpreter shutdown cannot kill pytest with exit code 138. |
| 2026-10-30 | #14110 | Adds the HRG-H2 (hrg-h2-palm-thumb-pad-v1) compliant palm-thumb pad subsection to docs/research/human_realistic_golfer/human_realistic_golfer.tex documenting the separated_v2 sphere-capsule contact law, 2.0 mm hand-drift gate, preload sensitivity, timestep-halving impact convergence, and unit test verification. |
| 2026-10-30 | #14108 | Adds stdio Model Context Protocol (MCP) JSON-RPC 2.0 adapter exposing describe_engines, submit_run, get_run, and fetch_artifact tools over the headless simulation run service with Private Mode and auth checks at the service boundary. |
| 2026-10-30 | #14107 | Adds CI smoke verification running a minimal case through the ud-sim CLI, asserting zero Qt imports in sys.modules and verified succeeded status with contract and falsification testing. |
| 2026-10-30 | #14105 | Implements ud-sim run batch CLI dispatching simulation cases through SimulationRunStore and SimulationWorkerPool, writing run records and output envelopes to configurable results root, returning non-zero exit on failure, with console script registration and CLI-API equivalence falsifying tests. |
| 2026-10-30 | #14103 | Result envelope records repo SHA, engine version, and input sha256; numerical integrity gate recursively catches NaN and Inf in outputs; schema-invalid or NaN-emitting runs force failed state with structured diagnostics. |
| 2026-10-30 | #14100 | Runs execute in isolated worker subprocess outside event loop with wall-clock timeout and concurrency bound; worker reaped before cleanup; Linux rlimits applied and documented as verified only on Linux. |
| 2026-10-30 | #14098 | Atomic per-run record under configurable results root; strict illegal lifecycle state transitions (e.g. succeeded->running raises); disk quota pruning marking pruned runs visibly expired. |
| 2026-10-29 | #14096 | Rotate the 369 oldest SPEC.md section 12 rows (dated up to 2026-10-24) verbatim into a third pinned block of docs/spec/CHANGELOG_ARCHIVE.md; SPEC.md 349,968 to 269,881 bytes under the unchanged 350,000-byte cap; the change-log gate reads every archived row block |
| 2026-10-29 | #14093 | Versioned schemas for RunRequest, RunRecord, and ResultEnvelope exported from pydantic models |
| 2026-10-29 | #14084 | Design-manual Chapter 69 documenting interface capability ellipsoids, operational-space equations, Okabe-Ito styling, and governance integration |
| 2026-10-29 | #14083 | Cross-engine parity test suite asserting matrices, ranks, eigenvalues (1%), axes (2°), and capacity ellipsoids across MuJoCo, Drake, and Pinocchio |
| 2026-10-29 | #14075 | Drake capability adapter emitting acceleration and force capacity ellipsoids per grip point |
| 2026-10-29 | #14069 | Capacity wireframe glyphs for MuJoCo, Meshcat, and matplotlib render backends (CAP-5b) |
| 2026-10-29 | #14078 | Carry velocities v through SwingInput and expose interface bias force and point_jdot_v |
| 2026-10-29 | #14073 | Linear radius scaling, legend scale bar formatting, dashed clamp styling, and Okabe-Ito yellow trail hue rule for capability ellipsoids |
| 2026-10-29 | #14048 | CAP-8 (#14038): Drake capability adapter at the hand-club interfaces |
| 2026-10-29 | #14076 | Pinocchio capability adapter emitting acceleration and force capacity ellipsoids per grip point |
| 2026-10-29 | #14065 | Evaluate glass conductivity from temperature only; drop power-density heating in default model. |
| 2026-10-29 | #14071 | MuJoCo capability adapter emitting acceleration and force capacity ellipsoids per grip point |
| 2026-10-29 | #14012 | HRG-E4: web anatomical event table fetches its document from the API (client + container); feature_parity note corrected |
| 2026-10-29 | #14044 | CAP-5a (#14038): Ellipsoid display builder: linear percentile scale, legend scale bar, clamp styling and hue rule |
| 2026-10-29 | #14049 | CAP-9 (#14038): Pinocchio capability adapter at the hand-club interfaces |
| 2026-10-29 | #14042 | CAP-3 (#14038): Velocity plumbing in the native-viewer exporter path (q, v, J̇v, J̇c v) |
| 2026-10-29 | #14067 | CAP-7: Dynamically consistent force-capacity core |
| 2026-10-29 | #14064 | CAP-6: Exporter option --interface-ellipsoid with a --hand-mobility alias |
| 2026-10-29 | #14055 | Add interface-ellipsoid kind/provenance contracts and engine parity ledger (CAP-0) |
| 2026-10-29 | #14028 | Drake GUI no longer crashes after MeshCat starts and opens the v2 meshed golfer with a Drake-vs-MuJoCo parity check |
| 2026-10-29 | #14022 | EllipsoidGlyph + MuJoCo ellipsoid drawing for native_viewer_export |
| 2026-10-29 | #14018 | Add the cross-engine perturbation receipt contract (spec hash, g, dt, integrator, seed, interpolation mode per engine) and its fail-closed validator; the generator and deferred receipt follow separately |
| 2026-10-29 | #14013 | fix(motion-matching): L-BFGS-B stop reason is fail-closed (ABNORMAL exits are error, not max_iterations) and a non-finite trial no longer ends the run or freezes best-iterate tracking |
| 2026-10-29 | #14015 | HRG-Q1: OpenSim mass-matrix and gravity qualification cell against the spec-derived v2 reference (skips without OpenSim) |
| 2026-10-29 | #14019 | NSX-83: add the ClubheadSeries to RigidClubState adapter and constant-twist event location feeding the shared impact outcome map. |
| 2026-10-29 | #14016 | NSX-24: route ContactForceAllocator and MultiEngineTorqueAllocator through one feasible_set_from_frame seam (bitwise-identical numerics; allocate_trajectory routing still open) |
| 2026-10-29 | #14017 | Correct cross_engine_v1 dependency status: the CC-7/9/10 draft PRs were closed unmerged, no comparison has been run |
| 2026-10-29 | #14014 | R4 cross-engine address knee flexion check over the committed receipts (scripts/address_knee_engine_check.py): per-engine disagreement over 0.1 deg, unavailable engines with reasons, fail-closed on malformed receipts |
| 2026-10-29 | #14046 | CAP-6 (#14038): Exporter option --interface-ellipsoid with a --hand-mobility alias |
| 2026-10-29 | #14043 | CAP-4 (#14038): MuJoCo capability adapter at the hand-club interfaces |
| 2026-10-29 | #14035 | HRG-D3: render_golfer_realism_showcase --v2-spec renders labelled address/top/impact stills of the full-body-v2 trunk visuals; GL stills still need a GL host |
| 2026-10-29 | #14062 | Guard xwininfo and xwd dependency checks in OpenSim visualizer capture |
| 2026-10-29 | #14058 | Correct 6x6 mobility scaling by multiplying angular rows by L |
| 2026-10-29 | #14056 | CAP-1: acceleration_capacity ellipsoid and drift_acceleration in operational_space |
| 2026-10-29 | #14054 | CAP-2: torque-limit provider adapting CapacityVector to (B, tau_lo, tau_hi) with provenance |
| 2026-10-29 | #14034 | ML-WS-8: ProposalInitializer protocol and --neural-mode preview warm-start hook into MJX knot optimiser |
| 2026-10-29 | #14033 | HRG-HX4 part 3: wire GripPose grip_force_limit_n through require_grip_force_limit_enforceable to MuJoCo and Pinocchio ClubOnBushings, enable weld_bushing in capability inventory, and verify club retention below limit and slip above limit |
| 2026-10-29 | #14032 | Bump tornado 6.5.10 to 6.6 for CVE-2026-116577, CVE-2026-115927 and CVE-2026-116578, and msgpack 1.2.1 to 1.2.3 in the Docker images for CVE-2026-114613 (no audit waiver) |
| 2026-10-29 | #14029 | Catch TypeError and probe availability in cross-engine builder and degrade uninitialized engines to stub |
| 2026-10-29 | #14026 | MuJoCo adapter for per-hand constrained mobility W = J A J^T and effective masses at each grip point (HCM-3a) |
| 2026-10-29 | #14020 | Add operational-space mobility matrix, velocity/force ellipsoids and spatial transport |
| 2026-10-29 | #14021 | Thread one ResolvedHandSpec (grip style, strength, handedness, hand length) through every engine emitter |
| 2026-10-29 | #14001 | Hands close-up camera tracks the kinematic grip midpoint from the club pose, with the overlay on or off |
| 2026-10-29 | #14008 | Taper the shared visual forearm 20 percent toward the wrist (appearance only; inertias unchanged) |
| 2026-10-28 | #14010 | Real-engine probe catches TypeError and verifies engine usability before tagging real backend |
| 2026-10-28 | #14030 | Wire fail-closed trunk plausibility screening gate into OpenSim golf motion input (#13434) |
| 2026-10-28 | #13761 | HRG-HX4 part 3: wire GripPose grip_force_limit_n to MuJoCo and Pinocchio ClubOnBushings through require_grip_force_limit_enforceable, set weld_bushing: true in capability inventory, and verify club retention below limit and slip above limit |
| 2026-10-28 | #14023 | Replace fixed 20% cross-engine bound with sensitivity-derived tolerance bands (SAP-5) |
| 2026-10-28 | #13999 | Graft pelvis_frame_from_spec accepts HIP_MIRROR-conjugated hips |
| 2026-10-28 | #13989 | Split WSCG build_outputs into record helpers under the 100-line budget and retire its issue 9233 budget exception (part 3, closes the 2026-10-31 budget rows) |
| 2026-10-28 | #13988 | Add sensitivity fields (FTLE, sigma-max, agreement horizon) to pendulum parity receipts (SAP-4) |
| 2026-10-28 | #13986 | \ Verify engine Docker cache contract and guard against uncontracted conda environment creation per CACHE_CONTRACT.md\ |
| 2026-10-28 | #13982 | Drake motion matching: catalog finite-difference generalized accelerations in simulate_with_coefficients (UD-36) |
| 2026-10-28 | #13980 | Catalog constant static friction contract in contact_law_kernel for torsional_moment_kernel and link Epic #13757 (UD-33) |
| 2026-10-28 | #13983 | OpenSim spine: catalog coordinate unit-speed probing in inverse_dynamics _u_indices (UD-39) |
| 2026-10-28 | #13976 | Clarify VelocityRepresentation origin convention in docstrings, documenting evaluation at base reference point / center of mass vs Featherstone world origin O and linking Epic #13789 (UD-13) |
| 2026-10-28 | #13973 | Enforce engine availability assertion and cite Simscape baseline prerequisite (UD-26) |
| 2026-10-28 | #13975 | Clarify and assert zero-linear-velocity contract in single_floating_body_h_g, documenting zero linear Coriolis bias under center-of-mass frame conventions and linking Epic #13789 (UD-14) |
| 2026-10-28 | #13939 | HRG-HX4 part 1: per-hand GripPose grip_force_limit_n (default unlimited), validation, and fail-closed force_limit_enforcement inventory flag; every engine raises on a finite limit until the bushing-law cap lands (option c) |
| 2026-10-28 | #13963 | Require _advance_to to reach target time within substep budget (UD-37) |
| 2026-10-28 | #13945 | Pin pytest <9.2.0 across repository dependencies and CI workflows |
| 2026-10-28 | #13944 | Add OSL-4 window sampling unit test for lift contact sheets |
| 2026-10-28 | #13960 | Enforce both upper bound and zero transverse force in check_static_equilibrium (UD-30) |
| 2026-10-28 | #13958 | Allow MacDonaldHanzelyModel and constant-coefficient models to use declared cl without 0.155 constant-spin clamp |
| 2026-10-28 | #13954 | OpenSim: correct SimTK quaternion ordering documentation in coord_map (UD-12) |
| 2026-10-28 | #13950 | Pinocchio viz: adjust 1-based impact_idx to 0-based indexing in error_timecourse (UD-23) |
| 2026-10-28 | #13942 | Extract the WSCG case power channels and metrics record into run_two_hand_wscg_case, reduce _analyze_case to a short shell and retire its issue 9233 budget exception (part 2). |
| 2026-10-28 | #13948 | Restore docstrings in motion_matching cost term helpers (UD-20) |
| 2026-10-28 | #13934 | Architecture budget: full-scan mode with checked-in baseline ratchet (UD-25) |
| 2026-10-28 | #13933 | Motion matching: architecture guard and canonical _geodesic helpers (UD-24) |
| 2026-10-27 | #13941 | HRG-HX4 part 2: bushing_wrench force_limit_n caps the bushing force magnitude, direction kept, moment unchanged, default None unlimited and bit-identical (option c, Python bushing law only) |
| 2026-10-27 | #13937 | Extract the WSCG case input contract and grip-wrench signals into run_two_hand_wscg_case, part 1 of the _analyze_case budget split. |
| 2026-10-27 | #13936 | Bump dnspython 2.8.0 to 2.9.0 in both lock files to clear CVE-2026-114605 from pip-audit |
| 2026-10-27 | #13927 | Pinocchio residual: append regulariser row and impose torque bounds (UD-02) |
| 2026-10-27 | #13862 | Renew hash-frozen research budget exceptions to 2027-01-31 under #13853. |
| 2026-10-27 | #13929 | EnhancedBallFlightSimulator: route deterministic aero through Rust facade (UD-03) |
| 2026-10-27 | #13920 | Unify solver_status contract and provenance across all four physics engines |
| 2026-10-27 | #13924 | Project Pinocchio analytical orientation Jacobian onto relative rotation axis (UD-01) |
| 2026-10-27 | #13925 | Tighten MuJoCo mj_inverse test tolerances and replay refinement (UD-15, UD-16) |
| 2026-10-27 | #13917 | Branch orientation cost on q_orientation_repr and enforce body_marker precondition |
| 2026-10-27 | #13921 | Enforce 1e-6 relative tolerance in ball flight Rust/Python parity test |
| 2026-10-27 | #13919 | Remove unused signature bind and memoize inspect.signature in contract decorators |
| 2026-10-27 | #13913 | Add GripGeometry source of truth with presets and USGA rules validator |
| 2026-10-27 | #13910 | align tendon compliance and active force-length width with Thelen 2003 |
| 2026-10-27 | #13916 | Soft-fail divergent rollout evaluations in MuJoCo fit_swing with finite penalty |
| 2026-10-27 | #13911 | implement cited GripFrictionBand and combined squeeze vector bound |
| 2026-10-27 | #13907 | \ Route C3D analog and reader CoP through canonical center of pressure\ |
| 2026-10-27 | #13839 | Regenerate the proximal-distal release claim review and manifests after the de Leva provenance change. |
| 2026-10-27 | #13906 | \ Fail cross-engine validation when deviation exceeds tolerance\ |
| 2026-10-27 | #13838 | Option A MuJoCo swing-recovery trace fixture; reuses triple_pendulum_spec segments in humanoid_robotics.option_a.plant. |
| 2026-10-27 | #13889 | \ Zero friction cone capacity in tension\ |
| 2026-10-27 | #13908 | \ Rotate backspin axis with azimuth and align sidespin with vertical\ |
| 2026-10-27 | #13855 | Per-engine step-size convergence study and exact torque switch-time handling |
| 2026-10-27 | #13900 | Render workers put the interpreter's base_prefix lib dir first on LD_LIBRARY_PATH, because opensim's Linux __init__ overwrites it with PATH; this fixes the requires_opensim _ctypes ABI failure |
| 2026-10-27 | #13897 | Lift render worker PYTHONPATH uses shared worker_env() (repo roots only), fixing requires_opensim _ctypes ABI failure |
| 2026-10-26 | #13860 | Add WSCG masked-JSON parity test scaffold for budget-split PRs. |
| 2026-10-26 | #13856 | Remove stale urdf_exporter _add_revolute_joint parameters budget exception. |
| 2026-10-26 | #13832 | feat(lifting): CLI scripts for OSL-8 showcase lift videos; feat(lifting): render_opensim_lift_video public API for OSL-8 export |
| 2026-10-26 | #13833 | feat(lifting): headless OpenSim lift render worker and video export facade |
| 2026-10-26 | #13835 | feat(lifting): full-motion lift targets and muscle solve adapter for video |
| 2026-10-26 | #13840 | ANSUR II stature-tied hand length and breadth (HRG-HX3). |
| 2026-10-26 | #13843 | Fast-tier test selection now runs the monolith register test for src/ changes |
| 2026-10-26 | #13841 | ML-WS-3: capture-A post-impact replay audit receipt and tests |
| 2026-10-26 | #13845 | feat(lifting): lift video force overlays, muscle coloring, and HUD legend |
| 2026-10-26 | #13823 | feat(lifting): barbell visual geometry and lift video camera framing |
| 2026-10-25 | #13493 | Docs: after-one-solution workflow mapping, runnable example and smoke test for loop_nullspace |
| 2026-10-25 | #13467 | muscle_fiber: affine-hull-aware fibre dimension (implicit equalities) and hit-and-run sampling in hull coordinates; corrected dim claims |
| 2026-10-25 | #13448 | R9a evidence: MeshCat appearance render script, MuJoCo stills, and receipt (#12688) |
| 2026-10-25 | #13820 | Qualify HRG full-body-v2 mass and gravity in Drake |
| 2026-10-25 | #13817 | Specify HRG-HX5 hand proxy decision and implementation acceptance gates |
| 2026-10-25 | #13816 | Add SO(3) observability evidence for grip fitting |
| 2026-10-25 | #13813 | Add Benettin largest Lyapunov exponent check and receipt for canonical triple pendulum |
| 2026-10-25 | #13807 | Explicitly load pytest-timeout in motion-matching smoke |
| 2026-10-25 | #13810 | Retire the remaining local chat UI builder compatibility declarations |
| 2026-10-25 | #13693 | Split proximal-distal research docs under doc size budget (#12851) |
| 2026-10-25 | #13808 | Route remaining MATLAB and Simscape gravity literals through canonical standard gravity |
| 2026-10-25 | #13657 | Pin Tools 160c9c, sync child APIs, reconcile impact evidence, and adapt voice routes |
| 2026-10-25 | #13694 | Harden public-repo workflow fork boundaries and least-privilege permissions (RM#1989). |
| 2026-10-25 | #13484 | OS-9 re-registers the tour-marker model on the address hold with anatomical priors and a plausibility gate; OS-8 trunk angles were from a mirrored registration |
| 2026-10-25 | #13521 | joint reaction loads for deadlift, snatch, and clean and jerk |
| 2026-10-25 | #13799 | Route UD-owned Python gravity values and MJCF gravity through the canonical constant, guarded by a tested literal scanner. |
| 2026-10-25 | #13474 | Consolidate Pinocchio topology contact simulation onto shared G6 model to fix swing replay divergence |
| 2026-10-25 | #13543 | HRG-E4 slice: desktop and web anatomical event table view with a shared golden fixture and a feature_parity gap entry (web fetch awaits #13538) |
| 2026-10-25 | #13696 | Repair heavy drake/jaxsim CI lanes and align analytic Drake pendulum reference inertia and gravity (#13017). |
| 2026-10-25 | #13797 | Unify triple-pendulum parameters and correct MuJoCo gravity plane |
| 2026-10-25 | #13697 | Document fast/full tier contract linkage in ci-standard.yml and clarify post-merge P90 observation follow-up (#13577). |
| 2026-10-25 | #13731 | Prove partial UNBOUNDED envelope frames reach the NSX plot model (#13150). |
| 2026-10-25 | #13606 | Add a zero-side consistency shim for HARD_ZERO_TRAIL allocation and reject algebraically inconsistent zero-side systems. |
| 2026-10-25 | #13803 | Add audited per-engine hand capability matrix and frame contract |
| 2026-10-25 | #13747 | Retire the child chat UI builder body under the verified pinned Tools module alias. |
<!-- prettier-ignore-end -->
---

SPEC MAINTENANCE RULES:

1. WHEN TO UPDATE: Any PR that adds, removes, or changes functionality
   described in this spec MUST include a corresponding spec update.

2. WHO UPDATES: The PR author (human or agent) is responsible.

3. CI ENFORCEMENT: The spec-check workflow will flag PRs where source
   files changed but SPEC.md did not. This is a blocking check.

4. REVIEW: Spec changes should be reviewed with the same rigor as code.

5. VERSION: Bump the Spec Version field when making substantive changes.
   Use semver: major (structure change), minor (new features), patch (corrections).
