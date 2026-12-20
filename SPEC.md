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
  (symbolic solver router, issue #8675; later retired to Tools-canonical in #16497).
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

Rows dated up to 2026-11-27 (about 2,900 of them), the per-pull-request sections that had accumulated before section 1 and after this section, and the pre-2026-10-12 change-log table live verbatim in [`docs/spec/CHANGELOG_ARCHIVE.md`](docs/spec/CHANGELOG_ARCHIVE.md) (UpstreamDrift#9415, #13095, #14095, #15882, #16230). This table is the live log: new rows go here, newest first.

<!-- prettier-ignore-start -->

| Date | PR | Changes |
| --- | --- | --- |
| 2026-12-20 | #16929 | fix(model-generation): far COM is not stable on degenerate support (FC-020); mark TestStaticStability unit and cast mock links for mypy |
| 2026-12-20 | #16918 | Renew Dec31 sunset cohort: shadow 2027-04-30, ownership 2027-03-31, scoped evidence waivers 2027-02-26 (Refs #16917) |
| 2026-12-20 | #16907 | Add a deterministic npm advisory-delta gate: base and head lockfiles are audited together and only newly introduced high/critical findings, keyed by (advisory id, package), fail pull_request and merge_group runs; wired into quality-gate |
| 2026-12-20 | #16923 | Normalize CRLF line endings in scripts/ci/advisory_delta.py and its test so fresh checkouts stay clean for the companion check |
| 2026-12-20 | #16906 | Heal a ThemeManager bound to a deleted window before the cross-engine dashboard applies its theme |
| 2026-12-20 | #16873 | CI Standard no longer forces its UI-changed flag on merge_group runs, so the live npm audit cannot block every merge queue entry; the audit now runs on pull_request only and as an advisory scheduled job |
| 2026-12-20 | #16947 | Wire Simple mode Steps 2 and 3 into the capture rig panel: per-camera angle and auto-exposure assignment plus calibration verdict with preview-only continue |
| 2026-12-20 | #16863 | Pure-logic Simple-mode Steps 2 and 3: camera angle/exposure assignment rows (unknown readings read Unavailable) and a calibration verdict where a preview-only calibration can never pass; Qt wiring is a follow-up |
| 2026-12-20 | #16890 | Headless capture_rig Step 2/3 readback verifier and preview_only tier lock |
| 2026-12-20 | #16857 | capture_rig: record --hackmotion supervises the hacking-motion API v1 sidecar (stdin token, kill-on-close job or parent-PID watchdog, loud port collision), owns session/swing UUIDs, prompts windowed wrist taps and writes an imu manifest block with partial_imu and ADR-0041 timing quality |
| 2026-12-20 | #16910 | capture_rig P1: match MLM2PRO shots to marked swings by host receipt time, delivery delay labelled unknown, ambiguity reported not guessed |
| 2026-12-20 | #16862 | capture_rig P1: camera_health.py (FPS/drop counters, skew, throttled HUD cadence, live verdict), settings-backed |
| 2026-12-20 | #16855 | capture_rig Simple mode: plan resolver (exact view-set match, no nearest plan), Step 4 Record and Step 5 Review widgets, resume-at-Record |
| 2026-12-20 | #16861 | capture_rig: Simple mode shell (QStackedWidget over the shared controller), 5-step stepper, Connect step with Live/Stalled/Missing camera chips and bounded bind timeout, persistent error banner; Steps 2-3 follow in #16854 |
| 2026-12-20 | #16868 | capture_rig: turnkey `launch` command and Windows launcher scripts that run the doctor preflight first and start the GUI only when it passes |
| 2026-12-20 | #16859 | capture_rig: headless doctor preflight subcommand (detect-only Code 10, 750ex port, venv, OneDrive, topology, exposure, disk checks) |
| 2026-12-20 | #16903 | fix(ci): anchor code-quality review diff at merge base so stale PR branches do not audit main-side files |
| 2026-12-20 | #16774 | Replace removed club_swing_dataset .mat references with a documented synthetic fixture pair |
| 2026-12-20 | #16761 | Add hash-pinned golden JSON fixtures for the event-section impact outcome map (panel th_bba5775c13e7): live-wired deterministic export of nominal, null-space face-closure and grazing cases under a canonical float64/12-decimal quantisation, with SHA-256 tamper detection, pre-coercion bool/NaN/Inf rejection and a subprocess PyQt6-freeze guard. |
| 2026-12-20 | #16753 | The CI Engine Models drake URDF drift gate now materialises the pinned Tools tree via fetch-pinned-tools instead of relying on leftover submodule content in a reused runner workspace; adds a workflow-contract regression test |
| 2026-12-20 | #16750 | Re-pin the manufactured-solution record's governed source digest, which 3aa1595f12 committed against an uncommitted draft of `from_de_leva.py` and which kept CI Optional Stack red for ten consecutive scheduled runs (#16743), and move the pin-currency check into the unit lane so the pull request that breaks a pin fails instead of the schedule. |
| 2026-12-20 | #16775 | Fix MyPy Baseline failure in CI Standard (DriftControlMixin.is_initialized property stub and refreshed full_src_mypy_baseline.json) |
| 2026-12-20 | #16794 | Full-src mypy baseline matches diagnostics by path and message instead of line, the prerequisite for gating pull requests on it |
| 2026-12-20 | #16751 | Adopts the Two-Schema Angular-Speed and Energy-Transfer Reporting Standard |
| 2026-12-20 | #16754 | Add noise-floor lock and Runs 2, 4, 5 acceptance protocol for Panel th_2bfb9bb4448c (orthogonal mobility grid, torque-angle closure/dissipation separation, paired signed FSP sequencing gate) |
| 2026-12-20 | #16780 | MuJoCo Runs 2, 4, 5 executed: Run 2 fails its effect gate in all ground modes (a 0.05 N s grip pulse moves only directional mobility by >5%); Run 4 passes (closure <=1%, ideal 0 J vs damped dissipation); Run 5 passes (torso, arm, club) |
| 2026-12-20 | #16749 | Run 3 equal-work trial harness on coupled-trunk golfer: real MuJoCo half-sine drives bisected to equal 5J positive work (coupled vs uncoupled lumbar vs shoulder) from the equality-feasible rest state nearest qpos0, failing closed on an infeasible start (>5 deg projection), a failed noise-floor gate, or a MuJoCo bad-QACC instability. On the exported golfer the native grip needs ~1.58 rad of wrist rotation to close, so Run 3 currently reports blocked_infeasible_start. |
| 2026-12-20 | #16779 | Run 3 blocked results now carry a diagnostic relaxed_start_probe: lifting the 5 degree start bound alone still fails the noise-floor gate on the exported golfer (eta_floor measured in the probe), so unblocking needs a feasible grip from the exporter. |
| 2026-12-20 | #16756 | Added the MuJoCo asteroid free-body mass-ratio x force-line sweep (Run 1) |
| 2026-12-20 | #16824 | Run 5 segment angular speeds reported as two-schema Schema A records (absolute norm, signed component, relative norm) with a per-step triangle-bound postcondition |
| 2026-12-20 | #16834 | biomechanics: Schema A angular-speed composition check over distal/proximal/joint peak triples (Refs #16735) |
| 2026-12-20 | #16825 | Add the fail-closed cross-run rollup gate for MuJoCo verification Runs 1-5 over #16739 Two-Schema receipts |
| 2026-12-20 | #16733 | Canonical capsule size[1] is a half-length; the URDF exporter now writes 2 * size[1] as the length of its substitute URDF cylinder, while MJCF passes the size through unchanged. The convention is documented on Geometry and in the canonical YAML header and pinned against the spec's limb offsets and inertias. |
| 2026-12-20 | #16734 | DriftControlDecomposer zeroes actuator torque for the drift path instead of commanding ctrl=0 |
| 2026-12-20 | #16725 | Ported the WSCG 2D ZTCF/ZVCF presentation structure to a license-free planar MuJoCo club model: grip equality multipliers give the two hand-on-club forces, guarded against qfrc_constraint, with base/ztcf/zvcf/delta tables in the archived column naming and 11 TDD/DbC tests. |
| 2026-12-20 | #16746 | Added a license-free quantitative parity audit comparing the planar MuJoCo WSCG BASE/ZTCF/ZVCF/DELTA tables with the archived MATLAB reference on planarity, grip separation, delta/work bookkeeping, force share, cancellation and additivity. |
| 2026-12-20 | #16762 | Make MASTER_SCRIPT_ZTCF_ZVCF_PLOT_GENERATOR a single validated entry point that restores caller state and returns its tables |
| 2026-12-20 | #16722 | Optimize WSCG presentation tables with a strict CSV parity harness and a shared row extractor |
| 2026-12-20 | #16884 | Add the staging-only face-match orchestrator and MuJoCo appearance-only manifest gate |
| 2026-12-20 | #16946 | Rigged-deformation QC gate for NecroMatcher face identity: jaw-open and neck-turn probes with fail-closed DbC contracts |
| 2026-12-20 | #16817 | Out-of-process headless Blender albedo bake invocation contract with zero in-process GPL imports (#16719) |
| 2026-12-20 | #16740 | Adds model_appearance/face_fit.py: deterministic bounded multi-view least-squares fit of one shared masked HeadIdentity with per-view expression nuisances over a weight-masked head_morph landmark basis, plus held-out view scoring, as Phase 1 slice 2. |
| 2026-12-20 | #16778 | Head identity seals the neck: face_weights is zero on every vertex the exported head base (narrow_head_base) moves, the seal follows its sloped jaw line and flat floor, and HeadIdentity rejects any delta that carries a vertex into the seal; largest_safe_scale and IdentityBoundary.sealing_hold added. |
| 2026-12-20 | #16771 | Guard test: no luminance-derived normal map is generated or wired into the MuJoCo head assets (NecroMatcher Phase 1) |
| 2026-12-20 | #16723 | Adds model_appearance/head_identity.py: hairline/ear/neck-ring boundary mask measured on the pinned CC0 head, bounded masked per-vertex bind deltas and a face-box-normalised landmark RMS metric, as Phase 1 slice 1. |
| 2026-12-20 | #16747 | Adds model_appearance/face_qc.py (SFace cosine + held-out landmark RMS likeness gate) and face_provenance.py with a pinned, validated checkpoint licence manifest and a zero-GPL-import guard, as Phase 1 slice 3. |
| 2026-12-20 | #16769 | Adds model_appearance/face_pose.py: weighted Umeyama similarity alignment of one photo's landmarks into the canonical head frame on rigid anchor rows, proper rotation only, occluded rows kept NaN and fail-closed anchor contracts, as Phase 1 slice 4 ahead of face_fit. |
| 2026-12-20 | #16934 | Adds model_appearance/face_determinism.py: a cross-host determinism benchmark for the likeness QC gate that pins the SFace ONNX sha256 (from the provenance manifest), OpenCV build, 5-point alignment template digest and thread count, and fails closed on any pin mismatch, verdict disagreement or SFace-cosine/landmark-RMS spread past stated Phase 1 bounds. |
| 2026-12-20 | #16705 | Incorporate Ben Hogan rev9 hm08 face refinement assets and contract tests |
| 2026-12-20 | #16703 | Repair the weekly Heavy Integration Tests install by materialising the pinned Tools roots, and add a Scheduled Failure Watch lane that files one issue when any workflow fails two consecutive scheduled runs and withholds the all clear when a lane's sweep fails. |
| 2026-12-20 | #16784 | build_hooks.py pinned-Tools refusal names the searched root and the fix |
| 2026-12-20 | #16776 | Install coverage-shard dependencies and keep shard coverage through collection errors so the weekly heavy lane can combine |
| 2026-12-20 | #16865 | Guard every CI job that installs the project to fetch the pinned Tools first, with a shrink-only known-gap ledger |
| 2026-12-20 | #16793 | build_hooks fetches the exact pinned Tools gitlink when a CI/release build finds vendor/ud-tools empty, then re-verifies it |
| 2026-12-20 | #16698 | Salvage unique NaN/inf reduced-mass and zero-approach impulse tests from duplicate PR #16695 after #16691 landed the COR DbC fix for #16687 on main |
| 2026-12-20 | #16709 | Add a visual-only geom separation lint for MJCF club-head assets |
| 2026-12-20 | #16748 | added camera frustum parity and NaN-free mesh vertex-normal contracts for headless vs interactive viewports |
| 2026-12-20 | #16690 | Add DbC invariants and finite-difference Lagrangian parity tests to RNEA so invalid models and non-finite state are rejected and multi-DOF torques match an independent reference. |
| 2026-12-20 | #16691 | Bound the rigid-body clubhead-ball COR kernel with Design-by-Contract preconditions (COR in [0, 1], positive reduced normal mass, approaching contact) and a finite, non-negative normal-impulse postcondition, with failing-first pytest coverage. |
| 2026-12-20 | #16700 | Run the committed divergence inventory check on pull_request as well as merge_group so PR authors see stale inventory before queue admission. |
| 2026-12-20 | #16699 | Pin blade-head bounds edge contracts: family type checks on nominal/validate, blank unit rejection, equal limits, NaN containment, read-only registry, round-trip validation. |
| 2026-12-20 | #16634 | Unit-tag syngas water content curve rows (Tools#6357 companion) |
| 2026-12-20 | #16658 | Converge syngas water calculator copies on pinned Tools so curve rows are unit-tagged |
| 2026-12-20 | #16639 | Add scoped mypy error-count ratchet for src/api, src/sim_run and typed shared packages, wired into ci-standard; split from #16620 |
| 2026-12-20 | #16668 | Enforce repo-path references in the doc truth gate and drop the stale leaderboard path from the readiness report. |
| 2026-12-20 | #16618 | Downgrade unsupported PRODUCTION-READY and Full claims to receipt-backed states and extend the doc truth gate to enforce industrial-readiness and cross-engine receipt parity. |
| 2026-12-20 | #16651 | Halve URDF full box extents on MJCF export so golfer.xml carries true MJCF half-extents |
| 2026-12-20 | #16599 | Move 16 unattributed club_swing_dataset .mat payloads and .MATLABDriveTag markers to UD_Capture_Data_Private; add provenance README, gitignore guard, and repo-hygiene CI test; empty the #16527 hold inventory pin so the guard still rejects a re-added payload |
| 2026-12-20 | #16669 | Guard shared spatial inertia construction against non-finite mass, COM and inertia entries and reject an inertia tensor with a negative principal moment |
| 2026-12-20 | #16682 | Slice 1 physics oracle gate: pre-coercion DbC validation, MuJoCo qacc oracle counterfactuals, MJCF half-extents, rust kernel available key |
| 2026-12-20 | #16666 | Pin the Held Club-Swing Dataset Inventory so the Legal Hold Is Executable |
| 2026-12-20 | #16822 | Add read-only Phase 1 hygiene gate for mypy/numpy/pytest toolchain, unbounded core xfails and shadow-waiver TTL/ratchet |
| 2026-12-20 | #16650 | HeadSettings enforces its vocabulary, range, axis and cc0-only cap contract on direct construction, with unit tests. |
| 2026-12-20 | #16791 | Appearance provenance gate for golfer drop folders: clean-room license allow-list, reference-media rejection, composed with intake byte pins (slice 4) |
| 2026-12-20 | #16928 | Add Wave A/B/C watertight mesh and Z-up SI-meter geometry hygiene gate |
| 2026-12-20 | #16643 | Add a shared Gemini Tasks drop intake validator for appearance-only player-model drops |
| 2026-12-20 | #16642 | Wire fitted GolfPose swings into downstream kinematics, biomechanics and analysis consumers |
| 2026-12-20 | #16676 | WP-3 triangulation: validated multi-view capture plus calibrated cameras into derived 3-D joints, failing closed to NaN below two views or above the RMS gate, with a sanitized derived-authority kinematics payload; AffineDrift v1 projection wrapping is deferred to the WP-3 publication slice. |
| 2026-12-20 | #16840 | WP-2 transient trimmed-clip handling: clips live only in a private 0o700 temp dir for one processing call, are always deleted, outputs may not reference them, and only a SHA-256 receipt survives (policy from transient_clip_settings.json) |
| 2026-12-20 | #16833 | WP-3 triangulated-marker to golfer IK adapter: ADR 0041 provenance gate, NaN-only missingness, ADR 0059 Bruno 2015 trunk-coupling and residual postconditions, SHA-256 receipt |
| 2026-12-20 | #16845 | WP-2 blur-streak club-head recovery: fill keypoint-missed head frames from a plausible motion-blur streak midpoint, masked never interpolated, model_scenario |
| 2026-12-20 | #16665 | Add Robust Within-Golfer Metric Trend Tracking (Theil-Sen Slope, Noise-Gated Direction) for the WP-2 Coaching Seed |
| 2026-12-20 | #16654 | Add image-plane swing tempo (backswing/transition/impact phases and tempo ratio) derived from the club-shaft track, badged model_scenario per ADR 0041 |
| 2026-12-20 | #16718 | Harden the ADR-0001 publication projection boundary: raise PublicationContractError directly from the camera-identity and mutable-branch-link postconditions and the payload schema check so they stay fail-closed under DBC_LEVEL=off/warn, refuse a missing ReleaseGates declaration with PublicationContractError instead of AttributeError, and document that qualification_evidence is validated but not emitted in the pinned v1 field set. |
| 2026-12-20 | #16760 | map keypoint layouts permissively for markerless detectors without inventing joints |
| 2026-12-20 | #16816 | Add WP-3 triangulation confidence gate: per-view confidence and ray-angle conditioning, core fail-closed, distal NaN quarantine, model_scenario fallback downgrade |
| 2026-12-20 | #16667 | Add the WP-3 multi-view capture readiness gate: 4-8 synchronized global-shutter streams at 164-226 fps, observed capture authority with derived joints. |
| 2026-12-20 | #16912 | Add the WP-2 monocular lifted-3D IK seed contract (clean-weight lifter, root-relative, fail-closed metric scale) |
| 2026-12-20 | #16641 | Add the WP-1/WP-2 output-authority contract: model_scenario badge, non-authoritative, closed claim scopes; enforce it on PreviewSeed and PreviewFit. |
| 2026-12-20 | #16644 | Stage clean-room sand_wedge_56 and blade_putter rev2 assets (staging only) |
| 2026-12-20 | #16670 | Record the realized rev2 wedge loft/bounce and measured frame in STAGING.json, and pin mesh-derived angles in the rev2 asset tests |
| 2026-12-20 | #16671 | Validate iron and wedge clubhead geometric parameter bounds |
| 2026-12-20 | #16655 | Add the #16383 package-root rename readiness tool: an AST scanner and rewriter for the 1,338 module-identity string sites a statement-level codemod cannot see, plus a CI gate pinning that the rename target name is already occupied by src/shared/python/upstream_drift. |
| 2026-12-20 | #16717 | Add the pyproject.toml side of the 16383 rename-prep ledger: a ruled-surface scanner plus CI gate that inventories every package-root site in the build, packaging, lint, type and test configuration, failing closed on any surface or value shape that has no ruling. |
| 2026-12-20 | #16823 | v3.0-rc release gate validator: locked-env pins, zip sidecar/member SHA-256, zip-slip/MAX_PATH/hold-leakage guards and offline smoke gate |
| 2026-12-20 | #16757 | WP-2 muscle ABI: capability-probed OpenSim muscle member table (activation/tendon force required, compliance flag and stiffnesses optional), 4.6 runtime qualification, DbC activation domain, and a non-Millard compliant-tendon fix in opensim_muscle_frame |
| 2026-12-20 | #16922 | Offline plugin discovery and fail-closed ABI-mismatch matrix for OpenSim 4.6 plugins (#16346 slice) |
| 2026-12-20 | #16741 | Add the OpenSim 4.6 zero-fork plugin admission and fail-closed runtime guard |
| 2026-12-20 | #16842 | Add the OpenSim 4.6 headless render contract (AC-06): virtual-display admission and blank-frame rejection |
| 2026-12-20 | #16830 | Add the OpenSim 4.6 frame-alignment parity gate (AC-05): Y-up OpenSim points rotated to canonical Z-up and checked by name against reference points with settings-driven, provisional tolerances |
| 2026-12-20 | #16770 | Add the OpenSim 4.6 finite-state and realization-stage guard (AC-04) |
| 2026-12-20 | #16652 | Reject negative and unrepresentable MultiSenseGolf swing start times |
| 2026-12-20 | #16674 | Add fail-closed MultiSenseGolf PNS contracts, canonical adapter, C3D/force-plate sync bridge and clean-room mount guard |
| 2026-12-20 | #16640 | Run the v2 analysis contract on MultiSenseGolf sessions and carry swing order evidence |
| 2026-12-20 | #16724 | Add the swing-perturbation-dataset-v1 contract and validator |
| 2026-12-20 | #16800 | Sealed cold open-loop perturbation intervention manifest (slice 4): InterventionSpec input object, torque-residual and open-loop gates, canonical SHA-256 seal |
| 2026-12-20 | #16846 | Estimate the local delivery Jacobian around a qualified anchor from the signed one-at-a-time wave, with a linear-support diagnostic (#16159 P1) |
| 2026-12-20 | #16932 | Add Phase P3 versioned dataset export and #13777/#14475 warm-start benchmark gate |
| 2026-12-20 | #16759 | fix(native_viewer_export): hand-arrow gain cannot expand the render length budget (Refs #16153) |
| 2026-12-20 | #16799 | Add the 52-DOF V2 qualification gate (slice 3): fail-closed nq/thigh_l/loft/rigid-shaft, contact, GRF/CoP, tee, clubface and ball-visibility checks; renders stay unqualified (Owner Decision 3A). |
| 2026-12-20 | #16828 | Add B3 GRF/CoP lead-side loading and native contact-pair consistency QC gate (unqualified, Owner Decision 3A hold kept) |
| 2026-12-20 | #16797 | Add B2/B4 driver-impact, tee-height and grip-weld QC gate (unqualified, Owner Decision 3A hold kept) |
| 2026-12-20 | #16792 | Pinocchio closed-loop zvcf/2 adapter delegating to the P1 KKT split, with an analytic 4-bar oracle |
| 2026-12-20 | #16867 | ADR-0062 D4: the pendulum adapter publishes its proximal/distal zvcf/2 control partition |
| 2026-12-20 | #16869 | ADR-0062 D4: the golf-swing pendulum adapter publishes its proximal/distal zvcf/2 control partition |
| 2026-12-20 | #16813 | Control Features Registry renames the v1 compute_zvcf entry to compute_zvbl and gates compute_zvcf_v2 on the declared ADR-0062 capability |
| 2026-12-20 | #16837 | ADR-0062 P2: Simscape adapter declares unsupported, refuses zvcf/2 with the typed error and renames zvcf/1 to compute_zvbl |
| 2026-12-20 | #16696 | ADR-0062 D4 control sub-components: zvcf_control_partition and zvcf_task_nullspace_split in zvcf_v2, gated on direct_operator, with machine-precision contract tests |
| 2026-12-20 | #16871 | Add the ADR-0062 P4 consumer-side contract that publishes a D4 zvcf/2 control split and refuses one whose parts do not sum to zvcf/2 |
| 2026-12-20 | #16697 | Seat the lead hand on the named palm diagonal and refuse a thumb-before-fingers curl plan |
| 2026-12-20 | #16646 | Add the amplitude-thresholded settled-hold chatter gate for unilateral grip contact |
| 2026-12-20 | #16702 | Validate the twelve-golfer catalog contract before delivery export |
| 2026-12-20 | #16710 | Refine golfer portrait and build likenesses: provenance, receipts, coloring and unmeasured Moe Norman mass |
| 2026-12-20 | #16716 | Harden the shared impact-window contract: accept an open-ended swing span (ImpactForce's default 0..inf), reject nonpositive or non-finite duration, and reject a window that overflows to infinity |
| 2026-12-20 | #16679 | Harden golfer delivery bundle packaging: reject SHA256SUMS and zip member names escaping the tree, empty manifest digest files, and missing core receipts with ValueError |
| 2026-12-20 | #16653 | Cross-bind the verified Necromatcher native binding hash to the packaged MJCF in bundle build and verify |
| 2026-12-20 | #16678 | Pillar 1 Tiger 2000 best-match selection over frozen scorecards |
| 2026-12-20 | #16693 | MuJoCo/multi-engine best-match refinement: engine-qualified Tiger 2000 candidates only may win |
| 2026-12-20 | #16712 | WP-2 physics-invariance CI gate for the skinned CC0 body (#15829): body_skin_layer gains seeded_rollout_digest (SHA-256 over a fixed-seed two-second stock mj_step trace) and colliding_visual_geoms (every geom the appearance adds must compile non-colliding in a visual group); test_mujoco_body_skin proves plain/loft/skinned digests alike with two negative controls so neither half can pass by luck |
| 2026-12-20 | #16913 | WP-1 replay pose contract (#15829): ui/src/replay/pose.ts parses a versioned replay_pose.v1 recording (world Z-up, m, s, unit wxyz quaternions; body.*, club and ball tracks; recorded impact frame; bind-pose offsets), samples it read-only and lands impact exactly at any playback rate, with a digest-pinned 6-frame golden fixture proving identical impact transforms at 30, 60 and 144 Hz |
| 2026-12-20 | #16648 | Land the #15824 counterfactual ledger contract kernel: strict finite float64 scalar, vector, matrix and SPD mass-matrix validators that reject booleans before coercion and return immutable defensive copies |
| 2026-12-20 | #16841 | Add WP-3 per-rollout player metrics (elastic power peak, unloading sign change, hand wrench and work) for the shaft-flex counterfactual bundle |
| 2026-12-20 | #16815 | Add shaft-flex/gravity trajectory roll-up consistency auditor with fail-closed DbC and SHA-256 receipt (slice 5) |
| 2026-12-20 | #16826 | WP-4 admitted-interval evidence record: deidentified torque-channel extrema, forward-replay errors, allocation-only/forward-replayed badge and provenance digest computed only on admitted frames of a canonical-v2 Solution Bundle |
| 2026-12-20 | #16777 | WP-3 paired counterfactual intervention harness: shared initial state, seed and CRN draws, isolated intervention channel, WP-1 re-admission and sealed CounterfactualPairReceiptV2 |
| 2026-12-20 | #16915 | WP-1 baseline admission rejects boolean thresholds, identity tolerance and body, height and impact-timing scalars instead of reading True as 1.0 |
| 2026-12-20 | #16677 | WP-0c balance grip null-space projector, CoP support margin, feedback capacity audit and five-channel counterfactual step |
| 2026-12-20 | #16843 | WP-1 admission gate: phase-wise capacity-normalized feedback RMS per swing phase (contract item 2) |
| 2026-12-20 | #16937 | Recompute-verify admitted evidence records (verify_admitted_evidence) with forged-record rejection |
| 2026-12-20 | #16864 | Derive the AffineDriftCompareViewer affinedrift_compare.v1 data from the exported affinedrift-compare/v1 fixture (viewer_fixture adapter, settings-driven labels, viewer-parser mirror validation) |
| 2026-12-20 | #16675 | Add DbC-validated AffineDrift fixture exporter and pilot fixture |
| 2026-12-20 | #16839 | Generated cross-engine parity scorecard from engine_capability_matrix.v2.json with a freshness check (B6) |
| 2026-12-20 | #16683 | Cross-engine parity contracts reusing canonical output, engine, and tolerance contracts |
| 2026-12-20 | #16715 | Pin exact-model Pinocchio/MuJoCo parity for RNEA and tip frame Jacobians on a shared 3R chain, with perturbation checks proving the tolerances are not vacuous. |
| 2026-12-20 | #16798 | Parity scorecard gate for tolerance registry (B5/B6) |
| 2026-12-20 | #16809 | B4 import-lint ratchet: shared analysis, reporting and playback may not import a physics engine directly; the five existing pairs are grandfathered with reasons and the baseline can only shrink. |
| 2026-12-20 | #16899 | feat(opensim-parity): fail-closed .osim XML well-formedness & quarantine gate |
| 2026-12-20 | #16870 | Add the Track B Static Optimization reserve-demand screen (slice A6-1) |
| 2026-12-20 | #16795 | Add the Track B Moco tracking and holdout gate (slice A6-2) |
| 2026-12-20 | #16788 | Club-only slice 4: path continuity and impact-frame tolerance gate (path_impact_gate) |
| 2026-12-20 | #16805 | Canonical-v2 matrix qualification blocks a trial whose WP-4 inverse-dynamics verdict is absent or failed |
| 2026-12-20 | #16796 | Add slice-5 impact badge gate: Wiffle/ProV1 pre-impact equivalence, impulse interval and passivity audit, interval-scoped provenance badge |
| 2026-12-20 | #16844 | Add robust covariance-weighted SE(3) club-frame residual and held-out covariance estimate for club-only retargeting |
| 2026-12-20 | #16938 | Add frozen WP-2 phase alignment map with forged-record verifier |
| 2026-12-20 | #16939 | WP-1: canonical SubjectProfile rejects bool/non-real height and mass (True no longer passes as 1 m / 1 kg); tests pin capture-O and CMU Subject 64 fail-closed resolution on the existing subject_library seam, with no parallel profile type |
| 2026-12-20 | #16713 | WP-1 (public half): pinned capture-O SubjectProfile seam with fail-closed lookup and de Leva body-mass closure; CMU Subject 64 profile stays open pending a stature measurement |
| 2026-12-20 | #16807 | Map CMU Subject 64 C3D marker names to BodyTarget with fail-closed validation |
| 2026-12-20 | #16818 | Add register_subject_profile with mass-closure verification and manifest round-trip persistence |
| 2026-12-20 | #16872 | GRF/CoP WP-3: the offline zero-phase Butterworth now runs within each gated stance interval (filter_wrench_per_stance, stance_intervals) instead of across the whole series, so flight frames keep raw samples and spans too short to filter fall back raw with explicit per-interval provenance |
| 2026-12-20 | #16936 | GRF/CoP WP-3: validate grf_cop_filtering inputs pre-coercion (reject bool, str, None, non-finite, and out-of-range values for times, Fz, hysteresis config scalars, initial_in_contact, origin, and ground_z) |
| 2026-12-20 | #16911 | WP-4 slice: renderer-neutral CopTraceGlyph (segmented CoP trace, time/Fz colour ramp, hollow dashed out-of-hull marks, Fz legend) |
| 2026-12-20 | #16835 | WP-4 slice: CoG marker and gravity-arrow glyphs with off/symbol/arrow/both modes, golfer+club mass toggle and golden JSON fixture |
| 2026-12-20 | #16657 | WP-2 MuJoCo/MyoSuite adapter audit: derive the ground-reaction support-plane height from the model's plane geoms instead of assuming z=0, so a stance on a mat, block or lowered lie no longer reports its CoP on a plane it never touched (measured 0.31 m off for a 0.3 m deck under a 6 N shear, 154% of foot length); no height is claimed when the scene has no single horizontal support plane, an explicit height still overrides, and the contact-frame rotation, condim>=4 couple, geom-order sign and static-equilibrium behaviour are pinned by tests |
| 2026-12-20 | #16645 | WP-1 canonical SimulationOutput (biomechanics) with GRF/CoP, BoS, free moment, golfer CoG; legacy hand_load/reporting re-export and carry canonical fields |
| 2026-12-20 | #16745 | GRF/CoP physics, CoG ground projection and CoP pressure trace for biomechanics Slice 1 |
| 2026-12-20 | #16804 | Enforce exact net-wrench preservation with temporal regularization in OpenSim musculoskeletal_grf |
| 2026-12-20 | #16656 | Add the canonical momentum/energy ledger core with fail-closed frame, unit, and conservation residuals |
| 2026-12-20 | #16686 | Score feedback kinetic matches against the original fit through impact and audit every controller effort hold. |
| 2026-12-20 | #16866 | Model Explorer Kinetic Match dialog over the headless controller (K6): Tools > Kinetic Match runs the shared capability on a background worker and shows the receipt with the HUD null-space note |
| 2026-12-20 | #16808 | Link the kinetic-match procedure from the exporter README, the model-matching status page and the agent lessons (K3) |
| 2026-12-20 | #16663 | kinetic match keeps a bundle's fine effort hold and the tracked run's step policy |
| 2026-12-20 | #16773 | Kinetic-match HUD provenance (K4) and headless Model Explorer controller (K6); force split passed as KineticForceSplit |
| 2026-12-20 | #16924 | Fleet Critic 2026-12-18 pass (docs/critiques/2026-12-18): kinetic-match plausible at any closure drift (High), tracking bands skip pelvis orientation, gain-dominated feedback-opposition ratio, shaft-flex metrics searched past impact, GRF chapter frame/units, self-referential trunk mass audit |
| 2026-12-20 | #16909 | Feedback-tracked kinetic match fails closed on a missing, boolean, non-finite or negative closure residual instead of reporting it plausible |
| 2026-12-20 | #16892 | Bilateral ZTCF/ZVCF club-loop render adapter |
| 2026-12-20 | #16787 | Add a non-widening kinetic-match residual tolerance gate with a canonical SHA-256 receipt |
| 2026-12-20 | #16786 | Headless shaft flex control contract: validated flex, stiffness scale and chain/rigid-fallback switch with body-prefix state projection |
| 2026-12-20 | #16803 | Headless Club Fitting panel view model: head speed, dynamic loft, launch, spin and carry per flex, with settings-driven columns and the owner's limits (F4) |
| 2026-12-20 | #16811 | Expose open-swing shaft model, flex, and stiffness scale in model explorer |
| 2026-12-20 | #16649 | club-fitting flex sweep runs a stiffness-scale axis and keys every sweep row by its label |
| 2026-12-20 | #16801 | Add the F2 rigid-vs-chain comparison gate and the F5 prescribed-hands disclosure envelope gate (Slice 5) |
| 2026-12-20 | #16662 | revise an already-mirrored left-handed spec in with_current_golfer_model instead of refusing it; drop the left-handed carve-out from the golfer model registry and docs |
| 2026-12-20 | #16673 | Align left-handed visual club and skinned hands with the mirrored-spec club-x reflection (#15682) |
| 2026-12-20 | #16858 | Model Explorer demo bundle contract gate: audit against legacy ratchet and golfer registry, warn on legacy fallback |
| 2026-12-20 | #16948 | Add validated golfer backend resolver and strict current-model guard to golfer_model_versions; route hand/body consumers through it |
| 2026-12-20 | #16758 | Integration test chains impact audit, playback summary, impact-zone window and switchable playback; the playback facade now exposes media_time_at. |
| 2026-12-20 | #16836 | Slice 3 sensitivity audit: decompose a recorded Solution Bundle's tau_cmd into PD feedback and feedforward residual and report whether feedback opposes the residual (the panel's gate for adding reference shifts delta_q_ref) |
| 2026-12-20 | #16785 | Fail-closed SI to imperial dimensional gate for flight and rollout results (slice 3) |
| 2026-12-20 | #16820 | Add the blended trail wrist cuff surface step and four-phase swing-margin gate (wrist_blend_gate) with config-driven thresholds |
| 2026-12-20 | #16592 | Add an opt-in smooth wrist weight ramp to the skinned hand. |
| 2026-12-20 | #16688 | ISB address position review: 29-DOF norms, audit/root-cause engine and offline test vectors |
| 2026-12-20 | #16802 | Wire marker_arm_sizing.ArmSizing into segment_fit_acceptance preset comparison and tolerance check |
| 2026-12-20 | #16707 | Size marker-derived arm segments over per-side valid-marker frames with separate upper-arm and forearm scales |
| 2026-12-20 | #16588 | Audit tour driver marker evidence and block unsupported segment-fit acceptance |
| 2026-12-20 | #16821 | Add sealed phased kinematic-fit receipt gate (lead elbow flexion at address/impact, whole-swing/address/to-impact marker RMS non-regression and ceiling) reading the shared segment-fit tolerances |
| 2026-12-20 | #16659 | Post-impact lead-leg fit: non-widening lower-limb ROM guard, Seber-bounded per-side tibial torsion validation and fit, and swing phase-split diagnostics with a fail-closed acceptance gate |
| 2026-12-20 | #16806 | Trunk and shoulder-girdle mass audit against the de Leva trunk share; flags the default added rule's double-counted girdle (0.8455 kg on all four committed anthro specs) without changing any spec. |
| 2026-12-20 | #16831 | Add scapula-follow and girdle skin-gap/stretch evaluator with analytic-only mass guardrail for skinned_cc0 |
| 2026-12-20 | #16908 | Address posture targets, bands and weight are settings with provenance; add a lumbar/thoracic band read-out |
| 2026-12-20 | #16941 | Add a pure settings-driven address posture refit projector: damped spine projection, grip compensation, stationary-feet checks |
| 2026-12-20 | #16819 | Compiled-model physics fingerprint and appearance-only equivalence gate (qpos0, masses, inertias, joint ranges, contact pairs) |
| 2026-12-20 | #16660 | Refit the arms over the whole swing onto the moved skinned wrists: refit_arms_over_swing closes each committed driver-swing frame on the capture model and re-solves it on the skinned_hand_wrists revision, reporting per-frame club carry, wrist-anchor closure, elbow flexion and joint-limit margins (failing-first TDD suite, kinematic only). |
| 2026-12-20 | #16933 | Add skinned-hand clubface-squared grip frame and forearm-cut alignment validator |
| 2026-12-20 | #16783 | Agent API v1 request schema validation and structured error envelope for ud-sim-mcp (slice 1) |
| 2026-12-20 | #16901 | Induced-acceleration gravity-sign and 2-link pendulum audit gate (Slice 2) |
| 2026-12-20 | #16744 | Stage 1 Slice 1 (#14918): immutable evidence-gated AdmittedAnchor contract (q, v, a, tau, lambda) preserving the acceptance.py G1/G2/G3 horizon locks, plus a deterministic open-loop RK4 independent replay verifier that fails closed on feedback leakage, state resets, bool/non-finite coercion, manifold breaks, q-only fits, solver stagnation and gate downgrades. Refs epic #14918; closing slices for S1-2/S1-4 remain open. |
| 2026-12-20 | #16914 | Add a nonlinear exact-event-solve oracle for event projection and saltation (N1) |
| 2026-12-20 | #16814 | Degenerate-optimizer activation-fibre oracle: an interior implicit equality and a mixed fibre show one max-min-slack optimum cannot certify fixed coordinates |
| 2026-12-20 | #16935 | Add Stage-2 N0 disposition ledger verifier that recomputes verdicts and downgrades forged VERIFIED claims |
| 2026-12-20 | #16790 | Add a solver-free strategy frontier Pareto oracle (slice 2): drops infeasible and abstained points, extracts a deterministic non-dominated front and checks relaxing a constraint never worsens it |
| 2026-12-20 | #16885 | E7 load admission primitives and latency budget gate |
| 2026-12-20 | #16812 | Optional max_tolerance_pct on the pointwise torque parity gate so one spike cannot hide in a small mean (P7); default verdict unchanged |
| 2026-12-20 | #16789 | Cross-engine parity integrity hash chain (slice 2): provenance-bound candidate id, sealed canonical envelope with array digests, hash-chain verification; one-bit, pickle and broken-link tampering fail closed |
| 2026-12-20 | #16930 | Add 6-engine cross-engine drift ledger for motion_matching |
| 2026-12-20 | #16708 | State the clubface of the reference the SHOW stills render in receipt.json, so the acceptance evidence names the angle it shows instead of leaving it to be measured by hand. |
| 2026-12-20 | #16661 | Disclose the clubface a same-input reference carries, so a regenerated SHOW bundle that loses the observed face fails a test instead of a render. |
| 2026-12-20 | #16860 | Clubhead face SO(3) frame and impact launch-state DbC contract with export_validated_launch_state facade (SHOW-C7 slice) |
| 2026-12-20 | #16706 | Animate a FlightSummary as an MP4 with the impact overlay, reusing FrameSchedule and the shared H.264 Mp4Writer, and receipt the off-repo video by SHA-256. |
| 2026-12-20 | #16827 | SHOW-C5 closure kernel: strict speed/deviation Pareto front over feasible rungs, trust-region rollback guard, hashed closure receipt |
| 2026-12-20 | #16829 | SHOW-C5: the speed-continuation report gains one 'Max feasible:' line. It says the top target was reached, or names the reached speed as a checkpoint below the target, the stop rung (the first rejected rung above the reached speed) and every torque and kinematic binding on it, or says no binding was named. render_continuation_report's preconditions now raise PreconditionError in the body, so they also hold under python -O. |
| 2026-12-20 | #16714 | SHOW-C3 (#14559): score the trust-region acceptance verdict on the matched model, not only the reduced plant; add optimize_impact_targets_on_matched_swing and wire it into full_body_ladder_run --acceptance |
| 2026-12-20 | #16832 | SHOW-C3 binding constraints: one settings-sourced torque binding threshold (binding_settings.json) shared by the envelope, the matched-model solver and the reduced-plant facade, overridable per spec and fail-closed under python -O |
| 2026-12-20 | #16940 | Harden ImpactTarget pre-coercion DbC against bool/str/overflow measured and target values |
| 2026-12-20 | #16876 | Add paired ML warm-start benchmark comparison ledger (mjx_benchmark_lbfgs60 warm vs cold) with pinned baselines and G1 gate |
| 2026-12-20 | #16685 | Add HRG-H3 palm-thumb retention grip topology and contract |
| 2026-12-20 | #16726 | Bound OpenSim lift render worker timeout inside CI pytest-timeout watchdog |
| 2026-12-20 | #16881 | Predictive Moco receipt records the convergence strategy and run budget |
| 2026-12-20 | #16891 | Add SPN-14b Slice C same-swing OpenSim 4.6 runner, y_up_rh to z_up_rh bushing transforms, and stop-wrench separation bridge |
| 2026-12-20 | #16878 | Record the owner-run licensed spine inventory acceptance as deferred (DV-12755) and correct stale Bruno asset statements in the research reference |
| 2026-12-20 | #16765 | Point B2 at the single Bruno 2015 supplement transcription, record why bruno2015_per_level stays pending, and add Lim 2012 Table I L4-L5 loads |
| 2026-12-20 | #16856 | Add the fail-closed VAR-07 private capture receipt provenance preflight (scripts/ci/verify_12726_receipt_provenance.py). |
| 2026-12-20 | #16768 | NSX-95: the served strategy section ranks requested arms under engine-declared priors and reports reversals, hold-out status and all twelve catalogue strategies |
| 2026-12-20 | #16888 | NSX-95: derive campaign implemented/not-evaluated arms from CATALOGUE, structured not_evaluated export, DbC against available campaigns claiming unevaluated arms |
| 2026-12-20 | #16887 | NSX-94 report now records qualified/NOT_QUALIFIED frame accounting per engine, with the MyoSuite row regenerated on the pinned elbow at the #13717 torques (2/5/200 N m). |
| 2026-12-20 | #16880 | check_swing_provenance fails closed on missing_for_regeneration notes |
| 2026-12-20 | #16894 | Add the R9c Simscape GS3DX R2025b appearance evidence bundle verifier (src/shared/python/model_appearance/simscape_evidence_bundle_verifier.py) with failing-first unit tests (Refs #12690, #12678). Harden it after exact-head review: validate BundleVerificationSettings thresholds, pin schema_version, reject NUL bytes in render paths and duplicate catalog ids, and name the previously hard-coded 52-DOF / foot-symmetry / MOI-triangle constants. |
| 2026-12-20 | #16767 | R9c: receipt the MATLAB R2025b run of test_gs3dx_appearance and gate it headlessly (release, every case passed, appearance hash current) |
| 2026-12-20 | #16781 | check_swing_provenance fails closed on empty, bool, str or non-finite metrics and per-file JSON errors |
| 2026-12-20 | #16766 | Add check_swing_provenance validator: metric-based regeneration verdict (0.1 mm), fail-closed hashes |
| 2026-12-20 | #16902 | Add NSX R2 four-way rank/nullity decomposition and multiplier-gauge verifier: orthogonal actuation projectors with dimension conservation, multiplier-gauge KKT invariance, constraint row-basis gauge comparison, fail-closed DbC |
| 2026-12-20 | #16889 | NSX-55 small-export operator provenance and two-track residual gate |
| 2026-12-20 | #16764 | Every VERIFIED NSX-04 torque-capacity row now has a test that reproduces its cited value (60 of 60, was 14), plus a set-equality check so a new VERIFIED row cannot land without one; no registry change |
| 2026-12-13 | #16427 | Align CodeMap Pages With Shipped CLI and Tools Package |
| 2026-12-13 | #16520 | Remove the placebo setup-python pip cache restore from unit-test-gate (Panel th_4a45cb84153f) |
| 2026-12-13 | #16635 | Fail-closed optimiser input contracts: ImpactTolerance and OptimiserConfig reject invalid settings, solve_impact_trajectory rejects non-finite or non-increasing inputs before rollout, the trust-region optimiser rejects an unobservable seed, and impact_optimization exports the acceptance facade. |
| 2026-12-13 | #16636 | Fail-closed weight-provenance audit and swing-window trim for the preview seed |
| 2026-12-13 | #16620 | Type limiter.limit with ParamSpec/TypeVar and clear auth.py type debt surfaced by the touched-file mypy gate. |
| 2026-12-13 | #16619 | Quarantine historical inertia constants and define ADR-first de Leva migration with explicit assembled-model baselines |
| 2026-12-13 | #16628 | Add report-only suite-marker baseline tracking workflow with hard-fail collection-error flip |
| 2026-12-13 | #16616 | Preserve the ImportError cause and missing module name in the MuJoCo engine loader; enforce the Python 3.11-3.12 preflight in install.sh and verify_installation.py; promote PyYAML>=6.0.3 to core dependencies |
| 2026-12-13 | #16615 | Add StrictPhysicalModel base and migrate core physical-state/config schemas |
| 2026-12-13 | #16614 | Label examples/02_parameter_sweeps.py as analytical_toy: explicit banner, fixed drag factor constant, DbC range helpers, and tests; results now save under the analytical_toy engine. |
| 2026-12-13 | #16622 | Add a repo-wide anti-stub AST gate that flags backend methods silently falling back to constant placeholders, with a shrink-only allowlist holding the capsuled-hand torque-limit return. |
| 2026-12-13 | #16617 | Standardize STANDARD_GRAVITY on the canonical GRAVITY_M_S2, replace the putting studio's shaft-torque gravity literal with PuttingPhysics.GRAVITY_M_S2, extend the scoped gravity literal guard to MJCF/URDF/SDF declarations, and add a MuJoCo/Drake/Pinocchio total-mass parity test. |
| 2026-12-13 | #16626 | Resolve RScapInputX to one elevation-positive sense across the sign map, wrist/scapula ROM label, range header, address norms and HRG table; add a four-file parity test and a compiled-model FK direction check. |
| 2026-12-13 | #16598 | Harden ADR-0062 ZVCF adapters: Pinocchio identity-actuation check, SPD/conditioning mass guards, Drake zvbl fail-closed, OpenSim force-set verification and optional-SDK skip unification |
| 2026-12-13 | #16601 | sim_run worker runs real engine physics and fails unsupported engines |
| 2026-12-13 | #16559 | examples/01_basic_simulation.py steps real MuJoCo when available and labels the analytic fallback honestly |
| 2026-12-13 | #16621 | Add a zero-extras cross-engine inverse-dynamics example and its clean-room container smoke test. |
| 2026-12-13 | #16577 | Add a fast un-mocked core-physics suite and a shadow workflow-consolidation pilot that reports parity without deleting predecessor workflows |
| 2026-12-13 | #16630 | Add fast un-mocked core physics DbC/conservation suite (analytical, production DoublePendulumDynamics, and real MuJoCo C-engine) and wire it into the existing shadow workflow-consolidation pilot without duplicating workflows |
| 2026-12-13 | #16597 | Route every advertised --engine flag (ENGINE_MODULES/WEB_ONLY_ENGINES partition EngineType), keep feature_registry --json parseable under MUJOCO_GL=egl, and make API/MATLAB availability claims runtime-backed probes. |
| 2026-12-13 | #16565 | Fix pip install -e .[all] by excluding the unpublished Rust extra, document vendor/ud-tools submodule init, and add CITATION.cff |
| 2026-12-13 | #16570 | Add evidence_integrity fail-closed guards for 0-byte captures, empty-file SHA-256, machine-local waiver paths and epoch-zero UTC fallbacks |
| 2026-12-13 | #16572 | Normalize rev2_hm08 MANIFEST paths to POSIX and replace the copy-pasted Ben Hogan MTL headers with per-golfer hm08 headers |
| 2026-12-13 | #16571 | Fix body_part_shapes foot X/Z axes and torso/hand/head mesh alignment, add sha256/bytes pins and coordinate-frame metadata, report AABB extents in MeshShape, and add an offline asset-manifest validator test |
| 2026-12-13 | #16566 | Reject visual-only contype=0 MJCF in contact runs; report driver head volume and hull protrusion |
| 2026-12-13 | #16591 | Fix shadow_hand scene_both repeated default class via per-hand defaults fragments and add scene compile CI smoke test. |
| 2026-12-13 | #16589 | Reconcile SpineInputX lateral-bend capacity with verified CIT-PAN-2025 (left 71.3 Nm, right 63.2 Nm); document Nm units, the 61-man seated isometric MVC population and loading, update the NSX-04 status counts to 60 verified / 34 unverified, and add a capacity test. |
| 2026-12-13 | #16595 | Preserve missing coordinates and uncertainty masks in mocap reconstruction; split observations_from_views for architecture budget |
| 2026-12-13 | #16563 | Wire joint damping torque into Pinocchio semi-implicit and RK4 steppers |
| 2026-12-13 | #16567 | Separate ADR-0062 torque response from rest acceleration for four engines and check a physical pendulum in CI. |
| 2026-12-13 | #16585 | Correct MuJoCo kinetic energy, quaternion perturbations and club-head virtual work. |
| 2026-12-13 | #16564 | Regenerate golfer_ik shank inertias and add URDF inertia tensor gate |
| 2026-12-13 | #16581 | Add parameterized assembled-model CI tests (9a mass/inertia, 9b basis/scapula, 9c clubhead manifest normalization) |
| 2026-12-13 | #16580 | Replace tautological 0.0 superposition residual with MuJoCo data.qacc oracle in drift_control/counterfactuals; seeded-bug tests on contact-free fixture |
| 2026-12-13 | #16562 | Enforce mypy in Makefile via baseline runner, reconcile F841/F401/BLE001 policy, raise field-specific torque-spec errors in hand_mobility |
| 2026-12-13 | #16578 | Remove fake pure-Python fallback in rust_kernel/ball_simulator; entry points raise RuntimeError naming maturin rebuild when Rust wheel absent or stale |
| 2026-12-13 | #16558 | Defer optional h5py/video/analysis imports so engine loaders import without the HDF5 stack, and only advise installing MuJoCo when mujoco itself is missing |
| 2026-12-13 | #16557 | Fix make install to install from the checked-in lock file and make the deprecated-import hygiene guard AST-based |
| 2026-12-13 | #16560 | Enforce legal containment: hold permission-only golfpose_nycu_local, clear the verified CC0-1.0 MultiSense hold, reconcile all 21 license-ledger gaps, and gate wheel/sdist artifacts against held dataset payloads. |
| 2026-12-13 | #16603 | Make the sim_run worker load the real engine runtime, refuse engines without one, and only report success after an advancing finite step with a runtime version and a control-responsive trajectory. |
| 2026-12-13 | #16561 | Label the README parity GIF REJECTED, correct the readiness and engine-capability claims, and add a CI doc-vs-artifact truth gate with TDD tests |
| 2026-12-13 | #16602 | Add deterministic five-keyframe QC selection and labelled fit-still export for NecroMatcher. |
| 2026-12-13 | #16524 | fix trajopt_drake qd= to qdot= and forbid extra fields on JointStateFrame |
| 2026-12-13 | #16516 | fix(impact): report ResolvedImpact.separation_speed_mps from the contact-point club velocity, not the club COM, with DbC postconditions and off-centre regression tests |
| 2026-12-13 | #16519 | Integrate compute_impulse_metrics with per-interval sample spacing so non-uniform sample times are exact, and enforce monotonic-time and impulse-sign contracts. |
| 2026-12-13 | #16498 | Strip src/shared/python/calc_backend (Tools canonical per #16492) and add fail-closed recurrence guard; update seam ruling, divergence shards, and baselines. |
| 2026-12-13 | #16507 | Sync removal of retired claude-3-* defaults to claude-sonnet-4-5 catalogue |
| 2026-12-13 | #16488 | Raise Cargo net retry/timeout and retry each maturin crate build in the Dockerfile so transient crates.io stalls no longer kill Docker CI; the Dockerfile contract accepts the bounded retry loop as fail-closed |
| 2026-12-13 | #16482 | Baghouse endpoint fails closed (422) on non-finite outputs, naming scalar and nested fields |
| 2026-12-13 | #16508 | Shard retarget.py divergence inventory fragment and gate committed inventory in merge queue |
| 2026-12-13 | #16481 | Restore green Publish Divergence Inventory on main: regenerate v2 base to live tools_pin f31ba448 and compact motion fragments; register showcase/dataset_tools paths and refresh changed chat/calc_backend rows |
| 2026-12-13 | #16477 | Shard five fragments for the motion_datasets/* and motion_matching/dtw_comparison.py paths so the post-merge Publish Divergence Inventory --check is green on main again; base JSONL untouched. |
| 2026-12-13 | #16484 | Keep a regression test pinning the committed divergence-inventory header's tools_pin to the vendor/ud-tools gitlink, so a pin bump without regeneration fails the unit gate; the v2 regeneration and shard compaction themselves shipped in #16481. |
| 2026-12-13 | #16496 | Shard the calc_backend flare divergence entries so Publish Divergence Inventory is green on main again |
| 2026-12-13 | #16469 | README curb-appeal: release badge, hero GIF, forces/torques 60/40 split-pane GIF, multi-backend GIF |
| 2026-12-13 | #16475 | Reproducible MuJoCo showcase GIF pipeline guards |
| 2026-12-13 | #16473 | Deterministic 1280x640 social preview PNG generator from checked-in LaTeX/mathtext source |
| 2026-12-13 | #16471 | DTW alignment, per-site RMSE comparison, and RMSE heatmap for motion-matched trajectories |
| 2026-12-13 | #16502 | Two-stage MuJoCo retargeter (Umeyama scale/root, ADR-0059 coupled-trunk IK) with synthetic RMSE contract tests |
| 2026-12-13 | #16472 | Add the SI-unit, Z-up, right-handed CanonicalSwingTrajectory interchange schema (strict stream shapes, finite samples, monotonic time, ordered events, gravity pinned to -Z, canonical SHA-256 fingerprint), a deterministic dependency-free HTML inspector, the ud-swing inspect CLI (exit codes 0/1/2/3), and 81 contract tests. |
| 2026-12-13 | #16474 | Unified local-only dataset registry, ArtifactSink, CI denylist, hold guards and golden swing fixture (#16461, PR #16474 CI fix). |
| 2026-12-13 | #16487 | flare endpoint fails closed (422) when design, radiation-zone, or combustion-efficiency outputs are non-finite |
| 2026-12-13 | #16468 | acid-gas-dewpoint router fails closed with 422 on non-finite pressure outputs instead of 200 with null fields; actionlint bootstrap downloads into isolated temp dirs and atomically publishes a cached binary so parallel unit-gate workers cannot corrupt the shared download (merge-queue eviction of #16468) |
| 2026-12-13 | #16470 | Fail closed with HTTP 422 CALCULATION_ERROR on non-finite pressure-drop outputs; bump ud-tools pin to Tools a239d250d |
| 2026-12-13 | #16450 | Fail closed with HTTP 422 on non-finite WGS reactor equilibrium/sizing outputs and map sizing ArithmeticError to 422 (pair of Tools#6309) |
| 2026-12-13 | #16460 | Drop a stale architecture budget exception (validate_inertia_tensor is back at the 100-line budget) and add a full-scan guard so an exception that no longer suppresses a violation can never silently re-permit a future regression |
| 2026-12-13 | #16458 | Clear the earliest-expiring architecture budget waiver by splitting shooting_fit into ILC helpers |
| 2026-12-13 | #16486 | Attribute every architecture-budget waiver to a structured tracking issue and pin the 2027-01-31 cohort's ledger registration and expiry boundary |
| 2026-12-13 | #16436 | Regenerate the v2 divergence inventory base header to the live vendor/ud-tools pin c7cb0af68 and compact four redundant fragments so main --check is green |
| 2026-12-13 | #16499 | Replay the measured C3D driver swing on the Tiger Woods and Bobby Jones Necromatcher models with grip re-closure, measured five-keyframe QC and an offline render script (Refs #15837) |
| 2026-12-13 | #16440 | Integrate the byte-pinned Bobby Jones rev2_hm08 Gemini Tasks appearance drop with contract tests |
| 2026-12-13 | #16438 | Integrate the tiger_woods rev2_hm08 Gemini Tasks appearance drop with contract tests |
| 2026-12-13 | #16437 | Integrate the jack_nicklaus rev2_hm08 Gemini Tasks appearance drop with contract tests |
| 2026-12-13 | #16439 | Integrate the validated Gemini Tasks byron_nelson rev2_hm08 appearance drop with contract tests |
| 2026-12-13 | #16513 | GolfPose PR1: golfpose_v1 contract, adapter and EULA leak scanners |
| 2026-12-13 | #16556 | GolfPose PR2: confidence-gated golfpose_v1-to-MuJoCo IK bridge (golfpose_fit) reusing adapt_golfpose and retarget_two_stage, plus headless 5-keyframe QC renderer; TDD red-first, synthetic fixture RMSE < 1e-4 m. |
| 2026-12-13 | #16627 | Enforce the GolfPose legal hold and timebase honesty gates in a downstream kinematics consumer with zero-mock tests. |
| 2026-12-13 | #16625 | WP-1 permissive keypoint-to-IK preview seed: partial layouts and low-confidence joints stay unobserved instead of failing, no gap interpolation, every output badged model_scenario |
| 2026-12-13 | #16526 | Add club-shaft 2-D keypoint tracking core (masked, never bridged) with model_scenario provenance for the keypoint-to-IK pipeline |
| 2026-12-13 | #16429 | Offline Forma + trimesh pipeline and brand-free zero-offset 460 cc driver head assets |
| 2026-12-13 | #16623 | Stage WP-2 brand-free 3-wood and 3-hybrid clubhead candidates pending owner visual approval; canonical driver head untouched |
| 2026-12-13 | #16433 | Stage brand-free 460 cc driver candidates v2 and v3 for owner visual review |
| 2026-12-13 | #16500 | Best-match model features (GRF/CoP glyphs, shaft deflection, jump-to-impact) wired into the real playback GUI |
| 2026-12-13 | #16509 | Validate MultiSenseGolf swing and start-time identity cells, canonicalizing swing numbers before identity |
| 2026-12-13 | #16452 | Reject non-finite MultiSenseGolf annotation cells as unparseable instead of reporting them as measured values |
| 2026-12-13 | #16446 | Add MultiSenseGolf CC0 shot-outcome adapter importing annotation table into canonical SI shots |
| 2026-12-13 | #16600 | Validate fixed-state affine inputs and separate projected control from passive loads and constraint curvature. |
| 2026-12-13 | #16501 | Skinned body builds for driver_v2; every export's wrists meet the 2 mm end-to-cuff, flush bar |
| 2026-12-13 | #16503 | Best-match driver render strikes the ball: delivery aims at the #16386 tee band, impact zone solved onto a straight square path, and an early-downswing lead-side weight shift loads the lead foot (GRF/CoP) |
| 2026-12-13 | #16445 | Ghost force arrows and torque arcs hidden behind the body so MuJoCo exports stop blinking them |
| 2026-12-13 | #16575 | Strengthen golfer delivery bundle verification: cross-bind embedded manifest, verification doc, core files, native previews and sized stature/mass/dynamics evidence; reject receipt mode mismatches |
| 2026-12-13 | #16569 | Create the --output scratch root with mode 0700 so the reviewed-digest gate accepts the export on hosts whose umask is 002; model a private root in the two scratch-root tests. |
| 2026-12-13 | #16504 | Name the reason degenerate clubhead paths fail keyframe detection instead of NumPy empty-slice errors (Refs #15837, follow-up to #16499) |
| 2026-12-13 | #16568 | Add markerless swing ingest contracts: reviewed phase window, declaration-gated slow-motion timebase, club-track cleaning and honest provenance notes. |
| 2026-12-13 | #16587 | WP-3 detail-coverage tests: manifest errors, digest verify, size scan, fetcher, CLI |
| 2026-12-13 | #16573 | WP-3 asset governance: CC0/MIT SHA-256 manifest, external heavy-asset fetch, 512 KB guard under ui/assets |
| 2026-12-13 | #16409 | Fail the detect-secrets step closed: a scanner crash, unreadable report, or unreadable target now fails instead of reporting zero secrets. An in-process driver also skips zero-byte files (detect-secrets 1.5.0 crashes on them) and never builds a scanner command line, fixing the merge-queue eviction of #16409. |
| 2026-12-13 | #16505 | Fix OSV Monitor main-red (run 48728075548): export scan now passes --recursive and ./, matching the scanner action. A non-recursive scan of . only saw the empty root requirements-tools.txt and osv-scanner exited 128 (No package sources found), which the monitor classified as a crash. |
| 2026-12-13 | #16584 | Tracker settings plumbing: TrackerGains, TrackingOptions and generate_tracked_bundle thread the committed gains into the computed-torque controller |
| 2026-12-13 | #16574 | Feedback-tracked kinetic match (K1 receipt + tracked bundle) behind CLI, REST and MCP; procedure doc in exporter README |
| 2026-12-13 | #16582 | feature-parity registration for the headless club-fitting and flexible-shaft contracts under the #16492 freeze; generated atlas, baseline, matrix and migration inventory regenerated |
| 2026-12-13 | #16586 | drop the unserved api_endpoint/api_version fields from the headless club-fitting and flexible-shaft registry entries and gate every future api_endpoint on a real src/api route |
| 2026-12-13 | #16576 | club-fitting outputs carry EI provenance and the owner disclosures from the flex sweep into the shaft report |
| 2026-12-13 | #16444 | Headless QTest E2E for the Pose Subscriber demo; fixes skeleton landmark names that never matched forward_kinematics output (nothing was drawn) and drops payloads delivered after pause/cleanup. |
| 2026-12-13 | #16583 | PyQt6 GUI E2E coverage matrix and acceptance gate |
| 2026-12-13 | #16447 | Headless QTest E2E for the Golf Simulator console, plus disconnected-start and armed-prepare fixes |
| 2026-12-13 | #16512 | Add headless QTest e2e for Motion Matching Matching tab: capture-to-club default, wrist stage mutual exclusion, typed anthropometrics into MatchRequest, tab-bar clicks; release dashboard canvases on window close so a queued matplotlib idle draw cannot eject a merge-queue xdist worker |
| 2026-12-13 | #16518 | Calibrate render rig luminance and contrast anchors against committed EGL reference still |
| 2026-12-13 | #16434 | Integrate rev1 body segment norms drop and contract tests |
| 2026-12-13 | #16594 | Wrist zero can be turned onto the skinned forearm cuffs, the arm refit holds humeral twist near the fit, and the address audit covers the subtalar joints |
| 2026-12-13 | #16510 | Add pluggable per-finger clamp controller interface with provider-resolved force limits, hysteretic release, registry, and MuJoCo reference implementation (GB7) |
| 2026-12-13 | #14687 | SHOW-C3c 3b-2: guarded real-run entry point for the full-body speed ladder (not executed; held until A6) |
| 2026-12-13 | #16590 | SHOW-C3: the spline_trust_region backend declares its facade and fails closed instead of reaching scipy as an unknown method |
| 2026-12-13 | #16443 | HRG-HX6 licensing decision ADR for hand shape and size assets |
| 2026-12-13 | #16521 | Add MATLAB-free Simscape slx probe inventory (defusedxml) reproducing DV-12583 structural blockers for GS3DX_Slim |
| 2026-12-13 | #16442 | Integrate the rev1 Gemini Tasks torque-capacity evidence drop with byte pins and contract tests |
| 2026-12-13 | #16554 | Enforce fail-closed DbC citation, location, and assumed status validation in loop_nullspace.capacity |
| 2026-12-09 | #16424 | Add Offscreen PyQt6 E2E Tests for ModelExplorerWindow |
| 2026-12-08 | #16423 | Add offscreen PyQt6 E2E smoke test for SwingReportWindow |
| 2026-12-08 | #16421 | Fail the code-quality gate on MATLAB checker failure instead of continuing on error (#15765) |
| 2026-12-08 | #16411 | MJCF exporter writes multi-axis URDF rpy as a fixed-axis quat instead of intrinsic euler (C4) |
| 2026-12-08 | #16412 | Add offscreen PyQt6 E2E smoke test for AnatomicalEventTablePanel |
| 2026-12-08 | #16284 | Mount pressure-drop-v2 on the shared calc_backend registry as the companion for Tools#6159 |
| 2026-12-08 | #16414 | Add offscreen PyQt6 E2E smoke test for VideoAnalyzerWindow |
| 2026-12-08 | #16410 | Add offscreen PyQt6 E2E smoke test for CaptureRigWindow |
| 2026-12-08 | #16400 | Hold the driver address ball on its 35-55 mm tee band through a TeeBand value object, document the Drake IK adapter surface, and report unsupported native capabilities as BackendCapabilityError. |
| 2026-12-08 | #16407 | Add offscreen PyQt6 E2E GUI smoke test for Model Explorer (URDFGeneratorWindow) |
| 2026-12-08 | #16401 | Refresh the PyO3 0.29 doc comments in ai_backend and upstream-muscle to reference py.detach instead of the removed py.allow_threads. |
| 2026-12-08 | #16404 | Keep OSV crash evidence by uploading the triage artifact on failure and confine continue-on-error to the scanner action step. |
| 2026-12-08 | #16403 | Module docstring no longer advertises C3D as a supported export; labelled placeholder (C6) |
| 2026-12-08 | #16398 | Upgrade pyo3 0.24 to 0.29 (numpy 0.29, ndarray 0.17) across the Rust workspace and drop the two pyo3 RustSec waivers (Group 3 of 3) |
| 2026-12-08 | #16396 | Upgrade reqwest 0.11 to 0.12 in ai_backend, clearing the h2, rustls, rustls-webpki and webpki-roots advisories, and drop their 8 waivers (Group 2 of 3) |
| 2026-12-08 | #16392 | Upgrade quick-xml 0.36 to 0.41 in upstream-urdf and drop its two RustSec waivers (Group 1 of 3) |
| 2026-12-08 | #16393 | Add a headless QTest launch and interaction smoke for the Necromatcher library GUI (one slice of the #15522 epic) |
| 2026-12-08 | #16384 | Refuse linked or non-regular AI memory paths on every platform and export MemoryPathError, pairing Tools#6288 (RM#3193 Phase 0) |
| 2026-12-08 | #16375 | PR-tier dependency audit now reads the OSV feed and blocks unwaived High/Critical advisories |
| 2026-12-08 | #16385 | Run security-scans on push to main despite the fast tier and enforce it in quality-gate. |
| 2026-12-08 | #15142 | Bind the grip-hand evidence PNGs to the render receipt with SHA-256 digests and a recorded source commit, closing the provenance ask of the exact-head review finding 1.; Add a unit guard that replays the grip-hand render receipt from live geometry so stale evidence fails CI.; Grip hand mesh: thumb wraps opposite the fingers, proximal phalanges clear the palm shell, equal-aspect previews, regenerated OpenSim hand STLs.; Replace grip-hand vertex proximity with signed triangle penetration; trim rounded MCP shell ends and rebake appearance assets. |
| 2026-12-07 | #16379 | Gate the committed v2 divergence inventory on main: the post-merge publication workflow now runs the committed-state check (base plus overlays) as a blocking step, so a shared path landed without a shard fails the same push instead of surfacing only in a manual audit (RM #3193 Phase 0). |
| 2026-12-07 | #16374 | Bumped rusqlite to 0.43 with the minimal bundled feature in ai_backend and upstream-codemap, which clears RUSTSEC-2026-0459 and removes the unused bundled-full attack surface. Added a blocking cargo audit job to ci-standard that is aggregated into the required quality-gate and is not conditioned on Rust files changing. That job found 12 pre-existing RustSec vulnerabilities across the 395-crate workspace that the rusqlite bump does not touch, so they are recorded as a dated, issue-tracked waiver baseline validated by a new checker that shares the pip-audit waiver rules; the gate stays green on the known baseline and still fails on any new advisory, any expired waiver, and any waiver for an advisory no longer reported, with clearing the baseline tracked in #16376. Switched every pip-audit invocation to the OSV advisory source, which surfaced mako 1.3.12 as the one real finding on both locks, and raised the Mako floor and lock pins to the patched 1.4.2 release. Extended the workflow silent-failure guard to cover cargo audit. |
| 2026-12-07 | #16372 | The 3-leg unit-test-gate matrix each installed a Rust toolchain and ran its own maturin --release build of rust_core/upstream-physics, recompiling byte-identical output three times per run inside the legs' setup budget. A new unit-gate-rust-wheel job now builds that one crate once and publishes it as an artifact; each leg downloads it, installs it into its own unit-gate venv and still runs the fail-closed import probe before pytest (#9411 preserved). The builder resolves the same runner expression and Python 3.11 as the legs, because the wheel is a cp311 manylinux binary with no abi3 fallback. |
| 2026-12-07 | #16366 | Scope golf-simulator session state to the app so a unit-gate client releases it |
| 2026-12-07 | #16365 | Wire the source bundle's ball-impact plan and reference split into the trunk-visuals evidence bundle generator (#16055 slice A) |
| 2026-12-07 | #16101 | recalibrated the decoded-pixel ROI flicker gate on real renders: colour-keyed glyph isolation, mirror-template orientation, fail-closed certification |
| 2026-12-07 | #16360 | Label the anthropometrics URDF export metadata-only and guard dynamics consumption |
| 2026-12-07 | #16361 | MyoConverter conversion ignores *_cvt*.xml left in a reused output folder by an earlier run. |
| 2026-12-07 | #16359 | scripts/config/shadow_modules.yaml now names a CODEOWNERS-backed owner for every shadow waiver, and tests/unit/repo_hygiene/test_no_shadow_of_tools_shared.py fails closed when a waiver is unowned, when its owner is not listed in .github/CODEOWNERS, or when its sunset_date sits more than 90 days out, so renewing a shadow waiver costs the same deliberate review as granting one (Repository_Management#3193 Phase 0). |
| 2026-12-07 | #16102 | Add Stage B3 PR 3 physics conservation and sign-check QC gates; the early-downswing window and the face-ball interpenetration bound are mandatory, verdicts use outlier-resistant statistics, every threshold bound must be numeric, finite, non-negative, and strictly positive wherever the metric cannot go negative, the impulse tolerance must stay below the record's own momentum change, and a lone first sample is not the ballistics launch baseline |
| 2026-12-07 | #16358 | PR 16335 added the wrist event marker module without an inventory row, leaving divergence_inventory --check stale on main; shard the entry and pin it per path. |
| 2026-12-07 | #15616 | Add bounded cubic feedforward residual parameterization with minimum breakpoint spacing and analytic slew. |
| 2026-12-07 | #16353 | Derive the tapered grip obstacle profile from GolfGrip settings so the solver and drawing share one grip definition |
| 2026-12-07 | #15635 | Add headless native QTest launch, recording, run/pause/reset and kinematic joint-edit coverage for the built-in Drake golf model. |
| 2026-12-07 | #15585 | Relabel cross-engine helper tests, retire dead forward-sim harness, align CI claims |
| 2026-12-07 | #16305 | OSV monitor fails closed on a scanner crash with no JSON report, and Docker security scan watches lockfiles and Dockerfiles. |
| 2026-12-07 | #15620 | Add native headless Character Builder QTest launch/edit/export coverage and clear stale preset attribution on Custom selection. |
| 2026-12-07 | #15609 | Audit declared joint ROM, affine coupled posture and segment speed limits on piecewise-linear angular histories |
| 2026-12-07 | #15592 | Add sampled rank and tolerance sensitivity research audit with synthetic controls |
| 2026-12-06 | #16339 | Gate render rig calibration provenance on a committed reference fixture |
| 2026-12-06 | #16335 | Mark address, top and impact on the swing wrist and forearm read-out plot from an anatomical event table |
| 2026-12-06 | #16338 | Pin the unit-gate shard balance receipt against silent drift |
| 2026-12-06 | #16337 | Scope fleet agent hooks to changed paths so untouched main lint drift cannot drop verdicts |
| 2026-12-06 | #16336 | Show the audited energy ledger (KE, PE, work rate, ZTCF/ZVCF gate) as a native viewer export HUD readout by linking bind_ledger_to_viewer_frames into OverlayFeed |
| 2026-12-06 | #16333 | Emit fixed joints between consecutive segments in multi-segment URDF export |
| 2026-12-06 | #16323 | MyoConverter output selection now prefers the highest numbered _cvt step instead of the first glob match, so an intermediate model can no longer mask the final converted XML. |
| 2026-12-06 | #16325 | Write JSON config atomically so a failed save preserves the file |
| 2026-12-06 | #16326 | Guard MyoSuite set_state against partial-length state writes |
| 2026-12-06 | #16324 | MuscleDrivenEnv now implements the Gymnasium API: reset returns observation plus info and accepts a seed, step returns the five-value terminated/truncated form, and both spaces are declared, so gymnasium check_env accepts it. |
| 2026-12-06 | #16322 | AGENTS.md loader now refuses a link that resolves outside repo_root, closing an arbitrary-host-file read into every AI system prompt |
| 2026-12-06 | #16320 | Repair broken relative links in engine READMEs, launcher getting-started pages and motion-matching docs |
| 2026-12-06 | #16299 | Count every native body skin layer in the showpiece lighting metric |
| 2026-12-06 | #16296 | Engine-free lead-hand chain curls each finger from a flat pose until it meets the club or a neighbour. |
| 2026-12-06 | #14718 | Velocity-limit registry follow-up: refreshed D38 header, receipt peaks reproduced from the recorded bundle (sha256), load_limits status contract test |
| 2026-12-06 | #16287 | Keep unpackaged unit-gate files that share a basename on different shards |
| 2026-12-06 | #16308 | Compile the Titleist 975D at its sourced mass, length, and X100 shaft density. |
| 2026-12-06 | #16306 | Compare the retargeted Tiger swing in image pixels and keep the verdict below the gate. |
| 2026-12-06 | #16286 | Swing report package CLI builds charts and a summary from a results file. |
| 2026-12-06 | #16300 | Lock Dempster thorax mass to the Winter Table 4.1 fraction. |
| 2026-12-06 | #16307 | Keep the SHOW reference generator's observed address face when no legal tee holds the ball. |
| 2026-12-06 | #16303 | Publish the v2 divergence inventory after merge instead of requiring feature PRs to commit it. |
| 2026-12-06 | #16288 | Mount the dynamic ISP ribbon, MacKenzie force arrows, and live readout on Analysis Tools. |
| 2026-12-06 | #16302 | Retarget pinned Tiger 2000 image observations onto the MuJoCo model and record the residual scorecard. |
| 2026-12-06 | #16294 | Band-limit exported GRF and torque arrows so driver_v2 frames no longer strobe |
| 2026-12-06 | #16289 | Window the pinned Tiger 2000 swing and record image-space pose and club. |
| 2026-12-06 | #15886 | Add the canonical-v2 dynamics feasibility gate over solver output, with contract-derived budgets, a cited lumbar:thoracic split check, and capped repair (CO-10 T2-WP4) |
| 2026-12-06 | #16290 | Replace the Bot CI Trigger broad token with a least-privilege GitHub App token. |
| 2026-12-06 | #16292 | Speed ladder warm-starts from the last accepted rung, not a rejected solve. |
| 2026-12-06 | #16298 | Transcribe Bruno 2015 Supplemental Table 2 ratios from the primary supplement PDF |
| 2026-12-06 | #16291 | SPN-0b: cite Fujii 2007 Table 1 author coupling rows to Eur Spine J pages 1867-1874 |
| 2026-12-06 | #16293 | Align the best-match delivery face onto a legal ball |
| 2026-12-06 | #16219 | Split anthropometric_candidate into cohesive helpers to clear its 2027-01 function-lines waiver |
| 2026-12-05 | #16278 | Pack unit-gate shards from full file timings and raise the leg timeout to 45 minutes. |
| 2026-12-05 | #16031 | Add gated H2 radius-lock matched-phase perturbation sweep with WP-2 qualification gate and model_scenario provenance. |
| 2026-12-05 | #14765 | NP-01: typed experiment spec, #14421 metric-registry seam (stub adapter) and deterministic #14436 run record for neural swing policy studies (exploratory) |
| 2026-12-05 | #16220 | Split apply_segment_scaling into cohesive helpers to clear its 2027-01 function-lines waiver |
| 2026-12-05 | #16030 | CF/CP WP-3 preregistered H0 vs. H1 inference, Hartigan Dip, cluster power, held-out ELPD, and post-lock concordance. |
| 2026-12-05 | #16245 | ContactForceAllocator.allocate takes its optional frame inputs as typed keyword options (FrameOptions), clearing its 2027-01 parameters waiver |
| 2026-12-05 | #16267 | Preserve de Leva forearm longitudinal inertia across the proximal/distal split |
| 2026-12-05 | #16226 | Split fit_address_pose into cohesive helpers to clear its 2027-01 function-lines waiver |
| 2026-12-05 | #16223 | Split qualify_full_swing_tracking into cohesive helpers to clear its 2027-01 function-lines waiver |
| 2026-12-05 | #16131 | Tracking references cross the ball impact with the exact impulse ramp dv = P J^T p (fixed point on the smoothed pre-contact state) instead of a split low-pass; runs without a usable impulse are smoothed continuously and the receipt records why. Opt-in via --impulse-ramp (#16131 review: the capture-timed ramp leads the plant latch ~7.5 ms); off keeps the capture split |
| 2026-12-05 | #16198 | Split hip_rotation_zero and apply_hip_calibration into helpers and bundle marker labels into HipRotationZeroOptions, clearing 3 architecture-budget waivers |
| 2026-12-05 | #16254 | build_full_body_spec main split into pelvis alignment, contact spec, marker attachment and receipt helpers, clearing its 2027-01 function-lines waiver |
| 2026-12-05 | #16260 | match_pinocchio_c3d options grouped into a frozen, validated MatchOptions dataclass, clearing its 2027-01 parameters waiver |
| 2026-12-05 | #16221 | Split run_convergence_audit into cohesive helpers and characterize it on synthetic MAT inputs to clear its 2027-01 function-lines waiver |
| 2026-12-05 | #16170 | Clear two 2026-12-31 Crocoddyl solve_swing_ddp architecture waivers via DdpCostWeights |
| 2026-12-05 | #16167 | Clear three more 2026-12-31 architecture-budget waivers: per-asset screenshot writers, SegmentJoint for add_segment, club C3D marker-set guard |
| 2026-12-05 | #16214 | Split derive_visual_skeleton into cohesive helpers to clear its 2027-01 function-lines waiver |
| 2026-12-05 | #16218 | Split align_tour_capture_to_golf_world into cohesive helpers to clear its 2027-01 function-lines waiver |
| 2026-12-05 | #16217 | Bundle ImpactSolverAPI clubhead options into ClubheadProperties to clear two 2027-01 parameters waivers |
| 2026-12-05 | #16256 | MJX trajectory optimisation CLI main split into argument, settings, diagnose, warm-start, iteration-callback and save helpers, clearing its 2027-01 function-lines waiver |
| 2026-12-05 | #16272 | Defuse deleted QtAgg canvases so an idle draw cannot SIGSEGV unit-test-gate shard 3. |
| 2026-12-05 | #16270 | Judge cached project modules by their recorded paths so a removed parent cannot crash the checkout gate |
| 2026-12-05 | #16262 | Add append-only waiver-removal ledger invariant for the architecture budget (#16262) |
| 2026-12-05 | #16266 | Include clubhead rotational compliance in the impulse normal/stick denominators so off-centre strikes conserve energy |
| 2026-12-05 | #16264 | Fix inverted up-crossing weights and per-interval dt in power/work metrics |
| 2026-12-05 | #16263 | Rebalance unit-gate shard 3/3 from measured JUnit timings (pins only; no workflow change) |
| 2026-12-05 | #16205 | fix(pinocchio): apply URDF joint damping -D v in the drift and ZTCF paths, which pin.aba ignores (ADR-0062 D3 damping sub-component) |
| 2026-12-05 | #15888 | Add shared null-space body strategies with an independently audited constraint residual, singular-Jacobian refusal, and per-joint observability (T2-WP6) |
| 2026-12-05 | #15632 | Exercise Launch Monitor Analytics with native QTest and cancel active analysis on standalone close. |
| 2026-12-05 | #16224 | Split _run_prefix_stage into a stage objective and metric helpers to clear its 2027-01 function-lines waiver |
| 2026-12-05 | #16238 | Split MuJoCo attach_visual_layer into per-pass helpers and clear its 2027-01 function-lines waiver |
| 2026-12-05 | #16208 | Bundle build_golf_view_package options into ViewPackageOptions and extract still/video helpers, clearing two 2027-01 architecture-budget waivers |
| 2026-12-04 | #16206 | every registered calculator request rejects NaN and Infinity and the 422 body stays JSON-safe instead of becoming an HTTP 500; calc_backend converges on Tools (registry, agent_api, syngas-compression and water-vapor-pressure routers ported) with vendor/ud-tools bumped; pairs Tools#6237 |
| 2026-12-04 | #16235 | Wire impact-zone slow motion into the Results Playback panel: the Shot card's contact verdict and impact time qualify a Slow impact check box (shot_impact_window shares the window core with the contact-summary adapter), and toggling it slows the timeline around impact without moving the frame or changing speed. |
| 2026-12-04 | #16249 | Shadow and skinned human hand backends refuse to ship a mesh that fails the grip-hand-frame-v1 contract, through one shared gate_hand_visual seam |
| 2026-12-04 | #16233 | Trail hand open-space measure (qa.open_space_gaps_m) with a no-regression ceiling at the measured 8.73 mm median; the owner's more-closed target stays open |
| 2026-12-04 | #16247 | grip_build: ClubSDF.signed_distance_capsule returns the minimum (nearest) clearance, not the maximum; GB2 builder version gb2-0.1.1 and GB3 golden joint digests regenerated on Linux |
| 2026-12-04 | #16107 | Product Owner roadmap (docs/project/ROADMAP.md) and grip hold-on and fly-off PRD for epic #15122 |
| 2026-12-04 | #16240 | Split the OpenSim OS-3 calibration driver main into frozen kinematics/IK helpers and clear its 2027-01 function-lines waiver |
| 2026-12-04 | #16196 | Decompose SwingEvaluator.evaluate into phase/segment/ground/closure helpers and bundle contact samples into ContactClosureSamples, clearing two 2027-01 architecture-budget waivers |
| 2026-12-04 | #16193 | Clear the two 2027-01 architecture-budget waivers on solve_equality_least_squares via an options dataclass and extracted helpers |
| 2026-12-04 | #16250 | SPN-0b extraction blocks name their locator and access channel; a test fails closed on verified blocks without rows or a primary channel |
| 2026-12-04 | #16244 | Enclosed-volume diagnostic for the soft-pad press corrective (correctives.enclosed_volume_change); measured, not gated |
| 2026-12-04 | #16241 | Compare torque-tradeoff characterization goldens with a float tolerance instead of an exact digest, which flipped on BLAS last-bit differences between CI runners |
| 2026-12-04 | #16242 | SPN-8c: pure regional-fraction comparison, redacted OpenSim Bruno report helper, TDD tests, and spn-8c.tex status update |
| 2026-12-04 | #16251 | NSX-95 strategy section serializer reports reversals, hold-out status and S1-S12 catalogue coverage (ranked, excluded or not evaluated with a reason) |
| 2026-12-04 | #16248 | NSX-94 trade-off report: the myosuite row is regenerated from the pinned myoelbow model with its SHA-256 and MuJoCo version, and the hand-written MJCF stand-in is removed (fail closed) |
| 2026-12-04 | #16237 | apply_grip_config keeps a skinned-hand spec's wrists at the skinned pair posed from the new grip (was snapping them 18.6/6.7 mm back to the capsule offset); a left-handed grip change is the exact mirror of the right-handed one |
| 2026-12-04 | #16197 | Decompose build_upper_body into an options object and part builders, clearing its two 2027-01 architecture-budget waivers |
| 2026-12-04 | #16246 | Continuation report flags rungs binding on assumed (uncited) limits and lists joints whose ROM is unchecked |
| 2026-12-04 | #16204 | thermal-profile fails closed (422) on temperatures below absolute zero or an unknown power_profile instead of integrating them; pairs Tools#6239 |
| 2026-12-04 | #16203 | syngas-water fails closed (422 UNKNOWN_OPTION) on an unknown composition_key or method instead of silently substituting typical_syngas or auto; pairs Tools#6238 |
| 2026-12-04 | #16227 | P4 golden fixture: versioned ztcf/1, zvcf/2, zvbl/1, zvcp/1 arrays for four analytic plants from an independent tangent-space derivation, reproduced by affine_counterfactuals at machine precision |
| 2026-12-04 | #16144 | Add a regression test that loads the pinned Tools contracts module and proves non-finite physics contract inputs are rejected and WARN logs and continues. main's Tools pin already contains the fix; the UpstreamDrift child copy is not edited. |
| 2026-12-04 | #16027 | Add React/Three.js dynamic ISP ribbon, serialized ADR-0052 MacKenzie arrow glyphs, and a live readout HUD with clamped counts. |
| 2026-12-04 | #16029 | CF/CP WP-2: preregister the work-ledger closure budget, gate the audit on the residual it computes, and give the attrition audit a verdict. |
| 2026-12-04 | #16081 | Wire Necromatcher catalog discover/import into the desktop tool |
| 2026-12-04 | #16037 | Pilot shareable React 2D comparison viewer and allowlisted fixture for AffineDrift replay |
| 2026-12-04 | #16033 | Add shared grip-hand frame contract, immutable rest-pose buffers, mesh integrity validator, and single-application shaft-roll conformance suite; drop the inert mesh handedness argument, pin the collected backend floor, restore the 1e-6 cross-hand roll invariant, and bind the declared frame handedness to the posed mesh at the procedural_skin shipping seam; build the conformance matrix lazily per case so no single test exceeds the repo's 60 s pytest-timeout budget; pin the five contract precondition guards that mutation replay showed no test could fail; correct the canonical axis labels to the frame grip_hand_frame actually builds (+x toe axis, +y minus face normal, +z butt toward head) and pin them against that geometry and the roll transform instead of against the tuple; pin the thirteen further guards that a 31-mutant replay over every precondition, bound, rule and tolerance value found untested, including roll_ownership, the vertex and face dtype and shape bounds, the outward-normal rule isolated from the volume rule, and the 1e-6 metre bound itself; Fix the telemetry-sidecar worker test's stale mujoco module patch, which made it order-dependent on xdist shard composition, and add a deterministic sys.modules swap regression check. |
| 2026-12-04 | #16039 | Limit cumulative marker placement displacement across all placement passes via --placement-max-total-move-m. |
| 2026-12-04 | #16232 | Hand gate: the press corrective turns skin inside the grip into on-surface contact (grip_contact_area_m2 max_inside_m; 10 to 26/25 cm2) |
| 2026-12-04 | #16234 | grip_spec force-literal guard now checks every module in the package (no allow-list skip) and catches signed literals |
| 2026-12-04 | #16236 | Table-drive explore_torque_tradeoffs weights and extract its strategy helpers to clear its 2027-01 function-lines waiver |
| 2026-12-04 | #16231 | Split the Pinocchio full-body fit CLI and bundle candidate-resume arguments to clear 2 2027-01 budget waivers |
| 2026-12-04 | #16191 | Decompose companion evidence record validation and page rendering to clear two 2027-01 function-lines waivers |
| 2026-12-04 | #16137 | Drop the AGENTS.md size-budget test added by UpstreamDrift#16135 per unanimous panel th_2cfe81dcd4a8, preserving the trim itself. |
| 2026-12-04 | #16135 | Trim AGENTS.md to the 3,000-word fleet budget under Repository_Management#3125 Lever 4, moving detail to docs pages. |
| 2026-12-04 | #16211 | BodyParameters to_dict/from_dict keep segment overrides and fail closed on malformed ones (pair of Tools #6215) |
| 2026-12-04 | #16213 | Humanoid model rejects non-tree joint graphs instead of hanging, and support polygons reject non-finite points and vertices instead of reporting infinite stability margin. Ports Tools #6216. |
| 2026-12-04 | #16216 | Humanoid PhysicsValidator rejects non-finite inertia and principal-moment triangle-inequality violations as errors instead of passing them with a warning. Ports Tools #6217. |
| 2026-12-04 | #16188 | Check the inertia triangle inequality on principal moments so a rotated non-physical tensor is rejected. Pairs Tools #6228. |
| 2026-12-04 | #16176 | Bound checkout depth in pr-size and docs-quality-gate so the advisory jobs stop timing out on full-history clones |
| 2026-12-04 | #16165 | Reject NaN and infinite body measurements and scale factors in humanoid body parameters (pair of Tools#6208) |
| 2026-12-04 | #16160 | Unit gate: split the grooming native-physics test into one item per player so the 60 s thread timeout stops killing xdist workers |
| 2026-12-04 | #16161 | Repair dead Rust dispatch in fsp_integration (top-level upstream_physics import) and inverse_dyn_pinocchio (native inverse_dynamics outer loop); delete dead muscle_equilibrium dispatch (Python Newton root beats crate secant tolerance) |
| 2026-12-04 | #16186 | test(pinocchio): ADR-0062 zvcf/2 parity oracle for tree models via independent Newton-Euler on a 3-link URDF chain (P2 Pinocchio row) |
| 2026-12-04 | #16183 | P2 pendulum parity oracle: independent Newton-Euler pins ztcf/1, zvcf/2, zvbl/1, zvcp/1, D3 gravity/Coriolis/damping and D4 per-actuator split at machine precision |
| 2026-12-04 | #16228 | P2 pendulum + putting green capability declarations: fail-closed unsupported default with compute_zvcf_v2 on every adapter, pendulum/golf swing direct_operator with compute_zvbl, putting green same_branch on the rolling regime, golf swing v1 compute_zvcf renamed to compute_zvbl |
| 2026-12-04 | #16225 | P2 MuJoCo same_branch zvcf/2: frozen-branch a(q,v,tau)-a(q,v,0) matches the exact soft operator (M + J^T D J)^-1 tau under the golfer grip weld and ground contacts; fails closed on branch change, non-Newton solvers, noslip, elliptic cones |
| 2026-12-04 | #16185 | test(golf-swing): ADR-0062 zvcf/2 parity oracle for GolfSwingPendulumEngine via independent body-wise Newton-Euler (P2 pendulum row) |
| 2026-12-04 | #16156 | P1: zvcf/2 affine primitive (H B tau), versioned ztcf/1/zvbl/1/zvcp/1 identifiers, adapter capability contract and three analytic oracles per ADR-0062 |
| 2026-12-04 | #16154 | ADR-0062 locks canonical zvcf/2 (H B tau), ztcf/1, zvbl/1, zvcp/1, affine drift/control sub-components and the engine capability contract (P0) |
| 2026-12-04 | #16149 | test_myosuite_engine installs its fake mujoco with patch.dict so the real module is restored instead of popped, and an autouse guard fails any test there that leaves sys.modules mujoco changed; this removes the root cause of the order-dependent #16133/#16145 worker-test failures. |
| 2026-12-04 | #16146 | Fix the telemetry sidecar worker tests' stale mujoco module patch (same defect as #16133) and add a deterministic sys.modules swap regression check. |
| 2026-12-04 | #16222 | Pendulum simulator validators reject NaN and both infinities; torque clamps keep the documented +inf unclamped sentinel |
| 2026-12-04 | #16182 | UD-only _contracts_validators twin rejects non-finite require_positive/require_unit_vector input and honors WARN (log and continue) |
| 2026-12-04 | #16140 | Check Reviewed Test Retirements at PR Time and Rebalance Three Unit Shards |
| 2026-12-04 | #16169 | Clear two 2026-12-31 architecture waivers: OpenSim ClubVisuals export option and grip-contact summary helpers |
| 2026-12-04 | #16168 | Clear three 2026-12-31 shadow-tracker import_video architecture waivers via VideoImportOptions |
| 2026-12-04 | #16172 | Clear three 2026-12-31 OpenSim simulate architecture waivers via _SampleBuffers and integrate helpers |
| 2026-12-04 | #16174 | Clear the 2026-12-31 Pinocchio _analytical_jacobian function-lines waiver via sensitivity helpers |
| 2026-12-04 | #16171 | Clear the 2026-12-31 load_body_target_c3d function-lines waiver by extracting loader helpers |
| 2026-12-04 | #16175 | Clear the 2026-12-31 fit_swing_pinocchio function-lines waiver via fit-driver helpers |
| 2026-12-04 | #16177 | Clear the 2026-12-31 fit_swing_opensim function-lines waiver by extracting its box, cost, optimum and postcondition helpers |
| 2026-12-04 | #16180 | Clear the 2026-12-31 fit_swing_drake_autodiff function-lines waiver by extracting validation, cost, solver and result helpers |
| 2026-12-04 | #16178 | Clear the 2026-12-31 export_fit_video parameters waiver via VideoExportOptions |
| 2026-12-04 | #16181 | Clear the 2026-12-31 doc-size budget waivers for AGENTS.md and CLAUDE.md, which already fit the 51200-byte budget |
| 2026-12-04 | #16179 | Clear the 2026-12-31 _autodiff_simulate_and_cost function-lines and parameters waivers with _AutodiffCostProblem and simulation helpers |
| 2026-12-04 | #16166 | Clear seven more 2026-12-31 architecture-budget waivers: torque overlay options, export context, screenshot validator extracts |
| 2026-12-04 | #16134 | Fix the e2e grip-projection worker test's stale mujoco module patch and add a deterministic sys.modules swap regression check. |
| 2026-12-04 | #16123 | ImpactForce.at_address now takes the lane calibrated ground plane and rejects a replay ball whose implied tee height leaves the legal range 0 to 101.6 mm, naming the measured height; pipeline replay passes lane.ground.height_m and the same-input closed loop resolves contact.ground.height_m from the run spec, refusing an uncalibrated plane (TDD, bounds mutation-probed) |
| 2026-12-04 | #16122 | club_forces showcase clips request the strict Pinocchio ZTCF/ZVCF audit and the manifest records it per clip (schema v2) |
| 2026-12-04 | #16121 | qc trace frame-gap check forgives at most 2 ulp of the largest reported stamp, so exact 60 fps clips no longer read as dropped frames |
| 2026-12-04 | #16115 | PR-1 of 16112: stature-scaled GripSpec landmarks and seating lines, bounded roll-independent wrist-set prior, generic weak/neutral/strong overlap presets with address V-rays measured against chin and right-eye landmarks |
| 2026-12-04 | #16132 | Strict native_viewer_export runs now emit the qc_telemetry.v1 per-frame sidecar from the real MuJoCo worker loop, recording the post-projection grip-closure residual, clip time, ISP usability and observed strict-wiring flags; ships the qc_gates package facade with its launcher-registry exclusion paired in the same change. |
| 2026-12-04 | #16119 | Make verify_strict_wiring fail closed: no config-default echo for missing spec, objective or ISP flags, and no silent Pinocchio RNEA skip in strict mode. |
| 2026-12-04 | #16125 | native_viewer_export verifies strict exporter wiring at the run_export entry point and aborts on a legacy grip or norm_share fallback. |
| 2026-12-04 | #16098 | full_body_mjcf gains club_hand_partition so the compiled MuJoCo club subtree carries the sourced club inertial instead of club plus welded hands, and the 2000 Titleist 975D / Dynamic Gold X100 driver is registered as a sourced ClubSpec restatement |
| 2026-12-04 | #16091 | Tiger Woods 2000 export: exact hash-pinned model (no tour-average fallback), MuJoCo-measured 975D driver certificate, >=60 fps overlay alignment RMSE (PR-B1) |
| 2026-12-04 | #16110 | Showcase inset strip sits on top of the HUD rows the frame draws (no fixed 52 px clearance) and leaves a transparent central corridor, so no HUD row, foot or ground-reaction arrow is covered at 1280x720 (#16082 visual QC) |
| 2026-12-04 | #16092 | PR-D2: configurable side-panel chart compositor consuming the frame-keyed Law-of-Demeter DTO - user-selected force/torque/velocity series overlaid across MacKenzie-Nesbit and club-based frames beside the 3D video, synced playhead, vector legend, NaN gaps where isp_valid is false |
| 2026-12-04 | #16084 | PR-C2 five-keyframe visual/physics QC gate and certified end-of-day report package (th_f5086f9eb4f5) |
| 2026-12-04 | #16085 | PR-C1 of epic th_f5086f9eb4f5: new src/shared/python/impact package locates the swept face-ball contact between samples (dt <= 1/60 s), resolves a single linear-and-angular impulse reusing the governed ball_impact primitive, audits linear/angular impulse balance from the emitted states, and emits verified LaunchConditions for ball flight. Review round at a5ba2248 registers the four new shared paths in docs/shared_tools/divergence_inventory.v2.jsonl (regenerated with the governed --write tool), documents impulse_on_club_n_s, and adds tests/unit/impact/test_package_gates.py asserting both CI gates over the package. |
| 2026-12-04 | #16094 | Add independent club momentum-balance, projector, least-cancellation, and KKT ZTCF/ZVCF load audit module. |
| 2026-12-04 | #16099 | PR-A1: Add closed-loop MuJoCo DLS grip projection, velocity/acceleration null-space projectors, and >=60 fps sub-stepped trajectory projection. |
| 2026-12-04 | #16095 | Native viewer export club-history displays: zero-gap clubhead ribbon, strobe frozen shafts, distinct FSP/ISP discs, synced mocap overlay, 1/60 s playback guard and bold high-contrast arrows (Refs #16082). |
| 2026-12-04 | #16127 | Impact-split low-pass anchors both halves on the impact sample, removing the seam velocity reversal |
| 2026-12-04 | #16090 | Grip-hub reference-frame engine: MacKenzie-Nesbit ISP and club frames with exact wrench transport, FSP/ISP separation and isp_valid NaN gaps, plus the AGENTS.md calculation-level LaTeX reference at docs/research/grip_hub_reference_frames (PR-B2) |
| 2026-12-04 | #16111 | Export side panel charts grip wrench and clubhead speed in the MacKenzie-Nesbit and club frames beside the MuJoCo render (--side-panel); Side panel keeps the frame engine 60 fps grid at any length and reports slower sources as unavailable |
| 2026-12-04 | #16114 | Wire the closed-loop dual-grip projection into the native_viewer_export MuJoCo worker behind --closed-loop-grip (#16082). |
| 2026-12-04 | #16108 | repair #16073 post-merge facing residuals: manifest rejects mixed alignment evidence, enforce guard rejects dot 0, gate evidence re-measured after flip, compositor wired into render path, mirror test reads columns |
| 2026-12-04 | #16074 | Measure Tiger facing yaw before correction, rotate the fitted pose by it, and let the aligned overlay manifest record failures |
| 2026-12-04 | #16126 | extract the five mandated visual-QC keyframes in the Tiger 2000 render path and record the measured five-keyframe QC result, which does not satisfy the delivery gate |
| 2026-12-04 | #16105 | Add Track C 4-keyframe golfer facing orientation fixture and mandatory 4-phase alpha-blended reference-overlay contact sheet (Stage B3 PR 5, th_b1aeffd5e912) |
| 2026-12-04 | #16104 | Add strict exporter wiring verification (strict_wiring=True) and per-frame mjData/projection telemetry sidecar (Stage B3 PR 2). |
| 2026-12-04 | #16103 | Add Stage B3 PR 1 fresh-process production export harness, driver_v2_bundle SHA-256 pinning, and anti-mock QC ratchet. |
| 2026-12-04 | #16072 | Shard the divergence inventory into per-entry fragments merged over the base JSONL |
| 2026-12-04 | #16173 | Enforce --shard adoption for divergence inventory and fix load_merged/Prettier gaps |
| 2026-12-04 | #16068 | native_viewer_export draws Kwon FSP quads, ISP discs and MacKenzie net-force arrows in the 3D MuJoCo scene, and --hand-min-cancellation reallocates the strict Pinocchio ZTCF/ZVCF hand loads to the least-cancellation null-space member |
| 2026-12-04 | #16071 | native_viewer_export: draw the Kwon FSP quad, per-state ISP disc/ribbon and MacKenzie net-force arrows, plus the least-cancellation hand split of the strict Pinocchio ZTCF/ZVCF club load, as 3D scene geoms |
| 2026-12-04 | #16064 | Wire hand_load_nullspace min_cancellation and strict Pinocchio ZTCF/ZVCF into 3D MuJoCo OverlayFeed. |
| 2026-12-04 | #16069 | Compute the Tiger 2000 broadcast camera azimuth from the measured facing axis and add the aligned overlay registration seam |
| 2026-12-04 | #16059 | Fix 180-degree reversed Tiger 2000 golfer facing yaw and add aligned broadcast overlay compositor (Refs #15837). |
| 2026-12-04 | #16070 | fix(tiger_2000): facing-gated profile camera and measured skeleton overlay |
| 2026-12-04 | #16067 | Native exports now resolve the strike-placement contact instant from the top of the backswing when a bundle records no impact time, and a delivered strike becomes the export's contact instant (card, strip cursor, hold and flight). A tee-held pass - the committed driver_v2 demo swing, whose face never comes below 0.20 m and misses the ball by 90 mm at the legal tee ceiling - stays an honest miss record. The demo swing's missing lead-side GRF/CoP shift was diagnosed as motion data, not display: the source run's own recorded CoP is itself trail-dominant at delivery (CoP +0.30 m toward the trail foot, net 0.38 BW, lead spheres unloaded), which the replay reproduces; the run's brief 1.14-1.20 s lead excursion (-0.10 m) is not carried by the committed rollout, and full lead-side pressure delivery stays with the forward-dynamics matching epic. |
| 2026-12-04 | #16100 | Pin the driver_v2_bundle lead-foot unloading and the post-impact lead-side CoP shift as #16055 defect-2 evidence, with a net-CoP load-weighted centroid invariant on the real bundle |
| 2026-12-04 | #16061 | Eliminate real GRF/force/torque arrow flicker on exported driver_v2_bundle renders by fixing hysteresis absent-state tracking, raw floor clamping, short-burst deglitching, and extra_arrows interpolation |
| 2026-12-04 | #16083 | Let a fit preview opt into a verified VFS visual package |
| 2026-12-04 | #16078 | Wire isp_scene.v1 into SwingPlaneTab via scene_from_isp_scene_v1 and stop rendering invented MacKenzie force magnitudes |
| 2026-12-04 | #16025 | Add pure-Python ISP mesh builders and SwingPlaneTab visual mode selector (Epic #16015) |
| 2026-12-04 | #16026 | Add isp_scene.v1 TypeScript parser/transforms, static Three.js ISP views (disc, wedge arc, Kwon FSP quad), fixture, and Vitest coverage. |
| 2026-12-04 | #16022 | Add versioned isp_scene.v1 schema, SwingPlaneVisualizer JSON export hook, and three pinned ISP scene fixtures. |
| 2026-12-04 | #16079 | Complete WP-3: isp_scene.v1 AC overlay fields (wedge bounds, lateral ribbon edges, FspResult MD-MF window) with a fourth pinned fixture and export-vs-fixture validation. |
| 2026-12-04 | #16024 | Add ISP WP-2 MacKenzie net-force decomposition, gap-aware plane-motion metrics, and guarded swing-plane classification (#16015). |
| 2026-12-04 | #16023 | Add shaft-and-hub InstantaneousSwingPlaneState core contract, temporal ISP sequence, and unsigned FSP separation metric |
| 2026-12-04 | #16142 | ReleaseObservables now refuses a negative kappa_h_inv_m before any cap relation is checked, closing the negative_kappa_counts_as_capped advisory that the independent exact-head acceptance review of #16028 recorded on the merged WP-1 head: radius_is_capped is a floor test, so a fabricated negative curvature satisfied the ceiling bound, the flag-equals-radii-at-ceiling bound and the re-derived predicate all at once and left the measured set empty, letting the released bundle publish the numeric ceiling as a near-zero curvature measurement; the guard is strict negativity because a stationary or straight hub has kappa zero by construction and must still ship capped, and radius_is_capped states its non-negative domain in its own docstring. |
| 2026-12-04 | #16028 | CF/CP WP-1: cohort split, blinded tags, and SE(3)-invariant release observables (#16010); blinding seals a digest only, unblinding requires a cohort lock whose digest is recomputed over its own entries and whose attestation verifies under the registrar salt, hub landmarks require both wrist tracks, curvature radius is finite and JSON-safe with the cap flag bound to the published radii and to the shipped curvature and every measured radius bound to the reciprocal of the curvature on its row within a recorded round-off tolerance, the released observable bundle stores its channels as read-only copies so the attested payload cannot be edited after construction, each numeric floor carries its own unit, the CP fixture refuses grids too sparse for its registered kappa rtol and checks the hub-angle channel against a measured absolute bound, cohort splits record and enforce the realized held-out fraction, the wrist tracks a landmark is certified against are frozen copies of the record so that attestation cannot be edited after construction, and a coach label outside the registered regime alphabet fails closed at seal and release instead of sealing a tag that can never be unblinded; the WP-1 numeric budgets are recorded in parity_tolerances.yaml under a cf_cp_cohort regime, with the hub-speed and curvature floors refused at the call site when widened past their record, so the word registered is a governance fact and not a docstring claim. |
| 2026-12-04 | #16005 | Refine modern golfer grooming from official profile portraits |
| 2026-12-04 | #16080 | Cut-boundary primitives for the seamless head-to-neck skin: cut_mesh keeps the source edge and share of every row it creates, open_loops walks each open-edge chain with closed/branching classification, and close_neck now refuses a rim that is not one closed ring instead of plugging it anyway. |
| 2026-12-04 | #16034 | Add safe binding for verified MuJoCo visual packages |
| 2026-12-04 | #15995 | Verify explicit MuJoCo VFS packages by exact asset hashes |
| 2026-12-04 | #16077 | Scope the reviewed-digest scratch-root mode check to POSIX so the CLI runs on Windows hosts |
| 2026-12-04 | #16008 | Add complete-roster golfer digest CLI with independent export determinism checks |
| 2026-12-04 | #16076 | Report the resolved scratch delivery output path so the printed directory is the one holding the manifests |
| 2026-12-04 | #15985 | Print scratch golfer delivery output and validate failure paths |
| 2026-12-04 | #15986 | Gate final golfer delivery on verified provenance |
| 2026-12-04 | #15974 | Preserve a scratch-only private golfer delivery runner |
| 2026-12-04 | #16075 | Scratch delivery runner labels optional import verification as verified or not_run in the manifest and defaults MUJOCO_GL to a platform-valid backend. |
| 2026-12-04 | #15969 | Refine source-guided modern golfer palettes and appearance-only builds |
| 2026-12-04 | #15968 | Refine Watson 1980 visual palette and build candidate |
| 2026-12-04 | #15965 | Stop MuJoCo viewer render callbacks when the viewport is destroyed |
| 2026-12-04 | #16052 | Re-validate the MuJoCo viewer viewport after the render call so a Qt teardown landing mid-slot cannot raise into the Qt event loop |
| 2026-12-04 | #15963 | Add an opt-in baseball cap with a lower crown and visible bill while preserving existing cap styles. |
| 2026-12-04 | #15962 | Add bounded CC0 local face detail controls for golfer candidates |
| 2026-12-04 | #15989 | Refine source-guided historical portrait candidates |
| 2026-12-04 | #15961 | Apply source-indexed, bounded height/mass frame priors to the four contemporary golfer candidates while keeping visual body build independent. |
| 2026-12-04 | #15955 | Apply source-attributed physical frame priors to historical players |
| 2026-12-04 | #15949 | Separate visual body build from a source-attributed sized-model frame prior |
| 2026-12-04 | #15942 | Restore compilation of the player model research reference |
| 2026-12-04 | #15939 | Fix Qt-safe dashboard teardown callback |
| 2026-12-04 | #15930 | Add atomic hash-bound Necromatcher model bundle persistence |
| 2026-12-04 | #15953 | Add bounded, visibly irregular short-curl relief to the existing closed scalp hair shell |
| 2026-12-04 | #15944 | Add opt-in dense short beard appearance |
| 2026-12-04 | #15943 | Estimate sized golfer limb inertias from joint axes |
| 2026-12-04 | #15957 | Safely import catalog models into a selected Necromatcher library |
| 2026-12-04 | #15915 | Estimate sized golfer torso inertias from frame build |
| 2026-12-04 | #15914 | Add four historical golfer appearance candidates |
| 2026-12-04 | #15912 | Add Watson Norman and Knudson golfer profiles |
| 2026-12-04 | #15921 | Add conforming short beard visual style |
| 2026-12-04 | #15922 | Add a closed-shell tousled-wave hairstyle |
| 2026-12-04 | #15904 | Add bounded visual golfer body build control |
| 2026-12-04 | #16086 | Add portable source-attributed golfer delivery bundle packager and verifier (#15899, epic #15894) |
| 2026-12-04 | #15910 | Record private reference footage for additional golfers |
| 2026-12-04 | #15906 | Add four contemporary golfer appearance profiles |
| 2026-12-04 | #15902 | Add a source-attributed Mac O'Grady appearance profile |
| 2026-12-04 | #15983 | Rotate SPEC.md change-log archive wave 4 |
| 2026-12-04 | #15866 | Narrow Snead straw brim and tip period caps forward |
| 2026-12-04 | #15874 | closed-angle cycle detection now scales its tolerance with the angular excursion, so hysteresis work no longer vanishes when theta is re-zeroed |
| 2026-12-04 | #15879 | generation/absorption durations split at interpolated zero crossings and net work integrates over sample times |
| 2026-12-04 | #15881 | bundle adjustment refuses NaN pose_prior means and non-integer or out-of-range marker_bodies; converged results cannot carry NaN chi2 |
| 2026-12-04 | #15892 | Flag extrapolated Penner theta_c tilts on Rebound so out-of-domain bounces are visible. |
| 2026-12-04 | #15871 | Clamp Penner theta_c at 45 degrees and classify topspin slip by absolute mu_c. |
| 2026-12-04 | #15870 | reaction_zvcf counts gravity once, in the drift, by solving the control reaction with bias and closure drift held at zero |
| 2026-12-04 | #15884 | wrench CoP transports moments to the ground plane; SimulationOutput flight state yields NaN CoP and refuses bos_valid true or non-finite margins |
| 2026-12-04 | #15868 | ReplayHarness gates base-of-support foot selection on aggregated per-foot normal load, so a foot loaded across sub-threshold contacts stays in the double-support hull |
| 2026-12-04 | #15857 | Add appearance-only cap-style overrides to player exports |
| 2026-12-04 | #15856 | Shape period straw and snapped golf caps |
| 2026-12-04 | #16093 | Refine five historical golfer faces and hair from portrait references while preserving physical models. |
| 2026-12-04 | #15851 | Add visual-only period-inspired hair silhouettes |
| 2026-12-04 | #15855 | Add bounded visual facial sculpt controls and optional moustache geometry |
| 2026-12-04 | #15890 | Add Track D bounded-PD free-root MuJoCo controller and duration sweep |
| 2026-12-04 | #15885 | Add Track C shared sliding-window MuJoCo Tiger trajectory fitter with ADR-0059 coupled trunk, grip/foot gates, ablation harness, and hash-pinned scorecard. |
| 2026-12-04 | #15878 | Add Track B Shadow Tracker observation export with contour/shaft extraction, blur/occlusion angular uncertainty, and shadow-tracker/source/1.0.0 provenance. |
| 2026-12-04 | #15876 | Add Track A historical-capture pose pipeline with 2h OpenPose cap and fallback |
| 2026-12-04 | #15877 | Add frozen Tiger 2000 markerless scorecard, phase gates, and null baseline |
| 2026-12-04 | #15950 | Freeze the independent held-out phase annotation contract for Tiger 2000 |
| 2026-12-04 | #15951 | Gate the markerless scorecard pass verdict on the frozen held-out set |
| 2026-12-04 | #16155 | Track C shoulder-elevation bounds reach the late-phase arms; the five-keyframe overlay mean drops 40.6 -> 35.6 px and follow-through 62.0 -> 54.1 px on the pinned capture |
| 2026-12-04 | #16141 | render_tiger_2000_comparison now consumes the frozen held-out phase annotations for the five visual-QC keyframes and verifies plus declares the sourced 975D club against the hash-pinned archive model |
| 2026-12-04 | #15844 | Pin Tiger source frames and candidate model identity |
| 2026-12-04 | #15917 | Score the markerless null baseline on the same population as the candidate |
| 2026-12-04 | #15978 | Pin the ud-sim --help cold-start import boundary as a regression guard |
| 2026-12-04 | #16000 | Balance-preserving fixed-motion null-space allocation and forward-replay verification (WP-2): maps axial grip split into coupled joint torques and bilateral foot wrenches while preserving net club wrench and issuing forward-replayed only when motion (< 2 deg RMS) and wrenches pass. |
| 2026-12-04 | #15992 | Add canonical-v2 MuJoCo baseline admission contract and fail-closed gate (WP-1). |
| 2026-12-04 | #15843 | Full-mesh MuJoCo diagnostic render contract (WP-0b): diagnostics route only through native_viewer_export with a shared body-weight force scale, admitted-interval banner and allocation-only/forward-replayed badge; stick skeletons forbidden |
| 2026-12-04 | #15991 | Add WP-6 matched-camera verification package, honest tier default selection, and headless 4-panel RGBA/PNG strip renderer |
| 2026-12-04 | #15988 | Add WP-5 F1 MPM sand-driven ball ejection momentum reconciliation and synchronized particle playback verification |
| 2026-12-04 | #15924 | Add WP-4 sand-ball momentum coupling diagnostics, realism target evaluator, and 4-frame matched-camera verification strip |
| 2026-12-04 | #15926 | Add WP-3 read-only ShotPlaybackTimeline with continuous 3-D ball state, <1 mm handoff continuity, tier honesty, and SHA-256 provenance |
| 2026-12-04 | #15923 | Add WP-2 signed SI F0 launch handoff trace, carry reproduction check, and 2% dt-halving convergence gate |
| 2026-12-04 | #15925 | WP-1: clubhead orientation audit, displacement-derived forward travel vectors, and headless orthographic verification frame |
| 2026-12-04 | #16049 | Bind the Track A3/A4 parity gate thresholds to the registered parity budgets so a caller cannot widen one. |
| 2026-12-04 | #16215 | Add the B3 five-engine adapter conformance gate against the pinned A1 fixture and registered tolerances |
| 2026-12-04 | #15813 | Add parity capability matrix v2, versioned tolerances, and the CI validator |
| 2026-12-04 | #16212 | Publish exact Track B vs. canonical-v2 segment mass/inertia deltas with physicality findings (Slice A5) |
| 2026-12-04 | #16209 | Pin the Rajagopal2016 80-muscle inventory and fail-closed inventory gate for Track B (Slice A5) |
| 2026-12-04 | #15994 | Add staged Track A4 torque-driven forward dynamics parity gate for OpenSim. |
| 2026-12-04 | #15990 | Add canonical-v2 exact-mass .osim builder and MuJoCo inverse-dynamics parity gate (Slice A3). |
| 2026-12-04 | #15931 | Add OpenSim skeleton dimension audit and fail-closed prescribed kinematic replay parity gate (Slice A2). |
| 2026-12-04 | #15842 | Pin capture-A, the canonical-v2 frame contract, and the external best-match bundle check for OpenSim catch-up A1 |
| 2026-12-04 | #15934 | Freeze MuJoCo canonical-v2 / capture-A reference fixture schema and integrity checks (A1) |
| 2026-12-04 | #15946 | Eliminate GRF, force, and torque arrow flicker via time interpolation, Butterworth filtering, and hysteresis |
| 2026-12-04 | #15891 | Add canonical-v2 workbook matrix qualification, #15725 comparison package, and non-gating #15837 shaft cross-check (CO-10 T2-WP7) |
| 2026-12-04 | #15889 | Add canonical-v2 flexible-shaft closed-loop replay with Wiffle/ProV1 bounded impact impulses, versioned drift budgets, and interval-scoped replay badges. |
| 2026-12-04 | #15887 | T2-WP3: add canonical-v2 closed-chain constrained IK gate with SE(3) grip/head residuals, bilateral closure, and phase-specific foot contact audits. |
| 2026-12-04 | #15873 | Add frozen per-club SE(3) calibration and monotone slope-bounded phase alignment map |
| 2026-12-04 | #15880 | Add native canonical-v2 TW_ProV1 trial contract and SHA-256-pinned threshold fixture (CO-10 T2-WP1) |
| 2026-12-04 | #15997 | Add GRF contact hysteresis gating, dual-pass 2nd-order zero-phase Butterworth wrench filtering, and active-hull BoS validity (WP-3) |
| 2026-12-04 | #15867 | Code-quality docstrings follow the public API, and Qt destroyed callbacks no longer close over self |
| 2026-12-04 | #15975 | Add SRP-8 single-pass multi-camera and phase-still GPU multiplexer |
| 2026-12-04 | #15936 | Add SRP-7 registry-generated SOPs, biomechanical semantic glossary, and list/describe CLI. |
| 2026-12-04 | #15971 | SRP-6 deterministic regeneration CLI, dual-verified resume journal, and #15660 GUI model-library load-back |
| 2026-12-04 | #15913 | Add SimulationOutput contract, shared midhands/CoP/superposition invariants, and #14756 lineage gate |
| 2026-12-04 | #16088 | swing report package manifest records per-job settings and inputs hash; a rerun reuses an output only while both still match, composites resume too |
| 2026-12-04 | #16089 | SRP-4 planner completed on main: catalog gains chart_set and summary kinds (report_charts, swing_summary), the planner refuses unknown item ids, unknown override options and bad views/speeds with the valid choices listed, dry-run manifests carry planned output names, the CLI answers to --include/--exclude (aliases --add/--drop), and executorless kinds report unavailable in the serial runner and the SRP-8 multiplexer. |
| 2026-12-04 | #16187 | Swing report package: one freeze-frame sheet per key phase, with tile gutters and the font set in composite_settings.json (SRP-3) |
| 2026-12-04 | #16150 | Each key phase now carries the rule that placed it and that rule's residual at the frozen state, and the detector is tested on the shipped seed swing (SRP-2 acceptance close-out on merged #15726) |
| 2026-12-04 | #16163 | Native viewer export: --ztcf-zvcf-hands compare draws the per-hand ZTCF/ZVCF arrows beside the midhands equivalent force and couple of the same case, with a colour-key row for each source |
| 2026-12-04 | #16007 | Add Slice 5 null-space strategy energy/momentum ledger comparison on #15494 bundles; remediated exact-head review findings (ranking restricted to complete rows, provenance carried into metrics output, _max_res/_ang_imp fail-closed guards pinned by tests) |
| 2026-12-04 | #16004 | Add 3D viewer overlay linkage, 2-family cap, ZTCF+ZVCF gating, and #15663 audit |
| 2026-12-04 | #15981 | Add synchronized signed component carpets and cumulative impulse/work waterfalls |
| 2026-12-04 | #15972 | Add per-segment & system momentum/energy balance evaluator and versioned tolerance policies |
| 2026-12-04 | #15911 | Add engine-agnostic momentum & energy ledger contract, adapters, and analytic fixtures |
| 2026-12-04 | #16003 | Support left-handed mirrored specs in apply_skinned_hand_wrists and refit_arms_to_club. |
| 2026-12-04 | #16207 | apply_grip_config configures a left-handed (mirrored) spec as the mirror of the right-handed configuration; mirror_spec_to_right_handed inverts the mirror |
| 2026-12-04 | #15980 | Migrate baked legacy specs to SubjectProfile presets and canonical-v2 model pins |
| 2026-12-04 | #15916 | Add ModelDefinition, SubjectProfile, MatchArtifact contracts and rebuildable manifest/resolver |
| 2026-12-04 | #16032 | Inventory and dry-run dedupe planner for legacy full-body specs and hipcal copies |
| 2026-12-04 | #16087 | Adds the content-hash dedupe verdict to the legacy spec inventory: each duplicate is classified bundle-pinned or reclaimable, assert_removal_safe fails closed on bundle copies, and find_unscanned_spec_paths proves the inventory roots are complete (27 copies, 2 clusters, 58190 bytes pinned, 0 reclaimable) |
| 2026-12-04 | #15676 | Bidirectional video/model overlay & camera perspective matching (Slice 1) |
| 2026-12-04 | #15970 | Carry optional GolferModelLock in ModelPackEntry and ModelRegistry with canonical lock validation |
| 2026-12-04 | #15938 | Add Slice 5 sequential and isolated joint kinematics with synthetic arm+club FK fixture |
| 2026-12-04 | #15982 | Flight-UI Slice 4: Add deterministic parkland tree-lined fairway geometry, showcase camera presets, flight-arc framing, and HUD layout config. |
| 2026-12-04 | #15940 | Biomechanics Slice 3: Kwon FSP, MacKenzie Net Force, TrackMan & Hogan planes + WSCG quiver overlay |
| 2026-12-04 | #15979 | Add Viewer Slice 2 body-part visibility/opacity, trace lines, frozen club strobes, and curled torque arrows |
| 2026-12-04 | #15905 | Add versioned overlay and geometry schema referencing canonical-v2 |
| 2026-12-04 | #15937 | Add Slice 0 playback responsibility map DAG, deterministic 60 FPS whole-swing quiver profiling fixture, and fail-closed frame budget profiler. |
| 2026-12-04 | #15883 | Clear the eight pinned pre-push mypy failures in five main-owned modules (numpy 2.2 stub NDArray-row typing) so main-merge pushes work again |
| 2026-12-04 | #15977 | Project the playback ball overlay with the camera look-at |
| 2026-12-04 | #16036 | Make the tour-matching viewer transport pause click race-free in the headless GUI e2e journey |
| 2026-12-04 | #15582 | Headless QTest launch-and-interact E2E tests for the Ground Reaction Plots GUI (Refs #15522) |
| 2026-12-04 | #15518 | Gate automerge arming on independent exact-head PASS; disarm on FIX-NEEDED (#15491). |
| 2026-12-04 | #16199 | Scene builders now load MuJoCo lighting only through the versioned render rig, which fails closed on drifted depth planes, shadow map, light ratios or acceptance view distances |
| 2026-12-04 | #16002 | Add versioned RenderRigSettings schema (render-rig-v1), MuJoCo scene_lighting bridge, and reference-calibrated frame qualification |
| 2026-12-04 | #16041 | Add adversarial hand geometry audit and 6-view +-45 deg contact-sheet fixtures |
| 2026-12-04 | #15872 | hand visual backends stay physics-invariant in MuJoCo: capsule-vs-skinned_human invariance regression (mass/inertia/qacc/contacts) with compiled-flag guard |
| 2026-12-04 | #16047 | Built-in hand-backend modules are now remembered only after register() returns, so one failing module no longer freezes the registry at a partial prefix; adds a retry test pair and a backend-set coverage floor guard. |
| 2026-12-04 | #16006 | Add whole-body golfer limb proportion audit against human anthropometric norms |
| 2026-12-04 | #16038 | Add golf address joint norm audit (#15297) in the model's own sign space: ranges read from HUMAN_RANGES_DEG rather than restated, each row's sense asserted against coordinate_sign_map, elbow and knee bands re-derived from the governed address bounds and the #12684 owner ruling, marker-evidence acceptance path, and tests written from repository authorities instead of the config under audit. |
| 2026-12-04 | #16046 | Blend golfer collar frame and collar-band skinning weights toward the head/neck so the collar opening stays snug at address |
| 2026-12-04 | #16058 | Test every replaced face when guarding the iso-line cut's drawn surface, so an intact cut is not called a hole |
| 2026-12-04 | #15286 | Matching pipeline option --placement-passes re-places markers on their segments from the solved swing and solves again |
| 2026-12-04 | #15269 | Place markers on their segments from a whole solved swing (place_markers_over_swing), with frame-count and move limits as settings |
| 2026-12-04 | #16162 | Every MuJoCo export seats the trail arm on the dual-grip closure after the hands are posed (trail wrist gap 47.7 mm to 0 on hands, ball_flight and forces; panel th_c1d77e90703a), with a fail-closed 40-case wrist-fit regression |
| 2026-12-04 | #16043 | Add TaperedGripProfile SDF, gradient, and shared surface mesh with flared butt cap for grip obstacle and rendering |
| 2026-12-04 | #16044 | Add finger adduction contact solver and neighbor surface-gap measurement for grip side-closing |
| 2026-12-04 | #16045 | Add switchable SoftPadBulgeConfig and apply_soft_pad_flatten_and_bulge corrective for pressed grip pads |
| 2026-12-04 | #15143 | Replace Shadow robot shell visuals with organic cupped skin loft, bilateral contact closure, and 1024px evidence; register Shadow on the shared ADR-0057 hand backend registry (opt-in, capsule stays the default) and pass the conformance contract |
| 2026-12-04 | #15452 | Rewrite the native export Quick Start and add the What Am I Looking At help page (G6) |
| 2026-12-04 | #15146 | Fix procedural_skin scale, coherent skeleton chaining, curved cupped palm slab with dorsal knuckle valleys, distal pad wrap, opposed thumb, Vardon overlap curl, and smooth 2x2 SSAA backend comparison renders |
| 2026-12-04 | #15140 | HRG-GB4 headless grip build preview from GB-2 stage receipts |
| 2026-12-04 | #16194 | Bundle Crocoddyl node-integration and tracking warm-start options and split the running action model factory to clear three 2027-01 budget waivers |
| 2026-12-04 | #16009 | Source-inspection guard tests resolve the repository from the test file instead of the working directory |
| 2026-12-04 | #14964 | Strict health probe, mutex-safe supervisor, and merged dynamic port API; Tauri BackendState supervisor with ephemeral port and stderr tail (Part of #14951).; Wire Tauri supervised backend port into getApiBase and CSP allowlist |
| 2026-12-04 | #16051 | Align TaskManager TTL and eviction guards with the R03 terminal-only contract and make this module's source reads CWD-independent |
| 2026-12-04 | #15558 | Preserve canonical candidate integrity when loading cross-engine replay inputs |
| 2026-12-04 | #16060 | Default native_viewer_export to modern skinned_human grip, skinned_cc0 body, and skinned_hand_wrists revision. |
| 2026-12-04 | #16050 | Grip-roll wording guard treats the SPEC change-log archive as history |
| 2026-12-04 | #15998 | Add deterministic trust-region impact target optimizer facade and reduced-model acceptance tests (SHOW-C3). |
| 2026-12-04 | #14798 | Add thumb-web shell and complete #13997 acceptance tests (270° coverage, tapered grip clearance).; Tighten #13997 grip shell tests: finger-only merged arc coverage and contact-patch clearance without 3 mm selection cap. |
| 2026-12-04 | #16138 | Drop architecture-budget waivers that already meet the limit or were split locally, without extending any expiry. |
| 2026-12-04 | #15933 | ML-WS-7: Inverse regressor kinematics->knots with fail-closed OOD rejection. |
| 2026-12-04 | #15932 | ML-WS-6: Train forward residual surrogate on native-corpus splits with epoch loss curves, mean-baseline eval, and proposal-only receipt. |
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
