# CI, Test, and Shard Diagnostics

Audited commit: `c2ca26a95243b1f1ffe006fcc8cc1fae5a778528`. `origin/main` fetched and equals HEAD. All source citations in this dossier refer to this SHA. Audit date: 2026-12-01 (America/Los_Angeles).

Status: evidence pass complete; native-engine and global CI artifact limitations are recorded below and in dossier 05. Static evidence is not native-runtime qualification; absent SDK results are **unverified in container**. No production code, PRs, or GitHub issues changed.


## Observed CI Run, Not a Timeout-Based Estimate

GitHub run [46823039992](https://github.com/D-sorganization/UpstreamDrift/actions/runs/46823039992), HEAD `c2ca26a95243b1f1ffe006fcc8cc1fae5a778528`, successful **merge_group** run (not a pull-request run). API timestamps: 2026-12-02 06:14:01Z–06:46:45Z (**32m44s**; Dec 1 22:14:01–22:46:45 Pacific). This sample is longer than the user’s 25–30 minute observation. Summed completed job intervals: **119.42 job-minutes** across 33 jobs. This is an observed runtime sum, not GitHub billed minutes; queue time, hosted billing multipliers and partial skipped work are distinct.

Read-only commands, repository working directory:

- `gh api 'repos/D-sorganization/UpstreamDrift/actions/runs?per_page=5' --jq '.workflow_runs[] | [.id,.name,.head_sha,.run_started_at,.updated_at,.conclusion] | @tsv'`: exit **0**.
- `gh api 'repos/D-sorganization/UpstreamDrift/actions/workflows/ci-standard.yml/runs?status=completed&per_page=3' --jq '.workflow_runs[] | [.id,.head_sha,.run_started_at,.updated_at,.conclusion] | @tsv'`: exit **0**.
- `gh api 'repos/D-sorganization/UpstreamDrift/actions/runs/46823039992/jobs?per_page=100' > /tmp/upstream-audit-jobs.json`: exit **0**; response fits one page (33 jobs).
- `gh run view 46823039992 --job 143261413007 --log > /tmp/upstream-audit-shard3.log`: log retrieval **failed** (Forbidden at `results-receiver.actions.githubusercontent.com`). The surrounding diagnostic shell exited 0 because it then printed API step timings; that shell status is **not** a successful log download. No CI test-duration contents were obtained. The original `gh` exit code was not separately preserved and is therefore unknown; failure text is definitive. Do not infer rate limiting or missing Git credentials from this host restriction.

### Job Timing Table

| Job | Job ID | Outcome | Seconds |
|---|---|---|---|

| unit-test-gate (3/3) | 143261413007 | success | 1925 |

| unit-test-gate (2/3) | 143261412976 | success | 1201 |

| unit-test-gate (1/3) | 143261413196 | success | 1007 |

| rust-wheel-parity | 143261412923 | success | 496 |

| code-quality | 143261412685 | success | 296 |

| repo-structure-gates | 143261412672 | success | 258 |

| tests (3.12) | 143261412962 | success | 236 |

| tests (3.11) | 143261413080 | success | 229 |

| security-scans | 143261412715 | success | 213 |

| frontend-tests | 143261412948 | success | 180 |

| shared-tools-consumer-contracts | 143261412911 | success | 179 |

| always-on-unit-lane | 143261413005 | success | 140 |

| alembic-postgres-round-trip | 143261412856 | success | 106 |

| core-only-install | 143261412988 | success | 81 |

| companion-workflows | 143261412720 | success | 74 |

| dependency-consistency | 143261412952 | success | 71 |

| agent-context | 143261215704 | success | 65 |

| impact-explorer-web-build | 143261412933 | success | 61 |

| rust-quality-gate (ubuntu-latest) | 143261412925 | success | 57 |

| publication-quality | 143261412892 | success | 56 |

| docs-governance-gates | 143261413064 | success | 46 |

| Enforce local-only workflow routing | 143261412608 | success | 42 |

| Rust Quickstart | 143261412930 | success | 30 |

| changed-paths | 143261215310 | success | 24 |

| seam-drift-gate | 143261412880 | success | 24 |

| Enforce URDF subsystem layering (ADR 0007) | 143261412686 | success | 22 |

| Enforce action SHA pinning | 143261412771 | success | 22 |

| Enforce workflow inventory | 143261412691 | success | 17 |

| quality-gate | 143275398423 | success | 4 |

| pick-runner | 143261215735 | success | 3 |

| parity-smoke | 143261254335 | skipped | 0 |

| arduino-build | 143261255239 | skipped | 0 |

| lighthouse-mobile | 143262769762 | skipped | 0 |

### Critical Shard Step Timings

These are API-reported intervals, not console-log estimates.

| Step | Seconds |
|---|---|

| Set up job | 1 |

| Clean corrupt git objects | 0 |

| Run actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 | 19 |

| Fetch default branch for ownership guards | 0 |

| Fetch pinned Tools packages | 3 |

| Install System Dependencies | 10 |

| Isolate Python tool cache (prevent shared-cache races) | 0 |

| Run actions/setup-python@5fda3b95a4ea91299a34e894583c3862153e4b97 | 1 |

| Purge pip cache | 0 |

| Create stub ui/dist for editable install | 0 |

| Install Unit Test Dependencies | 76 |

| Prepare job-owned Rust environment | 0 |

| Bootstrap rustup without editing shell profiles | 1 |

| Install Rust toolchain | 8 |

| Verify Rust toolchain | 2 |

| Cache Cargo registry | 3 |

| Build and install upstream-physics Rust kernel | 52 |

| Run Green-Suite Unit Gate | 1717 |

| Suite Marker Reach Summary (issue | 16 |

| Post Cache Cargo registry | 10 |

| Post Run actions/setup-python@5fda3b95a4ea91299a34e894583c3862153e4b97 | 0 |

| Post Fetch pinned Tools packages | 0 |

| Post Run actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 | 1 |

| Complete job | 0 |

## Why the Wall Clock Is High

1. **Straggler shard:** the three unit jobs took 1,007, 1,201 and 1,925 seconds. The slowest spent 1,717 seconds in pytest; its pre-test interval was about 176 seconds. Hashing whole files (`scripts/ci/pytest_unit_gate_shard.py:44`) balances neither test duration nor collection cost. This run proves imbalance, but does not identify which global test/fixture caused it because CI logs were inaccessible.
2. **Repeated setup:** every shard provisions a private Python environment, installs the dev lockfile, then reinstalls NumPy/SciPy (`.github/workflows/ci-standard.yml:1223`). Three shards also build the same upstream-physics release wheel (`.github/workflows/ci-standard.yml:1290`). On the critical shard dependency install was 76s and Rust build 52s. Registry caching alone does not reuse the compiled wheel.
3. **Cache contradiction:** setup-python enables pip caching and the next step purges pip cache; most installs also use `--no-cache-dir` (`.github/workflows/ci-standard.yml:1212`, `.github/workflows/ci-standard.yml:1221`). Preserve isolation and checksum guarantees while reusing an immutable verified wheelhouse; do not simply re-enable shared mutable environments (prior corruption is explicitly documented).
4. **Collection in multiple workers:** each job runs `-n 4` (`.github/workflows/ci-standard.yml:1351`) and imports its shard in each worker. Early ignore hook correctly skips other shard files before import (`scripts/ci/pytest_unit_gate_shard.py:70`), so the proposed optimization must retain this benefit. More workers can worsen import overhead or oversubscribe the runner; measure before increasing.
5. **Aggregate waits for every gate:** `quality-gate` depends on the unit matrix and other gates (`.github/workflows/ci-standard.yml:1668`); optimizing a 4-second aggregator cannot remove the 1,925-second dependency.
6. **Selection and quarantine are separate from coverage:** the unit gate uses `--no-cov`, excludes native engine markers, enables a quarantine ledger, and accepts pytest exit 5 (`.github/workflows/ci-standard.yml:1301`, `.github/workflows/ci-standard.yml:1349`, `.github/workflows/ci-standard.yml:1366`). A green shard does not prove every scientific test executed. Do not count quarantine skips as passes or improve speed by expanding exclusions.

## Measured Top Twenty Durations (Local Selected Suites Only)

A global top-20 CI ranking is **unverified** because job logs are blocked. The table below is the actual `--durations=20` report from the final local biomechanics/force-overlay/sharding run, with call/setup/teardown distinguished. It is not presented as the repository’s global slowest twenty.

| Seconds | Phase | Test / Fixture Scope | Exact Source |
|---|---|---|---|

| 4.38 | call | `tests/unit/force_overlay/test_playback.py::test_render_force_playback_half_speed_roughly_doubles_frames` | `tests/unit/force_overlay/test_playback.py:218` |

| 3.48 | call | `tests/unit/biomechanics/test_biomechanics_facade.py::test_import_star_populates_all_symbols` | `tests/unit/biomechanics/test_biomechanics_facade.py:237` |

| 2.24 | call | `tests/ci/test_unit_gate_shard.py::test_real_collection_partitions_under_the_repository_conftest` | `tests/ci/test_unit_gate_shard.py:156` |

| 1.80 | call | `tests/unit/force_overlay/test_playback.py::test_render_force_playback_is_time_based_not_index_based` | `tests/unit/force_overlay/test_playback.py:203` |

| 1.59 | call | `tests/unit/force_overlay/test_canonical_driver_grf_no_clamp.py::test_native_export_glyphs_are_never_clamped_over_the_driver_swing` | `tests/unit/force_overlay/test_canonical_driver_grf_no_clamp.py:118` |

| 1.02 | call | `tests/unit/biomechanics/test_biomechanics_facade.py::test_optional_import_error_sets_paired_symbols_to_none` | `tests/unit/biomechanics/test_biomechanics_facade.py:252` |

| 0.80 | call | `tests/unit/biomechanics/test_ground_reaction_plot_widget.py::test_widget_starts_unavailable_and_draws_six_panels` | `tests/unit/biomechanics/test_ground_reaction_plot_widget.py:54` |

| 0.70 | call | `tests/unit/biomechanics/test_ground_reaction_plate_import_dialog.py::test_host_context_skips_the_dialog` | `tests/unit/biomechanics/test_ground_reaction_plate_import_dialog.py:153` |

| 0.69 | call | `tests/unit/biomechanics/test_club_solids_partition.py::test_a_flexible_shaft_club_counts_its_links_in_the_mass_check[driver]` | `tests/unit/biomechanics/test_club_solids_partition.py:224` |

| 0.67 | call | `tests/unit/biomechanics/test_ground_reaction_plate_import_dialog.py::test_import_asks_for_declarations_then_overlays` | `tests/unit/biomechanics/test_ground_reaction_plate_import_dialog.py:135` |

| 0.67 | call | `tests/unit/biomechanics/test_ground_reaction_plate_import_widget.py::test_unqualified_trial_shows_the_banner` | `tests/unit/biomechanics/test_ground_reaction_plate_import_widget.py:67` |

| 0.64 | call | `tests/unit/force_overlay/test_lazy_glyph_import.py::test_contracts_and_urdf_exporter_import_without_matplotlib` | `tests/unit/force_overlay/test_lazy_glyph_import.py:48` |

| 0.61 | call | `tests/unit/biomechanics/test_ground_reaction_plot_renderer.py::test_six_panels_with_title_case_titles_and_event_markers` | `tests/unit/biomechanics/test_ground_reaction_plot_renderer.py:49` |

| 0.51 | call | `tests/unit/biomechanics/test_ground_reaction_plot_renderer.py::test_the_band_names_its_declared_uncertainty_source` | `tests/unit/biomechanics/test_ground_reaction_plot_renderer.py:178` |

| 0.45 | call | `tests/unit/force_overlay/test_opencv_glyphs.py::test_pinhole_projection_and_arrow_colors` | `tests/unit/force_overlay/test_opencv_glyphs.py:109` |

| 0.42 | call | `tests/unit/force_overlay/test_playback.py::test_render_force_playback_fps_ten_matches_legacy_frame_count` | `tests/unit/force_overlay/test_playback.py:231` |

| 0.42 | call | `tests/unit/biomechanics/test_ground_reaction_plot_renderer.py::test_measured_overlay_is_dashed_and_unqualified_banner_is_drawn` | `tests/unit/biomechanics/test_ground_reaction_plot_renderer.py:115` |

| 0.38 | call | `tests/unit/biomechanics/test_ground_reaction_plate_import_widget.py::test_import_forwards_the_context_reading_options` | `tests/unit/biomechanics/test_ground_reaction_plate_import_widget.py:113` |

| 0.32 | call | `tests/unit/biomechanics/test_ground_reaction_plot_widget.py::test_widget_loads_the_api_payload_json` | `tests/unit/biomechanics/test_ground_reaction_plot_widget.py:70` |

| 0.30 | setup | `tests/unit/force_overlay/test_ellipsoid_glyph.py::test_bad_radii_raise[radii0]` | `tests/unit/force_overlay/test_ellipsoid_glyph.py:58` |

## Executed Test and Setup Ledger

All commands below ran from `/workspace/UpstreamDrift`. Paths under `/tmp` are transient; substantive results and reproduction logic are preserved here and in dossier 02.

| Command / Stage | Exit / Outcome | Interpretation |
|---|---|---|
| `git rev-parse HEAD` | 0; audited SHA | Clean baseline before dossier creation. |
| `git rev-parse origin/main` before fetch | 128 | Remote-tracking ref absent; not evidence of unavailable Git access. |
| `git fetch origin main:refs/remotes/origin/main` | 0 | Fetched ref equals audited HEAD. |
| `git submodule update --init vendor/ud-tools` | 0; pin `f468d80f3e0a78e611051edaf95fea43bdf75973` | Restored declared prerequisite; no submodule source or pin edit. |
| Initial four-file pytest command below | 2; three collection errors | Pinned Tools absent. No tests certified by this run. |
| Same command after initializing Tools | 0; **79 passed**, 14 warnings, 11.04s | Real test execution; includes sharding tests. |
| Expanded command without real Qt | 1; **5 failed, 882 passed, 15 skipped**, 17 warnings, 47.39s | Qt MagicMock behavior diagnosed; failures not silently ignored. |
| `UV_CACHE_DIR=/workspace/cache/uv uv pip install --python /workspace/venvs/upstream/bin/python PyQt6` | 0 | Installed PyQt6 6.12.1; Qt reports 6.12.0. |
| Expanded command with real Qt and writable cache | 0; **899 passed, 3 skipped**, 17 warnings, 45.30s | GUI failures resolved by actual dependency. No assertions changed. |
| Native model probe | 0 outer probe; individual results in dossier 01 | 14 models compile/forward/step; bilateral Shadow scene fails; keyframes fragment intentionally not standalone. |
| Native EGL golfer render | 0 | 64×64 RGB from actual MuJoCo renderer; no overlay correctness claim. |

Four-file command:

```sh
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg MUJOCO_GL=egl SDL_VIDEODRIVER=dummy /workspace/venvs/upstream/bin/python -m pytest tests/ci/test_unit_gate_shard.py tests/unit/biomechanics/test_ztcf.py tests/unit/force_overlay/test_conversions.py tests/unit/force_overlay/test_contracts.py --durations=20 --junitxml=/tmp/upstream-audit-tests.xml
```

Expanded command (the failed run omitted `XDG_CACHE_HOME`, used a different XML filename, and preceded Qt installation):

```sh
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg MUJOCO_GL=egl SDL_VIDEODRIVER=dummy XDG_CACHE_HOME=/workspace/cache /workspace/venvs/upstream/bin/python -m pytest tests/unit/biomechanics tests/unit/force_overlay tests/ci/test_unit_gate_shard.py --durations=20 --junitxml=/tmp/upstream-audit-expanded-final.xml
```

Final skips: optional `upstream_muscle` Rust binding unavailable; scikit-learn unavailable for synergy analysis; `tests/unit/biomechanics/test_grf_visualization.py:10` explicitly skips because rendering fails in headless mode. The latter skip remains even though native MuJoCo rendering works: different render stacks, not interchangeable evidence. 153 collected tests were reported without a suite marker; adding `-m unit` would change selection, so the local expanded result must not be represented as identical to CI’s unit selection.

## Mock and Order-Dependence Audit

- `tests/unit/conftest.py:46` installs fresh per-unit SDK mocks; `tests/unit/conftest.py:138` resets engine availability to mitigate poisoned availability caching. These are real defenses, not proof that every order is safe.
- `tests/unit/test_pinocchio_physics_engine.py:40` patches SDK modules: useful wrapper-contract checks, not native dynamics verification. Pair with optional real native parity tests for scientific claims.
- `tests/conftest.py:246` supplies mock Qt when absent; unguarded real-render assertions in `tests/unit/force_overlay/test_qpainter_glyphs.py:11` caused four failures, plus the ground-reaction plot-widget test. Installation of real Qt made all five pass. F10 is a missing-dependency boundary defect; no stochastic flakiness demonstrated.
- The default run filters native/slow/network tests and the gate has a quarantine mechanism (`.github/workflows/ci-standard.yml:1301`). Quarantined test identities are in `scripts/config/unit_gate_quarantine.json:1`; a ledger entry is declared debt, not a reproduced flaky test. No new quarantine entries are recommended.
- No Qt teardown hang reproduced. Full reverse-order/randomized suite execution was not run; order-dependent cases remain unverified. Preserve actual native and GUI jobs when rebalancing.

## Zero-Coverage-Loss Plan and the 40% Target

**Measured merge-group baseline 1,964s; illustrative 40% target ≤1,178.4s (19m38.4s).** A comparable PR baseline must be measured separately because tier selection differs by event. Summed unit-job elapsed time is 4,133s (68m53s), and its arithmetic three-way mean is 1,377.7s (22m57.7s). **Correction:** that mean is a fixed-elapsed-work planning heuristic, not a mathematical lower bound: each job has four xdist workers, idle tails, repeated imports/setup and variable runner contention. Better packing can reduce summed elapsed time, so the initial categorical claim that three-shard rebalancing cannot achieve 40% is withdrawn. No speedup is established without an equivalent-event experiment.

Proposed measured experiment:

1. Publish JUnit durations and collection/setup/teardown timing per shard; include SHA, Python/SDK/runner identity and exact node IDs. This is required before choosing a global slow-test optimization.
2. Build and checksum-verify the Rust wheel once per compatible Python/platform/lock/toolchain key, distribute to the shards; do the same for a read-only dependency wheelhouse. Keep private job environments and native import probes; avoid cross-job mutable venvs.
3. First fix explicit-file shard duplication and mixed-diff selector safety (independent review below), then evaluate the existing three-shard design before trialing four/five duration-balanced deterministic shards; keep worker concurrency bounded by physical CPU allocation and runner capacity. If all five jobs have concurrent capacity, existing total unit job work /5 is ~827s; orchestration, serial fixture cost and wheel preparation must be measured. Four shards average ~1,033s and may also meet the target if skew and setup shrink. These are planning bounds, not a performance promise.
4. Retain module-level early collection filtering and stable assignment. Validate union/disjointness for N=3,4,5 using actual collection (the existing test’s primary file partition example uses N=2: `tests/ci/test_unit_gate_shard.py:59`). Pin timing-map version with deterministic fallback for new modules.
5. Accept only after ≥5 comparable PR runs: p95 required-check wall time ≤60% of a same-event, same-tier baseline; identical selected node-ID union; unchanged skipped/xfail/quarantine identities and independently measured coverage scope; same Rust/native probes; no increased CPU oversubscription or runner queue tail. Report runner-minute cost separately (more shards can increase it).

No speedup was implemented or measured in this audit. Artifact-host access or downloaded CI JUnit reports is needed to rank the true global slowest tests and fixtures. All independent local diagnostics above are complete.


## Repository File Preservation

The expanded test run rewrote tracked `docs/development/fto_26_demo_still.png`. The pre-audit working tree was clean, so this test-generated change was restored with `git restore -- docs/development/fto_26_demo_still.png` (exit 0). Final `git status --short` reports only the new audit folder. No test code, production source, lockfile or model asset was changed. Whole-source discovery parsed 5,982 Python source/script files without a SyntaxError; that parse check is not scientific/runtime qualification.

## Review Checkpoint and Additional Validation

The `gh api repos/D-sorganization/UpstreamDrift/actions/runs/46823039992` metadata query exited 0 and confirms `event=merge_group`; the earlier use of this run as an unqualified PR baseline is corrected above. Open-issue inventory command `gh issue list --repo D-sorganization/UpstreamDrift --state open --limit 1000 --json number,title,body,url,updatedAt,labels` exited 0 and returned 172 issues, below the limit; this is the current open inventory, not historical closed/merged coverage.

Additional local mandatory-scope tests: `QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg /workspace/venvs/upstream/bin/python -m pytest tests/unit/dbc tests/unit/core tests/unit/utils` exited 0: **1,057 passed, 60 skipped, 21 subtests passed**, 3 warnings, 25.32s. The skips include six unavailable Rust impact/flight tests and 54 pending Tools-vendor fixes. This suite is separate from the earlier 899-test result; no combined unique-test total is asserted.

Whole-tree `ruff check .` exited 1 with 12 pre-existing errors; `ruff format --check .` exited 1 with 207 files needing formatting. All changed files are Markdown. `python -m scripts.pre_pr` exited 1 because UpstreamDrift has no such module; the copy in `vendor/ud-tools/scripts/pre_pr.py` targets its own Tools root and is not a valid replacement check for this repository. No hooks or quality gates were disabled; no unrelated source was reformatted. These are recorded baseline limitations, not passing checks.

`python scripts/check_document_title_case.py docs/development/upstreamdrift-master-audit-2026-12/*.md` checked five documents and exited 0 before this review batch. The earlier directory-only argument reported one item and is not used as evidence of five-file validation. Final checks will rerun after integration.

## Independent CI and Test-Reach Review

Source baseline: `c2ca26a95243b1f1ffe006fcc8cc1fae5a778528`. Reviewed the repository's AGENTS.md, CLAUDE.md, existing dossier 04, actual workflow/plugin/selector/marker/quarantine implementations, the saved GitHub jobs response, and issue snapshots for #16139 and #16066. This review changed no repository file or Git/GitHub state; scratch probes and reports are under `/tmp`.

### Most Important Corrections and New Findings

#### CI-R1 [HIGH] — Explicit Fast-Tier Test Arguments Bypass File Sharding and Duplicate Selected Tests Across Every Shard

**Source chain:** `.github/workflows/ci-standard.yml:1326` enters fast-tier selection on PRs; `:1338`–`:1339` reads selected module paths; `:1358`–`:1359` appends them as explicit pytest positional arguments. `scripts/ci/pytest_unit_gate_shard.py:70`–`:88` implements ownership solely in `pytest_ignore_collect`. Pytest does not apply its ordinary directory ignore mechanism to explicitly requested initial test files. There is no later ownership filter in the plugin.

**Reproduction:** `tests/ci/test_pytest_fast_tier_module_selection.py` hashes to shard **1/3**. Each of the three commands below nevertheless collected **10** tests and exited **0**:

```sh
QT_QPA_PLATFORM=offscreen PYTHONPATH=. /workspace/venvs/upstream/bin/python -m pytest tests/ci/test_pytest_fast_tier_module_selection.py -p scripts.ci.pytest_unit_gate_shard --unit-gate-shard=1/3 --collect-only -q
QT_QPA_PLATFORM=offscreen PYTHONPATH=. /workspace/venvs/upstream/bin/python -m pytest tests/ci/test_pytest_fast_tier_module_selection.py -p scripts.ci.pytest_unit_gate_shard --unit-gate-shard=2/3 --collect-only -q
QT_QPA_PLATFORM=offscreen PYTHONPATH=. /workspace/venvs/upstream/bin/python -m pytest tests/ci/test_pytest_fast_tier_module_selection.py -p scripts.ci.pytest_unit_gate_shard --unit-gate-shard=3/3 --collect-only -q
```

Working directory: `/workspace/UpstreamDrift`. Output for all three: `tests/ci/test_pytest_fast_tier_module_selection.py: 10`. Logs: `/tmp/upstream-ci-explicit-shard-{1,2,3}.log`. Collection uses real installed pytest and repository conftest; this is not an AST simulation or a mock of the shard hook.

**Why existing tests miss it:** `tests/ci/test_unit_gate_shard.py:117` sets `_COLLECT_DIR = "tests/helpers"`; `:139` passes that directory, not explicit selected files. The real-collection test at `:156`–`:169` proves only directory traversal partitions at N=2. The CRC32 mathematical ownership and direct hook tests cannot prove explicit CLI arguments are filtered.

**Impact:** On fast PRs where selection returns modules, all three matrix jobs can import and execute the entire selected set, multiplying test work and side-effect exposure. Full/unscoped directory traversal remains properly sharded; do not attribute this bug to every merge-group run. Adding more shards before fixing it can increase duplication rather than shorten the selected PR test workload.

**Minimal correction:** Partition explicit selected module arguments against the exact same ownership function before passing them to pytest, or make the plugin enforce ownership on initial paths while preserving early directory filtering. Do not fix by dropping coverage, skipping selected files, or ignoring all exit-5 runs without a manifest. An expected empty owned partition must have a recorded reason and exact union proof.

**Acceptance:** For explicit module paths, explicit node IDs, directory paths and mixed arguments, real collection/execution at N=3/4/5 must produce the identical unsharded selected node-ID union, pairwise disjoint nonempty ownership, and no duplicates. Verify an intentionally empty shard is distinguished from an unexpectedly empty entire selection. Include a production-like `pytest_targets` argument-array test rather than another direct-call hook test.

#### CI-R2 [HIGH] — One Mapped Change Masks Other Unmapped Source Changes in Fast PR Selection

**Source:** `scripts/ci/pytest_fast_tier_module_selection.py:155`–`:176` accumulates all mappings but checks only whether the final aggregate `modules` set is empty. Its module docstring `:7` promises unmapped source changes fall back to full. The implementation does not enforce this per changed source path.

**Executed reproduction, exit 0:**

```sh
PYTHONPATH=. /workspace/venvs/upstream/bin/python - <<'PY'
from scripts.ci.pytest_fast_tier_module_selection import select_modules
print(select_modules(tier='fast', changed_files=['src/api/server.py']))
print(select_modules(tier='fast', changed_files=[
    'tests/unit/force_overlay/test_contracts.py', 'src/api/server.py']))
PY
```

Actual results:

```text
SelectionDecision(mode='full', modules=(), reason='no_mapped_modules')
SelectionDecision(mode='modules', modules=('tests/scripts/test_monolith_register.py', 'tests/unit/force_overlay/test_contracts.py'), reason='mapped')
```

`src/api/server.py` exists and has no same-stem mapping. Adding an unrelated mapped changed test converts a safe full run to just that test and a monolith-register guard; the server's behavioral consumers disappear. This is ordinary PR behavior because `scripts/ci/classify_event_tier.py:69`–`:71` classifies `pull_request` as fast and workflow `:1326` invokes this selector there.

**Impact:** Scientifically/operationally relevant regressions can escape PR feedback because one changed test creates a misleading nonempty selection. Full merge-group selection can still catch them later; that does not make PR selection complete. Current passing selector contracts do not cover mixed mapped+unmapped diffs (`tests/ci/test_pytest_fast_tier_module_selection.py:22`–`:149`).

**Minimal correction:** Track a decision for each executable/source/config change; any unsupported relevant path forces full. Use dependency-aware mapping or conservative fallback for downstream consumers rather than assuming same stem proves dependency closure. Preserve cheap mandatory contract guards separately from behavioral mapping so adding a guard cannot make an otherwise unmapped change appear covered.

**Acceptance:** Mixed mapped-test + unmapped-source; mapped-source + unmapped-source; deletion/rename; new source with no test; shared-core/workflow/config changes must all fail toward full as appropriate. Existing mapped-only cases must retain their selected module contract. Compare the selected behavioral dependency closure, not just a nonempty file list.

#### CI-R3 [MEDIUM] — “Reach” Checks Measure Potential Marker Classification, Not Actual Executed Test Reach

**Source:** `tests/conftest.py:1433`–`:1440` defines selected_count as total items minus items carrying none of the recognized suite markers. Any `integration`, `slow`, `e2e`, etc. marker counts as classified, regardless of the unit gate's actual marker expression, optional availability, quarantine, or runtime outcome. The output helper labels the result `selected/total` (`tests/helpers/suite_marker_reach.py:143`–`:154`). It is a selectability/classification census, not proof of executed tests.

The static audit further assumes all unmarked directory-inferred tests become marked (`scripts/ci/audit_suite_marker_reach.py:92`–`:105`). The runtime deliberately excludes many legacy baseline node IDs by default (`tests/helpers/suite_marker_reach.py:94`–`:100`, `:128`–`:133`) unless an include-baseline setting is enabled or the path is in a verified directory. `unit-test-gate` sets `UD_AUTO_MARK_BY_DIRECTORY=1` but not `UD_AUTO_MARK_INCLUDE_BASELINE` (`.github/workflows/ci-standard.yml:1320`). Therefore the static post-inference count is not the active gate's selection.

**Executed isolated helper check, exit 0:** A synthetic unmarked item `tests/unit/test_example.py::test_value`, supplied in baseline_nodeids, has `infer_directory_suite_marker(...) == 'unit'`, but `apply_directory_suite_auto_markers([item], enabled=True, include_baseline=False, baseline_nodeids=frozenset([nodeid]))` returns `0` and adds no marker. This is intentional legacy-debt policy; the defect is presenting potential reach as actual reach.

**Impact:** A 100% directory “reach” check or ≥85% classification target can remain green while many tests are not unit-selected, are optional-skipped, quarantined, or never executed. This is a material evidence gap when optimizing CI with a zero-coverage-loss requirement.

**Minimal correction:** Keep potential marker classification as a distinctly named hygiene metric. Add a separate runtime manifest: discovered, deselected by expression, omitted at collection by optional dependency, quarantined, skipped, xfailed, passed, failed, and actual execution phase; retain each node ID and reason. Do not expand baseline opt-in solely to make a percentage look good.

**Acceptance:** A fixture corpus containing unit/integration/slow/unmarked-baseline/optional/quarantined tests must report each bucket correctly; the sum must reconcile to discovery without counting skipped/deselected tests as passed. Full and fast gate manifests must be comparable at the same source SHA and environment identity.

#### CI-R4 [MEDIUM] — Current Ordinary Gate Paths Do Not Establish a Measured Global Coverage Baseline

**Source:** `.github/workflows/ci-standard.yml:1355` disables coverage for the unit gate. The `tests` matrix is only enabled for tier `full` at `:2101`; `scripts/ci/classify_event_tier.py:69` sends PR and push to fast. In the full core lane, default-branch runs explicitly reset coverage to `--no-cov` (`:2361`–`:2372`), source/dependency diff paths also reset it (`:2469`–`:2479`), and changed-test-only PR-scoped execution uses `--no-cov` (`:2485`). Per-package coverage enforcement is conditional on actual generated-coverage output flags (`:2657`–`:2682`). Aggregate text explicitly reports coverage not measured (`:1835`).

**Diagnosis:** This is a deliberately narrowed dependency-light lane with an initial `--cov=src` fallback, not evidence that the global configured coverage floor is exercised on every normal PR/main/merge workflow. Do not claim the project has no coverage anywhere: other workflows and special branches can measure coverage, and pyproject coverage policy remains a declared contract. The audit must distinguish declaration from observed gate execution.

**Minimal correction:** Inventory which required event/branch lanes actually produce coverage, at what source scope, from which tests and SDKs. Establish a separately measured baseline before claiming a coverage percentage is preserved. A CI speedup can preserve exact test reach even when no coverage percentage was measured; those are two different acceptance conditions.

**Acceptance:** At least one documented required event produces a fresh coverage artifact with scope, selected node-ID manifest and enforced thresholds; stale/missing/no-cov artifacts cannot satisfy it. Preserve native and non-native test matrices separately. Do not infer coverage from a passing `quality-gate` name.

### Corrections to Initial Dossier's Timing Inference

The saved `/tmp/upstream-audit-jobs.json` contains exactly 33 jobs, matching total_count. Recomputed elapsed interval sum is **7,165 s = 119.4167 job-minutes**, confirming the arithmetic in dossier 04. Unit job intervals are **1,007 / 1,201 / 1,925 s**, all starting at 06:14:32Z. Their Green-Suite steps are **828 / 977 / 1,717 s**. Unit jobs are all `ubuntu-latest` in this sample (distinct runner instances). One job API interval still cannot establish per-test causality or CPU allocation.

The dossier's claimed mathematical lower bound of `sum(unit job elapsed) / 3 = 1,377.7s`, and conclusion that three-shard rebalancing cannot achieve ≥40%, are **overstated**. Each job runs four xdist workers. Job elapsed includes serial setup, repeated imports, scheduling, worker idle tails, and runner-specific contention. Reassigning modules can change those terms and worker utilization; the sum of job wall-times is not invariant CPU work. The calculation is a useful **fixed-cost planning heuristic**, not an impossibility proof. A valid lower bound would need measured serial prerequisites, per-node work/fixture dependencies and worker-capacity assumptions. Nor does adding shards guarantee speedup: explicit-file duplication (CI-R1), queue capacity, repeated setup and artifact fan-out must first be addressed.

The sample's workflow event must also be reported before using its 32m44 baseline to promise PR latency reduction: source makes fast PR selection and full merge-group selection materially different. The saved jobs object lacks the run's event. Parent independently verified `event=merge_group` via the run API (exit 0). Do not silently reuse a merge-group or manual/full sample as a fast-PR baseline.

The artifact/log-host restriction remains an honest limitation: no global top-20 slowest test list can be derived from these job timings. The dossier's measured local top-20 subset should remain explicitly scoped as such.

### What Is Working and Should Be Preserved

- CRC32 ownership is stable across processes, and the directory-ignore hook's `tryfirst=True` is a real guard against the root conftest returning False before other plugins run (`scripts/ci/pytest_unit_gate_shard.py:70`). Do not discard early filtering while fixing initial-file args.
- Directory collection integration tests exercise real subprocess collection, not only a synthetic hash calculation (`tests/ci/test_unit_gate_shard.py:120`–`:169`). Extend them rather than replacing them with more mocks.
- Quarantine debt is a removal-only ledger with explicit ownership/reproduction clusters (`scripts/config/unit_gate_quarantine_clusters.json:1`, `scripts/ci/check_unit_gate_quarantine.py:166`), not silent pass conversion. Root hook adds skip markers (`tests/conftest.py:1389`–`:1394`). Missing/unreadable ledger applies no skips, so it fails toward retaining real failures.
- The legacy unit-gate ledger and the newer marker quarantine are distinct. The latter skips markers on every event except merge_group (`tests/conftest.py:1397`–`:1415`), despite its docstring saying “PR fast tier.” The unit-gate ledger is still applied when UNIT_GATE_QUARANTINE=1 even in merge_group. Do not claim merge_group runs all quarantined tests.
- Test-suite fixture code does try to remove collection SDK mocks when moving outside tests/unit and resets availability cache between unit tests (`tests/unit/conftest.py:116`–`:154`). This mitigates contamination but does not prove every imported module's retained class references are native.
- The final upstream environment has actual Qt. Earlier absent-Qt pixel tests were incorrectly allowed to run against synthetic Qt because hard-coded optional GUI path rules did not cover every renderer. The existing fake-GUI skip mechanism is present (`tests/conftest.py:591`), so the minimal fix is to correct the boundary, not invent another global mock.

### Current Issue Plan Assessment

#### #16139 — Test Retirements at PR Time and Rebalance Three Unit Shards

Read from parent-supplied open issue snapshot at review time. Body asks for deleted-test guard at PR time with explicit reviewed retirements, retained merged-result enforcement, measured three-shard rebalance, overlap documentation with tests(3.11)/(3.12)/always-on, and no lane demotion/auto-merge.

**Good design:** PR-time retirement checks address a real timing gap: core `tests` job is full-only (`.github/workflows/ci-standard.yml:2101`), so its deleted-test guard at `:2403` is not normal fast-PR feedback. Retaining merged-result checks is correct. Measured runtimes and no lane demotion are appropriate constraints.

**Missing acceptance prerequisites:**

1. Fix CI-R1 explicit-file duplication before rebalance; otherwise a measured merge-group rebalance does not fix fast PR work.
2. Fix CI-R2 per-change fallback safety before treating scoped green runs as complete affected-test coverage.
3. Publish actual node-ID union/disjointness, selection mode, event, runner/Python/SDK identity and JUnit durations. Static module count equality is insufficient.
4. Preserve genuine test retirements with reviewed reason and former acceptance owner; no “retirement” that merely removes a failing scientific invariant.
5. Treat any speed target as measured A/B outcome at comparable event/runner shape, not guaranteed by shard count. Keep runner-minute and wall-clock objectives distinct.

Suggested bounded decomposition: selector safety regression/fix; explicit-arg ownership regression/fix; independent retirement guard; then measured duration rebalance. Each can fit a narrowly scoped PR with no scientific behavior edits. Parent can link these as audit recommendations without filing or changing issues.

#### #16066 — QC Overhaul and Real-Outcome Testing

Body describes a held five-PR Expert Panel plan: fresh-process production harness/anti-mock ratchet, strict exporter telemetry, conservation/sign checks, decoded-pixel ROI flicker, and signed orientation/contact sheet. It explicitly holds dispatch until the listed active Stage A work completes.

**Good design:** The fresh-process real-bundle harness addresses fixture SDK mocks failing to prove native rendering/physics. Per-frame telemetry plus decoded pixels guards both data and display layers; reference windows and zero-crossing calibration avoid superficial “arrow present” assertions. Signed camera-space facing checks are more meaningful than mere model load.

**Necessary refinements:**

- Make every acceptance route record real SDK/version/model/source hashes and exact command exit; known-missing optional environments must not silently skip while an overall showcase requirement passes.
- The anti-mock ratchet should distinguish wrapper unit tests (legitimate mocks) from scientific/render acceptance (must be real). Do not delete broad useful unit coverage as “mock-only” to improve CI time.
- Harness must be an actually invoked required gate for the relevant delivered artifact; an isolated local tool or nonrequired manual workflow is stranded acceptance.
- Pin the same bundle/pin/quantity definitions used by the shipped launcher/exporter, and inject failures to verify strict mode genuinely rejects unavailable providers. Positive data-only mocks cannot qualify real outcome.
- ROI flicker must track identity across projection changes, genuine zero crossings/occlusion and final decoded output. Runtime telemetry does not prove decoded pixels; decoded pixels do not prove scientific force values.
- Preserve the hold and overlap coordination. Audit recommendations are not permission to bypass it.

### Recommended Performance Experiment

1. Establish separate baseline cohorts for fast PR (modules and conservative-full fallback), merge_group full, and docs-only/always-on. Report p50/p95 of required-check elapsed, queued time, summed job-minutes, selected/executed counts and test IDs.
2. Fix CI-R1 and CI-R2 without reducing intended test reach.
3. Record file/node durations including collection, fixture setup/teardown and worker idle times. Native engine tests need their own cohort.
4. Compare duration-balanced three-shard assignment first, then four/five only if measured runner capacity permits. Keep exact dependency probes; reuse verified immutable wheels keyed by Python/platform/toolchain/lock/source hashes instead of shared mutable venvs.
5. Demonstrate ≥40% reduction on comparable event cohorts, not a mix of faster docs PRs and slower full runs; preserve node-ID union, skip reasons/quarantine sets and independently measured coverage scope. A five-run sample is preliminary, not statistically robust p95 evidence.

### Executed Validation Ledger

All successful commands ran from `/workspace/UpstreamDrift` against unchanged production source. Parent may be committing docs concurrently; source references remain baseline c2ca26a.

1. Direct selector/ownership/helper Python probes shown above: exit 0; observed results preserved here.
2. Existing contract suites:

```sh
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg MUJOCO_GL=egl SDL_VIDEODRIVER=dummy XDG_CACHE_HOME=/workspace/cache /workspace/venvs/upstream/bin/python -m pytest tests/ci/test_pytest_fast_tier_module_selection.py tests/ci/test_unit_gate_quarantine_contract.py tests/ci/test_pytest_quarantine.py tests/unit/ci/test_suite_marker_reach_14947.py -q --durations=10 --junitxml=/tmp/upstream-ci-review-tests.xml
```

Exit **0**, JUnit **45 tests, 0 failures, 0 errors, 0 skips**, 12.103s suite elapsed. The passing contracts coexist with the newly reproduced missing-case defects; no assertion was modified. Slowest local contract: `test_audit_suite_marker_reach_repo_baseline`, 8.63s call, which scans current test source.

3. The explicit-file collection commands in CI-R1 each exit 0 with ten selected tests. Separate real execution probes were also launched with `-m unit -o addopts= -q --junitxml=/tmp/upstream-ci-explicit-run-K.xml`; see final appended results below.
4. An attempted external three-test reach probe using `-p tests.conftest /tmp/upstream-ci-probe/test_reach.py` failed during plugin import (`No module named tests.conftest`), exit 1, both with relative and absolute PYTHONPATH. This did not validate hook timing or production behavior and is not used as a finding. The reach assessment relies on the real code paths and the separately successful isolated helper check. The probe files live only under /tmp.

No GitHub API request was made by this reviewer; issue/job data were local snapshots supplied by parent. Native-physics validity and whole-suite order-flakiness were not claimed from these CI-contract checks.

#### Explicit-File Execution Results

- Shard 1/3: tests=10, failures=0, errors=0, skips=0; all real executions returned exit 0. The same 10 test IDs ran in every shard although the module owner is shard 1.
- Shard 2/3: tests=10, failures=0, errors=0, skips=0; all real executions returned exit 0. The same 10 test IDs ran in every shard although the module owner is shard 1.
- Shard 3/3: tests=10, failures=0, errors=0, skips=0; all real executions returned exit 0. The same 10 test IDs ran in every shard although the module owner is shard 1.

## Independent Review Validation Ledger

Every count below is scoped to its command; overlapping suites must not be summed as unique project coverage. Commands, exact paths and outputs are preserved in the corresponding reviewer sections of dossiers 01–03 and this dossier.

| Review Slice | Observed Result | What It Establishes / Does Not Establish |
|---|---|---|
| Astra selected GRF/perturbation/OpenSim-wrapper suites | 95 passed, exit 0 | Existing compatibility tests pass despite independently reproduced native sampling/statistical gaps; native OpenSim remains unavailable. |
| Native recorder/contact and post-hoc probes | Both exit 0, observed-defect assertions | Actual MuJoCo engine + flagship shape, gear-5 force mapping, anchored-floor contact, gravity-label and live-state mutation evidence. |
| Terrain/deprecation seam suites | 197 passed, 2 failed, exit 1 | Two reproduced substring-scanner failures; old-tree terrain tests miss canonical serializer loss. |
| CI selector/quarantine/reach contracts | 45 passed, no skips, exit 0 | Existing contracts; explicit selected-file probe independently executes the same 10 tests on each of three shards. |
| Registry/launcher/OpenCap API | 50 passed, exit 0 | Path/schema/contracts; cannot qualify an unmounted React journey. |
| UI type-check + six Vitest files | type-check exit 0; 61 tests pass | Mounted analysis hooks/routes/component behavior; no browser/native-render acceptance claimed. |
| Motion ingestion retirement/skeleton | 14 passed, exit 0 | Intentional retired backends fail closed. |
| API async/isolation/live capability | 18 passed, exit 0 | Existing concurrency/capability tests; initial simultaneous-admission probe does not prove native overlap because a second busy check exists. |
| Anthropometry/converter/C3D/Simscape regression subset | 77 passed, 1 deselected, exit 0 | Historical fixes are real on covered cases; new noncommuting Euler/inertial-frame cases still fail in direct probes. No native MATLAB or Drake receipt. |
| Impact/Bunker capability/regime/handoff/putting subset | 114 passed, 1 skipped, exit 0 | Pure numerical/capability contracts; skipped strict Rust handoff is unverified. |
| Shared putting / REST flight / tangential impact | 62 passed, exit 0 | Existing structural/provider cases; new adapter sign/rolling-law probes reveal missing assertions. |
| Fresh main ASGI + tiny native service probes | Both exit 0 | Actual structural startup/health and service computation; no authenticated HTTP simulation or heavy solve claim. |

The primary reviewer independently reran native recorder/contact, terrain and Astra witness scripts, all exit 0 with the same observations. Test-passing and bug-reproducing probes coexist because they cover different assertions; no tests were weakened or production files edited.

## Publication and Preservation Checkpoint

Only the five requested Markdown files are committed on `docs/upstreamdrift-master-audit-2026-12`; the user explicitly authorized the configured GitHub account for this documentation-only push after the fleet-bot identity mismatch was reported. No hooks were bypassed. The branch was published and updated incrementally. The intermediate review title check found one capitalization issue; it was corrected in the next commit and the five-file title check passed. Whole-tree baseline Ruff failures and missing pre_pr remain recorded above rather than represented as successful checks.

The original selected tests rewrote `fto_26_demo_still.png`; that test output was restored before the first checkpoint. Subsequent review probes used temporary outputs, and final comparison is restricted to the five dossiers. Address validation confirms explicit file-and-line locators resolve at the pinned source; it does not by itself prove the associated scientific claim.

Read-only historical issue confirmation: `gh api repos/D-sorganization/UpstreamDrift/issues/15010 --jq '{number,state,title,updated_at,closed_at}'` exited 0 and confirms state closed, closed_at 2026-11-18T19:59:08Z. Its closure does not override the separately reproduced active putting-adapter discrepancy.
