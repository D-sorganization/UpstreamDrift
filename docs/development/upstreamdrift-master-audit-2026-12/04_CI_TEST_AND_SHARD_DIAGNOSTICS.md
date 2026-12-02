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
