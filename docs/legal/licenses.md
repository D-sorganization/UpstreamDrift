# Third-Party License Ledger

Issue: [#6781](https://github.com/D-sorganization/UpstreamDrift/issues/6781)

This ledger is the commercialization gate for direct runtime and optional
dependencies declared in `pyproject.toml`. The "Version basis" column records
the declared constraint because the repo currently uses range constraints for
most dependencies rather than one fully pinned application lock. Re-run
`python scripts/legal/check_license_ledger.py` after dependency changes.

Status meanings:

- Commercial-OK: permissive or normally commercial-compatible license.
- Needs review: verify current package metadata, bundled assets, model weights,
  or platform terms before commercial distribution.
- Non-commercial: do not ship in the commercial default path.
- Opt-in: available only when a user deliberately enables that integration.

## Commercial Motion-Capture Path

MediaPipe is the default commercial-clear markerless detector path for local
video ingestion. OpenPose remains an optional external integration because its
upstream project has historically carried non-commercial/research-use terms and
separate model/distribution requirements. Any new ingestion adapter should
default to MediaPipe or another permissively licensed detector and document the
model/backbone license separately.

## Direct Dependency Ledger

| Package                  | Scope                            | Version basis                    | License                                | Status                 | Notes                                                                              |
| ------------------------ | -------------------------------- | -------------------------------- | -------------------------------------- | ---------------------- | ---------------------------------------------------------------------------------- |
| `ai-backend`             | rust                             | `>=0.1.0`                        | MIT                                    | Commercial-OK          | Rust workspace wheel (`rust_core/ai_backend`); Cargo workspace license MIT.        |
| `alembic`                | dev                              | `>=1.13.0`                       | MIT                                    | Commercial-OK          | Migration tooling.                                                                 |
| `anyio`                  | dev                              | `>=4.0.0`                        | MIT                                    | Commercial-OK          | Async test dependency.                                                             |
| `av`                     | historical-capture               | `>=14.0.0`                       | BSD-3-Clause                           | Commercial-OK          | PyAV video decoding; ffmpeg binary terms depend on the installed build.            |
| `bcrypt`                 | dev                              | `>=4.1.0`                        | Apache-2.0                             | Commercial-OK          | Auth/security tests.                                                               |
| `bioptim`                | bioptim                          | git `fdafe4d9`                   | MIT                                    | Commercial-OK          | Opt-in optimal-control layer pinned to an upstream SHA; conda-forge only (ADR-0050). Pulls `casadi` (LGPL-3.0, ledgered separately). |
| `bokeh`                  | core                             | `>=3.8.2`                        | BSD-3-Clause                           | Commercial-OK          | Visualization runtime.                                                             |
| `build`                  | dev                              | unpinned                         | MIT                                    | Commercial-OK          | Packaging helper.                                                                  |
| `casadi`                 | optimal-control                  | `>=3.6.0,<4.0.0`                 | LGPL-3.0                               | Commercial-OK          | Opt-in solver backend; dynamically linked Python wheel, never vendored.            |
| `certifi`                | core                             | `>=2026.10.19`                   | MPL-2.0                                | Commercial-OK          | Direct security floor for transitive TLS trust bundles.                            |
| `clarabel`               | loop-nullspace, dev              | `>=0.11`                         | Apache-2.0                             | Commercial-OK          | Convex second-order-cone solver backend (NSX-20).                                  |
| `click`                  | core                             | `>=8.3.3`                        | BSD-3-Clause                           | Commercial-OK          | Direct security floor for transitive CLI use.                                      |
| `cryptography`           | dev                              | `>=46.0.7`                       | Apache-2.0 OR BSD-3-Clause             | Commercial-OK          | Security tests.                                                                    |
| `crocoddyl`              | crocoddyl                        | `>=2.0.0,<4.0.0`                 | BSD-3-Clause                           | Commercial-OK          | Opt-in DDP backend; subprocess-probed, conda-forge preferred (mixed-wheel hazard). |
| `defusedxml`             | urdf, dev                        | `>=0.7.0`                        | Python-2.0                             | Commercial-OK          | XML hardening.                                                                     |
| `dnspython`              | core                             | `>=2.9.2`                        | ISC                                    | Commercial-OK          | Transitive via email-validator; direct security floor (CVE-2026-128089).           |
| `drake`                  | drake                            | `>=1.22.0,<2.0.0`                | BSD-3-Clause                           | Commercial-OK          | Optional engine; verify bundled solver terms on upgrade.                           |
| `email-validator`        | dev                              | `>=2.0.0`                        | Unlicense                              | Commercial-OK          | Pydantic email validation.                                                         |
| `ezc3d`                  | c3d, dev                         | `>=1.5.0,<2.0.0`                 | MIT                                    | Commercial-OK          | Runtime C3D reader/writer (canonical parser + only writer); also dev tests.        |
| `fastapi`                | core                             | `>=0.126.0`                      | MIT                                    | Commercial-OK          | API framework.                                                                     |
| `flask`                  | core                             | `>=3.1.3`                        | BSD-3-Clause                           | Commercial-OK          | Runtime security floor dependency.                                                 |
| `gymnasium`              | biomechanics, experimental, rl   | `>=0.29.0`                       | MIT                                    | Commercial-OK          | RL/biomechanics environment API.                                                   |
| `h5py`                   | core                             | `>=3.0.0`                        | BSD-3-Clause                           | Commercial-OK          | HDF5 IO.                                                                           |
| `highspy`                | loop-nullspace, dev              | `>=1.15`                         | MIT                                    | Commercial-OK          | HiGHS LP solver with basis reuse (NSX-20).                                          |
| `httpx`                  | core                             | `>=0.27.0`                       | BSD-3-Clause                           | Commercial-OK          | HTTP client.                                                                       |
| `hypothesis`             | dev                              | `>=6.0.0`                        | MPL-2.0                                | Commercial-OK          | Test-only property testing; keep out of distributed runtime unless reviewed.       |
| `imageio`                | pose                             | `>=2.31.0`                       | BSD-2-Clause                           | Commercial-OK          | Video/image IO; ffmpeg binary terms depend on installed build.                     |
| `jinja2`                 | core                             | `>=3.1.0`                        | BSD-3-Clause                           | Commercial-OK          | Template rendering.                                                                |
| `jax`                    | mjx                              | `>=0.4.30`                       | Apache-2.0                             | Commercial-OK          | Optional MJX autodiff/runtime dependency.                                          |
| `jaxlib`                 | mjx                              | `>=0.4.30`                       | Apache-2.0                             | Commercial-OK          | Optional MJX XLA runtime dependency; verify accelerator deployment terms.          |
| `jaxsim`                 | jaxsim                           | `==0.9.0`                        | BSD-3-Clause                           | Commercial-OK          | Optional engine.                                                                   |
| `jsonschema`             | dev                              | `>=4.23.0`                       | MIT                                    | Commercial-OK          | Companion/model-pack contract validation in tests.                                 |
| `lxml`                   | dev                              | `>=5.0.0`                        | BSD-3-Clause                           | Commercial-OK          | URDF schema validation tests.                                                      |
| `mako`                   | core                             | `>=1.4.2`                        | MIT                                    | Commercial-OK          | Alembic migration template renderer with an explicit security floor.               |
| `matplotlib`             | dev, gui-tools, body-part-viz-gl | `>=3.10.8`                       | PSF-based                              | Commercial-OK          | Plotting/test dependency.                                                          |
| `mcp`                    | sim-mcp                          | `>=1.2,<2`                       | MIT                                    | Commercial-OK          | Stdio MCP SDK for `ud-sim-mcp` (Agent API epic).                                   |
| `mediapipe`              | pose                             | `>=0.10.33`                      | Apache-2.0                             | Commercial-OK          | Default markerless pose detector path.                                             |
| `meshcat`                | pinocchio                        | `>=0.3.0,<1.0.0`                 | MIT                                    | Commercial-OK          | Optional Pinocchio visualization.                                                  |
| `mujoco`                 | core                             | `>=3.6.0,<4.0.0`                 | Apache-2.0                             | Commercial-OK          | Default physics engine.                                                            |
| `mujoco-mjx`             | mjx                              | `>=3.6.0`                        | Apache-2.0                             | Commercial-OK          | Optional differentiable MuJoCo backend.                                            |
| `mujoco-warp`            | warp                             | `>=0.1.0`                        | Apache-2.0                             | Commercial-OK          | Optional GPU backend; verify NVIDIA Warp transitive terms.                         |
| `mypy`                   | dev                              | `>=1.20.1`                       | MIT                                    | Commercial-OK          | Type checker.                                                                      |
| `myosuite`               | biomechanics, experimental       | `>=2.0.0`                        | Apache-2.0                             | Commercial-OK          | Optional biomechanics engine; verify bundled model asset terms.                    |
| `nimblephysics`          | nimble-oracle                    | `==0.10.52.2`                    | MIT                                    | Commercial-OK, Opt-in  | Offline gradient oracle only; uneven wheel coverage, not a runtime engine.         |
| `numba`                  | shot-pattern-acceleration        | `>=0.68,<0.69`                   | BSD-2-Clause                           | Commercial-OK          | Optional JIT for the profiled contact loop; Python reference stays available.      |
| `numpy`                  | core                             | `>=2.0.0`                        | BSD-3-Clause                           | Commercial-OK          | Numerical core.                                                                    |
| `onnxruntime`            | pose-onnx                        | `>=1.16.0`                       | MIT                                    | Commercial-OK          | Opt-in RTMPose ONNX runtime; imported lazily by the session factory.               |
| `opencv-python`          | analysis, pose                   | `>=4.8.0`                        | Apache-2.0                             | Commercial-OK          | Analysis/pose extra; codec patents may apply to deployments.                       |
| `opencv-python-headless` | dev                              | `>=4.13.0.92`                    | Apache-2.0                             | Commercial-OK          | Test video dependency; codec patents may apply to deployments.                     |
| `openpose`               | external tool                    | not packaged in `pyproject.toml` | Non-commercial/research-use risk       | Non-commercial, Opt-in | Do not make this the default commercial ingestion path.                            |
| `openpyxl`               | gui-tools                        | `>=3.1.0`                        | MIT                                    | Commercial-OK          | XLSX support.                                                                      |
| `opensim`                | biomechanics, experimental       | `>=4.4.0,<5.0.0`                 | Apache-2.0                             | Commercial-OK          | Optional biomechanics engine.                                                      |
| `packaging`              | bioptim                          | `>=23.0`                         | Apache-2.0 OR BSD-2-Clause              | Commercial-OK          | Version/specifier helpers for the bioptim layer.                                    |
| `pandas`                 | data, dev, gui-tools             | `>=2.0.0`                        | BSD-3-Clause                           | Commercial-OK          | Dataframe IO/analysis.                                                             |
| `pandera`                | data                             | `>=0.20.0`                       | MIT                                    | Commercial-OK          | Data schema validation.                                                            |
| `pillow`                 | core                             | `>=13.0.0`                       | HPND                                   | Commercial-OK          | Image runtime security floor.                                                      |
| `pikepdf`                | publication                      | `>=10.0.0`                       | MPL-2.0                                | Commercial-OK          | Release-only PDF linearization; not imported by the application runtime.           |
| `pin`                    | pinocchio                        | `>=2.6.0,<5.0.0`                 | BSD-2-Clause                           | Commercial-OK          | Pinocchio PyPI package.                                                            |
| `pin-pink`               | pinocchio                        | `>=1.0.0,<4.0.0`                 | Apache-2.0                             | Commercial-OK          | Task-based differential IK; guarded imports, diff_ik fallback when absent.         |
| `platformdirs`           | core                             | `>=4.2.0`                        | MIT                                    | Commercial-OK          | Config/data directory resolution.                                                  |
| `pydantic`               | core                             | `>=2.5.0`                        | MIT                                    | Commercial-OK          | Data validation.                                                                   |
| `pydantic-settings`      | core                             | `>=2.0.0`                        | MIT                                    | Commercial-OK          | Settings management.                                                               |
| `pyarrow`                | data, dev                        | `>=14.0.0`                       | Apache-2.0                             | Commercial-OK          | Parquet IO.                                                                        |
| `pychrono`               | chrono                           | `>=8.0,<10.0`                    | BSD-3-Clause                           | Commercial-OK          | Optional Project Chrono bindings.                                                  |
| `pyjwt`                  | core                             | `>=2.13.0`                       | MIT                                    | Commercial-OK          | JWT auth runtime dependency with an explicit security floor.                       |
| `pyopengl`               | body-part-viz-gl                 | `>=3.1`                          | BSD-3-Clause                           | Commercial-OK          | Optional GL renderer.                                                              |
| `pypdf`                  | shot-pattern-report              | `>=6,<7`                         | BSD-3-Clause                           | Commercial-OK          | PDF output for the shot-pattern report extra.                                       |
| `pyproj`                 | core, sg-optimizer               | `>=3.6.0`                        | MIT                                    | Commercial-OK          | Projection support.                                                                |
| `pyqt6`                  | gui-test, gui-tools              | `>=6.5.0`                        | GPL-3.0 OR commercial Qt/PyQt license  | Needs review           | Commercial distribution requires an appropriate Qt/PyQt license strategy.          |
| `pyqtgraph`              | body-part-viz-gl                 | `>=0.13`                         | MIT                                    | Commercial-OK          | Optional GL plotting.                                                              |
| `pytest`                 | dev                              | `>=9.0.3`                        | MIT                                    | Commercial-OK          | Test runner.                                                                       |
| `pytest-anyio`           | dev                              | `>=0.0.0`                        | MIT                                    | Commercial-OK          | Async test plugin.                                                                 |
| `pytest-asyncio`         | dev                              | `>=1.3.0`                        | Apache-2.0                             | Commercial-OK          | Async test plugin.                                                                 |
| `pytest-benchmark`       | dev                              | `>=4.0.0`                        | BSD-2-Clause                           | Commercial-OK          | Benchmark tests.                                                                   |
| `pytest-cov`             | dev                              | `>=4.0.0`                        | MIT                                    | Commercial-OK          | Coverage plugin.                                                                   |
| `pytest-mock`            | dev                              | `>=3.0.0`                        | MIT                                    | Commercial-OK          | Mocking plugin.                                                                    |
| `pytest-qt`              | gui-test                         | `>=4.2.0`                        | MIT                                    | Commercial-OK          | GUI test plugin.                                                                   |
| `pytest-timeout`         | dev                              | `>=2.0.0`                        | MIT                                    | Commercial-OK          | Test timeout plugin.                                                               |
| `pytest-xdist`           | dev                              | `>=3.0.0`                        | MIT                                    | Commercial-OK          | Parallel tests.                                                                    |
| `python-dotenv`          | core                             | `>=1.2.2`                        | BSD-3-Clause                           | Commercial-OK          | Environment config loading.                                                        |
| `python-multipart`       | core                             | `>=0.0.27`                       | Apache-2.0                             | Commercial-OK          | API multipart parsing.                                                             |
| `python-socketio`        | force-plate-live                 | `>=5`                            | MIT                                    | Commercial-OK          | Opt-in live open-fp Socket.IO client (OF-09); lazy import, receive-only.           |
| `pymupdf`                | publication                      | `>=1.26.0`                       | AGPL-3.0 OR Artifex commercial license | Needs review           | Release-only PDF tooling; do not bundle without a separate license review.         |
| `pyvista`                | viz3d                            | `>=0.44`                         | MIT                                    | Commercial-OK          | Opt-in VTK viewport renderer; imported lazily with an install hint.                |
| `pywinpty`               | gui-tools                        | `>=2.0`                          | MIT                                    | Commercial-OK          | Windows PTY support.                                                               |
| `pyyaml`                 | urdf, dev                        | `>=6.0.3`                        | MIT                                    | Commercial-OK          | YAML parsing.                                                                      |
| `reportlab`              | shot-pattern-report              | `>=4,<6`                         | BSD-3-Clause                           | Commercial-OK          | PDF renderer for the shot-pattern report extra.                                     |
| `requests`               | core                             | `>=2.33.0`                       | Apache-2.0                             | Commercial-OK          | HTTP client.                                                                       |
| `rerun-sdk`              | visualization                    | `>=0.15.0,<1.0.0`                | MIT OR Apache-2.0                      | Commercial-OK          | Opt-in recorded 3D diagnostics (ADR-0027 follow-up).                               |
| `robot-descriptions`     | urdf                             | `>=1.12.0`                       | BSD-3-Clause                           | Commercial-OK          | URDF descriptions; verify individual robot asset licenses before bundling.         |
| `ruff`                   | dev                              | `>=0.15.10`                      | MIT                                    | Commercial-OK          | Lint/format.                                                                       |
| `scikit-learn`           | analysis                         | `>=1.3.0`                        | BSD-3-Clause                           | Commercial-OK          | Analysis extra.                                                                    |
| `scipy`                  | core                             | `>=1.13.1`                       | BSD-3-Clause                           | Commercial-OK          | Scientific core.                                                                   |
| `scipy-stubs`            | dev                              | `>=1.13.0`                       | BSD-3-Clause                           | Commercial-OK          | Type stubs.                                                                        |
| `simpleeval`             | core                             | `>=1.0.0`                        | MIT                                    | Commercial-OK          | Safe expression evaluation.                                                        |
| `slowapi`                | core                             | `>=0.1.9`                        | MIT                                    | Commercial-OK          | API rate limiting.                                                                 |
| `sqlalchemy`             | dev                              | `>=2.0.0`                        | MIT                                    | Commercial-OK          | Auth/security tests.                                                               |
| `stable-baselines3`      | rl                               | `>=2.0.0`                        | MIT                                    | Commercial-OK          | RL optional extra.                                                                 |
| `starlette`              | core                             | `>=1.0.1`                        | BSD-3-Clause                           | Commercial-OK          | FastAPI ASGI runtime with an explicit security floor.                              |
| `structlog`              | core                             | `>=24.1.0`                       | Apache-2.0 OR MIT                      | Commercial-OK          | Structured logging.                                                                |
| `sympy`                  | dev                              | `>=1.12`                         | BSD-3-Clause                           | Commercial-OK          | Symbolic math tests/tools.                                                         |
| `tomli`                  | dev                              | `>=2.0.0`                        | MIT                                    | Commercial-OK          | Python <3.11 TOML parser.                                                          |
| `tornado`                | core                             | `>=6.6`                          | Apache-2.0                             | Commercial-OK          | Direct security floor for Bokeh's asynchronous runtime.                            |
| `torch`                  | torch                            | `>=2.0.0`                        | BSD-3-Clause                           | Commercial-OK          | Optional ML dependency; model weights need separate review.                        |
| `trimesh`                | urdf                             | `>=4.11.5`                       | MIT                                    | Commercial-OK          | Mesh processing.                                                                   |
| `types-pyyaml`           | dev                              | `>=6.0`                          | Apache-2.0                             | Commercial-OK          | Type stubs.                                                                        |
| `upstream-drift`         | meta extra                       | self-referential extras          | MIT                                    | Commercial-OK          | Extras composition row.                                                            |
| `upstream-mesh`          | rust                             | `>=0.1.0`                        | MIT                                    | Commercial-OK          | Rust workspace wheel; Cargo workspace license MIT.                                 |
| `upstream-mocap-io`      | rust, mocap-io                   | `>=0.1.0`                        | Needs source verification              | Needs review           | Internal/adjacent package; verify package metadata before release.                 |
| `upstream-mocap-preproc` | rust, mocap-preproc              | `>=0.1.0`                        | Needs source verification              | Needs review           | Internal/adjacent package; verify package metadata before release.                 |
| `upstream-motion-matching` | rust                           | `>=0.1.0`                        | MIT                                    | Commercial-OK          | Rust workspace wheel; Cargo workspace license MIT.                                 |
| `upstream-muscle`        | rust                             | `>=0.1.0`                        | MIT                                    | Commercial-OK          | Rust workspace wheel; Cargo workspace license MIT.                                 |
| `upstream-physics`       | rust                             | `>=0.1.0`                        | Needs source verification              | Needs review           | Internal/adjacent package; verify package metadata before release.                 |
| `upstream-pinocchio-id`  | rust                             | `>=0.1.0`                        | MIT                                    | Commercial-OK          | Rust workspace wheel; Cargo workspace license MIT.                                 |
| `upstream-realtime`      | rust                             | `>=0.1.0`                        | MIT                                    | Commercial-OK          | Rust workspace wheel; Cargo workspace license MIT.                                 |
| `upstream-urdf`          | rust                             | `>=0.1.0`                        | MIT                                    | Commercial-OK          | Rust workspace wheel; Cargo workspace license MIT.                                 |
| `urllib3`                | core                             | `>=2.8.0`                        | MIT                                    | Commercial-OK          | HTTP transport security floor for requests.                                        |
| `uvicorn`                | core                             | `>=0.30.0`                       | BSD-3-Clause                           | Commercial-OK          | ASGI server.                                                                       |
| `websockets`             | realtime                         | `>=12.0,<18.0`                   | BSD-3-Clause                           | Commercial-OK          | Opt-in Python realtime subscriber client; lazy import in ws_pubsub.                |
| `warp-lang`              | warp                             | `>=1.3.0`                        | Apache-2.0                             | Commercial-OK          | Optional NVIDIA Warp dependency.                                                   |

## Dataset Content Holds

Package payloads held pending license disposition are excluded from wheels
and sdists by `[tool.hatch.build] exclude` in `pyproject.toml`, and
`scripts/legal/check_package_legal_content.py` fails a release artifact that
still carries them. The files remain in git history until the owner rules on
their disposition.

- **MultiSenseGolf** (`multisense_golf_raw`): hold cleared 2026-12-11. The
  Harvard Dataverse API
  (`/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/LCCLLW`) reports
  the dataset license as CC0 1.0 (SPDX `CC0-1.0`) for all 34 files, with no
  per-file license overrides and no terms of use. The shot-outcome adapter
  declares the same license.
- **NYCU GolfPose** (`golfpose_nycu_local`): held. The dataset is
  permission-only, so it is not redistributed without written permission.
- **Pinocchio club-swing dataset**
  (`src/engines/physics_engines/pinocchio/data/club_swing_dataset/`): 16
  unattributed `.mat` files and 2 `.MATLABDriveTag` files moved to the
  private `UD_Capture_Data_Private` repository under #16532 (panel
  `th_5bd525af6bbb`), with a SHA-256 provenance manifest there. They are no
  longer tracked on public `main` (history was not rewritten), stay excluded
  from distribution artifacts, and are gitignored against re-adding. No
  `.xlsx`/`.xls` workbook was tracked under that directory at the move; the
  source workbooks already live in the private repository. The exact held
  inventory is pinned in `HELD_CONTENT_INVENTORY`
  (`src/shared/python/dataset_tools/registry.py`) and checked by
  `tests/shared/test_held_content_inventory_16527.py`; that prefix is pinned
  empty after the move, so a re-added payload fails until this ledger and the
  inventory are updated together. Tests that need a club-swing `.mat` pair
  use the synthetic MIT-licensed fixture in
  `tests/fixtures/club_swing_synthetic/` instead (#16772); its
  `PROVENANCE.md` records the source, licence, generation script and seed.

## Follow-Up Review Items

- Replace range-based "Version basis" entries with exact versions from the
  production lock once a release lock is designated.
- Verify PyQt6 commercial packaging before distributing GUI bundles.
- Verify robot/model/dataset asset licenses independently from package code
  licenses before bundling sample assets.
- Keep OpenPose external, opt-in, and non-commercial unless legal review
  approves a specific distribution path.
