<p align="center">
  <img src="assets/branding/logo.png" alt="UpstreamDrift" width="180"/>
</p>

<h1 align="center">UpstreamDrift</h1>

<p align="center">
  Biomechanical golf swing analysis across multiple physics engines,
  from two-degree-of-freedom pendulums to muscle-driven musculoskeletal models.
</p>

<p align="center">
  <a href="https://github.com/D-sorganization/UpstreamDrift/actions/workflows/ci-standard.yml"><img src="https://github.com/D-sorganization/UpstreamDrift/actions/workflows/ci-standard.yml/badge.svg" alt="CI Standard"></a>
  <a href="https://github.com/D-sorganization/UpstreamDrift/releases"><img src="https://img.shields.io/github/v/release/D-sorganization/UpstreamDrift?include_prereleases" alt="Latest release"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg" alt="Python 3.11 and 3.12"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
</p>

---

UpstreamDrift is a simulation and analysis platform for the golf swing. It runs
the same model definitions through several physics engines, so a result can be
checked against an independent implementation rather than taken on trust. It
covers forward and inverse dynamics, inverse kinematics, trajectory
optimization, motion-capture retargeting, and cross-engine comparison, with a
web interface and a desktop application over the top.

<p align="center">
  <img src="evidence/matched/driver_full_mujoco_replay/kinematic-playback.gif" alt="MuJoCo kinematic playback of the full-body driver swing" width="480"/>
</p>

<p align="center">
  MuJoCo kinematic playback of the full-body driver swing — IK playback only;
  see the <a href="evidence/matched/driver_full_mujoco_replay/README.md">evidence receipt</a>.
  Reproduce showcase clips with
  <a href="scripts/render_forces_showcase.py"><code>scripts/render_forces_showcase.py</code></a>.
</p>

- **Audience**: biomechanics researchers, robotics engineers, and golf
  instruction technologists.
- **Platform**: Windows, macOS, and Linux. Python 3.11 or 3.12.
- **Status**: actively developed. MuJoCo is the supported engine; other engines
  carry the support levels stated in [Engine Support](#engine-support).

- **Cross-engine verification:** Compare MuJoCo, Drake, Pinocchio, OpenSim, and MyoSuite results on shared model definitions.
- **Dynamics & kinematics:** Run forward/inverse dynamics, inverse kinematics, and trajectory optimization.
- **Motion-capture retargeting:** Replay and analyze swing captures against biomechanical golfer models.
- **Interactive & batch workflows:** Explore models in the desktop app or web UI and export native comparison clips.
- **Automated validation:** Reproducible physics and unit test suites across Windows, macOS, and Linux.

## Contents

| Section                                       | Purpose                                  |
| --------------------------------------------- | ---------------------------------------- |
| [Start Here](#start-here)                     | Choose a path for your first hour        |
| [Capabilities](#capabilities)                 | What the platform can do                 |
| [Installation](#installation)                 | Get a working environment                |
| [Running the Platform](#running-the-platform) | Entry points and what each one opens     |
| [Engine Support](#engine-support)             | Which engines are validated, and how far |
| [Documentation](#documentation)               | Guides, API reference, and architecture  |
| [Repository Layout](#repository-layout)       | Where things live                        |
| [Contributing](#contributing)                 | Development workflow                     |
| [Citation](#citation)                         | How to cite this work                    |

## Start Here

Pick the entry point that matches what you want to do.

| If you want to                           | Read                                                                            |
| ---------------------------------------- | ------------------------------------------------------------------------------- |
| See one reproducible result end to end   | [Guided walkthrough](docs/portfolio/golf_modeling_demo.md)                      |
| Install and launch the platform          | [Installation](#installation), below                                            |
| Understand the whole system              | [Project map](docs/architecture/PROJECT_MAP.md)                                 |
| Choose a physics engine for your problem | [Engine selection guide](docs/engines/engine_selection_guide.md)                |
| Go from video to tracked motion          | [Motion pipeline guide](docs/motion_pipeline/README.md)                         |
| Build a humanoid model                   | [Character builder quickstart](docs/user_guide/character_builder_quickstart.md) |
| Add support for a new engine             | [Adapter authoring guide](docs/adapters/authoring_guide.md)                     |
| Browse everything                        | [Documentation hub](docs/README.md)                                             |

## Capabilities

### Modeling

- Models spanning 2 to 28 degrees of freedom, including flexible-shaft
  formulations, up to musculoskeletal models with several hundred muscle
  actuators.
- Parametric humanoid generation with anthropometric scaling and URDF export.
- MATLAB Simscape Multibody models, maintained as research references rather
  than production artifacts.

### Analysis

- **Inverse kinematics** with nullspace optimization for redundant chains.
- **Inverse dynamics** with full torque computation and force decomposition.
- **Kinematic force analysis** separating Coriolis, centrifugal, and
  gravitational contributions.
- **Trajectory optimization** for comparing candidate swing objectives across
  speed, accuracy, and efficiency.
- **Cross-engine validation** running one model definition through several
  engines and reporting the deviation.

### Biomechanics

<p align="center">
  <img src="assets/readme/forces_torques_split_pane.gif" alt="Forces and torques 60/40 split-pane: swing playback beside the showcase impact frame with ground-reaction and club-force tiles" width="720"/>
</p>

Forces and torques, 60/40 split-pane: the swing tracking playback (left
60%) beside the GCV-19 showcase impact frame, whose tiles carry the
ground-reaction and club-force overlays (right 40%); see
[gcv19 showcase frames](docs/development/evidence/gcv19_showcase_frames.md).
Regenerate the panel with
`python -m scripts.build_readme_showcase_assets` from the committed
evidence; the source clips come from
[render_forces_showcase.py](scripts/render_forces_showcase.py). This is
presentation evidence only, not physical acceptance of the replay.

### Control and Robotics

Impedance, admittance, hybrid force-position, and operational-space control;
parallel-mechanism analysis of the two-handed grip; manipulability and
singularity characterization; task-space control with redundancy resolution.

### Motion Capture

Load and retarget motion data in CSV, JSON, and C3D formats. Markerless tracking
runs through OpenPose or MediaPipe. See the
[motion pipeline guide](docs/motion_pipeline/README.md) for the video-to-motion
workflow.

### Visualization and Export

Real-time three-dimensional rendering with multiple camera views and
force-torque vector overlays; more than ten plot types including energy
breakdowns, phase diagrams, and three-dimensional trajectories; CSV and JSON
export for external analysis.

## Installation

### Prerequisites

- **Python 3.11 or 3.12** with `venv` support (`python3 -m venv`; on Debian/Ubuntu
  install the `python3-venv` or `python3.X-venv` package if `ensurepip` is
  missing).
- **Git.** The shared Tools layer (`theme`, `sidekick`, `chat`, `utils`, ...) is
  a pinned submodule at `vendor/ud-tools`; the platform will not import without
  it. The repository does not use Git LFS.
- **Rust** (`rustup` / Cargo), pinned by [`rust-toolchain.toml`](rust-toolchain.toml),
  only when building `rust_core/` or WASM targets.
- **Node.js** (20+) and npm, only when developing the Vite + Tauri surface under
  `ui/` (see [CONTRIBUTING.md](CONTRIBUTING.md)).
- **Windows:** MSVC Build Tools or the Visual C++ Redistributable for native
  wheels (MuJoCo, PyQt6); see
  [installation troubleshooting](docs/troubleshooting/installation.md).
- **Linux:** OpenGL/OSMesa and GLFW packages for headless MuJoCo; Qt/X11
  libraries for the PyQt6 desktop tiles — listed in
  [installation troubleshooting](docs/troubleshooting/installation.md).
- **MATLAB R2023a or later** with Simulink and Simscape Multibody, only for the
  MATLAB Simscape models.

The supported combinations of Python version, operating system, engine tier, and
hardware are recorded in the
[production readiness matrix](docs/operations/production-readiness.md).

### Install

Create and activate a virtual environment before installing into the checkout.
A tagged release also publishes `install.sh` with `install.sh.sha256`. Verify
that checksum before running the script. The commands are in
[Checksum-Verified Tagged Release](docs/user_guide/installation.md#checksum-verified-tagged-release).

**Linux and macOS (bash):**

```bash
git clone https://github.com/D-sorganization/UpstreamDrift.git
cd UpstreamDrift
git submodule update --init --recursive vendor/ud-tools

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e ".[dev]"

# Optional: PyQt6 desktop tiles (model explorer, video analyzer, ...)
# pip install -e ".[dev,gui-tools]"

python scripts/ci/verify_installation.py
```

**Windows (PowerShell):**

```powershell
git clone https://github.com/D-sorganization/UpstreamDrift.git
cd UpstreamDrift
git submodule update --init --recursive vendor/ud-tools

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -e ".[dev]"

python scripts/ci/verify_installation.py
```

Only the `vendor/ud-tools` submodule is required up front. The three model
submodules below are optional and only needed for experimental OpenSim/MyoSuite
work:

```bash
git submodule update --init shared/models/opensim/opensim-models
git submodule update --init shared/models/myosuite/myo_sim
git submodule update --init src/shared/tools/human-gazebo
```

### Smaller Clone (Blobless)

The repository history contains many older versions of the bundled model and
asset files, so a full clone transfers a large pack. A blobless partial clone
transfers commits and trees up front and fetches file contents on demand:

```bash
git clone --filter=blob:none https://github.com/D-sorganization/UpstreamDrift.git
cd UpstreamDrift
git submodule update --init --recursive vendor/ud-tools
```

A blobless clone does not change the working tree. Checking out a branch still
downloads the contents of the files at that commit, so the saving is in the
history transfer, not in the size of the checked-out files. Older file contents
are fetched when a command needs them, for example `git log -p`, `git blame`,
or `git checkout <old-commit>`, and that step requires network access.

This is a documented workaround only. The repository history is not rewritten,
and the model files remain committed in place.

`pyproject.toml` is the canonical dependency source. A Conda wrapper is
generated from it:

```bash
conda env create -f environment.yml
conda activate upstream-drift
```

Edit dependencies in `pyproject.toml` and run `make sync-deps` to regenerate
`environment.yml`.

For interface development without the physics engines (with `.venv` activated):

```bash
pip install -e .
export GOLF_USE_MOCK_ENGINE=1          # Linux/macOS bash
```

```powershell
pip install -e .
$env:GOLF_USE_MOCK_ENGINE = "1"        # Windows PowerShell
```

If installation fails, see
[installation troubleshooting](docs/troubleshooting/installation.md).

### Rust Kernels

The Rust build works from a clean clone. The shared `tools-core` crate is
fetched from a pinned `D-sorganization/Tools` revision, so no sibling checkout is
required. Reuse the `.venv` from [Install](#install) above:

```bash
cargo build

source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip maturin

cd rust_core/upstream-physics
python -m maturin develop --features python
python -c "import upstream_physics; print(upstream_physics.IntegratorConfig())"
```

To develop against a local `Tools` checkout instead of the pinned revision, run
`scripts/setup_tools_workspace.sh` on Linux or macOS (there is no PowerShell
counterpart; wire the sibling checkout manually on Windows).

## Running the Platform

```bash
python launch_upstream_drift.py
```

This starts the local API server on port 8000 and opens the web interface in
your browser.

**Headless smoke test** (no browser; requires `pip install -e ".[dev]"`):

```bash
ud-sim run tests/fixtures/sim_run/smoke_case.json --format summary
# equivalent: python -m src.sim_run.cli run tests/fixtures/sim_run/smoke_case.json
```

Valid values for `launch_upstream_drift.py --engine` and `upstream-drift --engine`
(after install):

`mujoco`, `drake`, `pinocchio`, `jaxsim`, `opensim`, `myosim`, `matlab_2d`,
`matlab_3d`, `pendulum`, `golf_swing_pendulum`, `putting_green`

The other entry points:

| Command                                           | Opens                                                       |
| ------------------------------------------------- | ----------------------------------------------------------- |
| `python launch_upstream_drift.py`                 | Web interface (recommended default entry point)             |
| `python launch_upstream_drift.py --classic`       | PyQt6 desktop application (canonical reference model)       |
| `python launch_upstream_drift.py --api-only`      | API server with no interface                                |
| `python launch_upstream_drift.py --engine <name>` | A single engine directly                                    |
| `python -m src.tools.pose_studio`                 | Pose Studio, standalone                                     |
| `sidekick`                                        | Standalone Sidekick assistant (`sidekick.__main__:main`)    |
| `ud-sim`                                          | Headless simulation batch runner (`src.sim_run.cli:main`)   |
| `ud-sim-mcp`                                      | Stdio MCP server for `sim_run` (`src.sim_run.mcp:main`)     |
| `python -m src.shared.python.feature_registry`    | Feature capability & dependency probe (`--json`, `--check`) |

`upstream-drift` is installed as a console script and accepts the same
arguments as `launch_upstream_drift.py`, including `--port <int>` (default
`8000`), `--no-browser` (skip opening a browser tab), and `--install-shortcuts`
(create desktop application shortcuts). The PyQt6 desktop application serves as
the canonical feature-parity reference model against which web capabilities are
tracked (see
[`docs/development/feature_parity_matrix.md`](docs/development/feature_parity_matrix.md)).
The desktop application remains supported for users who prefer a native window.

`launch_golf_suite.py` is a deprecated compatibility shim retained for existing
scripts. New work should use `launch_upstream_drift.py`.

Development tasks run through the Makefile:

```bash
make help      # List available targets
make check     # Run linters and tests
make format    # Apply Ruff formatting
```

Run the default CI-aligned pytest slice directly:

```bash
python3 -m pytest -m "not slow and not live_simulation" -n auto --timeout=60
```

## Engine Support

Support level determines what is validated in continuous integration, not what
is implemented. Engines outside the supported tier work, but regressions in them
are found later.

| Tier         | Engines           | Install profile                        | Validation                         |
| ------------ | ----------------- | -------------------------------------- | ---------------------------------- |
| Supported    | MuJoCo            | `pip install -e ".[dev]"`              | Required on every pull request     |
| Extended     | Drake, Pinocchio  | `pip install -e ".[dev,all-engines]"`  | Nightly cross-engine validation    |
| Experimental | OpenSim, MyoSuite | `pip install -e ".[dev,biomechanics]"` | Best-effort, local validation only |

For OpenSim and MyoSuite, initialize the optional model submodules (see
[Install](#install)) and prefer a **dedicated virtual environment**: the
`biomechanics` extra pulls heavy native stacks that can conflict with the
default MuJoCo-focused workspace.

<p align="center">
  <img src="docs/development/full_body_models/evidence/fb6_parity/replays/overlay_mujoco_3f94aa92f28a.gif" alt="REJECTED MuJoCo overlay replay of the same swing shown through Drake and Pinocchio" width="480"/>
</p>

REJECTED parity evidence: the same swing replayed through MuJoCo (shown),
Drake, and Pinocchio. The
[cross-engine parity receipt](docs/development/full_body_models/evidence/fb6_parity/parity_report.json)
records `status: REJECTED` and `is_physically_accepted: false` (whole-marker
RMSE 2.4–2.8 m, closure residuals up to 2.7 m), so the overlay illustrates the
multi-backend architecture behind
`python launch_upstream_drift.py --engine <name>` and is not parity evidence.

| Engine                                                       | Strengths                                                                   |
| ------------------------------------------------------------ | --------------------------------------------------------------------------- |
| [MuJoCo](src/engines/physics_engines/mujoco/README.md)       | Contact-rich dynamics, ground and ball contact, motion capture workflow     |
| [Drake](src/engines/physics_engines/drake/README.md)         | Trajectory optimization, contact modeling, system analysis, URDF            |
| [Pinocchio](src/engines/physics_engines/pinocchio/README.md) | Fast rigid-body algorithms, analytical derivatives, PINK inverse kinematics |
| [OpenSim](src/engines/physics_engines/opensim/README.md)     | Biomechanics validation surface, experimental                               |
| [MyoSuite](src/engines/physics_engines/myosuite/README.md)   | Muscle modeling surface, experimental                                       |

Additional `--engine` targets available in the launcher include
[JaxSim](src/engines/physics_engines/jaxsim/README.md) (`jaxsim`), analytical
pendulum models (`pendulum`, `golf_swing_pendulum`), the `putting_green`
simulator, and legacy MATLAB/Simscape models (`matlab_2d`, `matlab_3d`).

The full contract is in [support tiers](docs/engines/support_tiers.md);
feature-level coverage is in
[engine capabilities](docs/engines/engine_capabilities.md).

## Theory

UpstreamDrift is the execution and evidence platform. Theory, notation, and
teaching articles live on [AffineDrift](https://affinedrift.com), with the shared
[notation authority](https://github.com/D-sorganization/AffineDrift/blob/main/NOTATION.md).
Every launcher help page (press **F1**) includes a **Background** link to the
matching AffineDrift article; see
`scripts/config/affine_drift_theory_links.v1.json` for the registry.

## Documentation

The [documentation hub](docs/README.md) is the entry point. AffineDrift theory
links are summarized in the hub's **Background reading** note. Frequently used
sections:

- [Project map](docs/architecture/PROJECT_MAP.md) — every feature, module, and integration.
- [Architecture map](docs/architecture/C4.md) — maintainable Mermaid C4Context and C4Container views and feature-evidence map.
- [User guide](docs/user_guide/README.md) — installation, running simulations, using the interface.
- [Engines](docs/engines/README.md) — engine documentation and comparison.
- [API reference](docs/api/README.md) — code interfaces and REST endpoints.
- [Adapters](docs/adapters/authoring_guide.md) — adding a physics engine.
- [Architecture decisions](docs/adr/) — durable design records.
- [Specification](SPEC.md) — the platform specification.
- [Troubleshooting](docs/troubleshooting/) — installation, configuration, and cross-engine deviations.
- [Development](docs/development/README.md) — architecture, contributing, and testing.

## Repository Layout

```text
UpstreamDrift/
├── launch_upstream_drift.py     Canonical entry point
├── vendor/ud-tools/             Pinned Tools submodule (theme, sidekick, chat)
├── shared/                      Committed model assets (URDF, meshes, configs)
├── shared_scripts/              Fleet change-fragment and development-log scripts
├── changes/                     Per-PR change fragments (SPEC/DL collator input)
├── examples/                    Runnable Python walkthroughs
├── ui/                          Vite + Tauri web and desktop shell
├── apps/                        Thin application entry stubs
├── src/
│   ├── launchers/               Launch applications
│   ├── engines/
│   │   ├── physics_engines/     MuJoCo, Drake, Pinocchio, OpenSim, MyoSuite
│   │   ├── Simscape_Multibody_Models/   MATLAB and Simulink models
│   │   └── pendulum_models/     Reduced-order models
│   ├── shared/                  Python libraries shared across engines and tools
│   └── tools/                   Standalone utilities, including Pose Studio
├── rust_core/                   Rust physics kernels
├── docs/                        Documentation
└── tests/                       Test suite
```

## Contributing

Contributions are welcome. Start with the
[contributing guide](docs/development/contributing.md) and
[CONTRIBUTING.md](CONTRIBUTING.md), then the
[development guidelines](docs/development/README.md) and the
[testing guide](docs/testing/testing-guide.md).

Pull requests from forks run on GitHub-hosted runners, not the organization’s
self-hosted fleet; see
[CI Standard tiers](docs/operations/ci-standard-tiers.md) for routing details.

Before adding code, read [AGENTS.md](AGENTS.md). It maps the shared
infrastructure and gives a discovery workflow that prevents reimplementing
something the repository already provides.

Report vulnerabilities through [SECURITY.md](SECURITY.md), not through public
issues.

## Citation

```bibtex
@software{upstream_drift,
  title  = {UpstreamDrift: A Unified Platform for Biomechanical Golf Swing Analysis},
  author = {Dieter Olson},
  year   = {2026},
  url    = {https://github.com/D-sorganization/UpstreamDrift}
}
```

## License

Released under the MIT License. See [LICENSE](LICENSE).

## Acknowledgments

This project builds on
[MuJoCo](https://mujoco.org/) for physics simulation,
[Drake](https://drake.mit.edu/) for model-based design and control,
[Pinocchio](https://stack-of-tasks.github.io/pinocchio/) for rigid-body dynamics,
[MyoSuite](https://github.com/MyoHub/myosuite) for musculoskeletal models, and
[OpenSim](https://opensim.stanford.edu/) for biomechanical modeling.

## Future Validation Planning

Unavailable physical and human studies are preserved in [repo-owned Board plans](docs/development/planning/README.md). Numerical, native-runtime and available-data work remain executable. Deferral grants no scientific or release approval.

Validate the existing catalog with `python3 shared_scripts/deferred_validation.py --repo-root .`.
Install the configured always-run gate with `python3 -m pre_commit install`;
invalid activation and competing catalogs fail without changing the plans.
