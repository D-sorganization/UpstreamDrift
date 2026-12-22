# UD-P-03: Make the Production Docker Image Able to Import the API, and Test That in CI

| Field                    | Value                                                                                       |
| ------------------------ | ------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-P-03`                                                                                   |
| Severity                 | High                                                                                        |
| Category                 | implementation-bug                                                                          |
| Auditor Confidence       | Confirmed-Reproduced                                                                        |
| Independent Verification | Confirmed by independent verifier                                                           |
| Domain                   | [UD-P](../domains/UD-P.md) — Backend API, Security, Deployment, CI and Test-Suite Integrity |
| Suggested Issue Template | Bug                                                                                         |
| Suggested Labels         | `bug`, `needs-triage`                                                                       |
| Size                     | M                                                                                           |
| Suggested Assignee       | Low-level agent                                                                             |
| Wave                     | 1                                                                                           |
| Depends On               | None                                                                                        |
| Related                  | None                                                                                        |
| Shares Files With        | `UD-D-09`, `UD-F-13`, `UD-P-04`, `UD-P-05`, `UD-R-19`                                       |
| Owner Decision Needed    | No                                                                                          |
| Prior Coverage           | None found.                                                                                 |
| Baseline Commit          | `06eb3654b6e3`                                                                              |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Imported the API with my own script, using the module search path set in the `Dockerfile`. It fails with `No module named 'bunkershot3d'`. With `src` added and `cv2` blocked, it fails on `cv2`, which no lock file or install line used by the image provides. With `src` added and `cv2` available, it imports with 174 routes, so no third blocker appeared in this environment. The CI health checks import only third-party packages, never the application. That workflow also ignores pull requests that change only `src`. Limits: Docker was not available, so no image was built, and a sibling Tools checkout stood in for the pinned one. One fix option needs care: marking the affected routes optional would drop them silently, which conflicts with the registry's rule that optional routes stay importable and answer 503.

## Locations

- `.github/workflows/ci-standard.yml` (lines 2195-2203)
- `.github/workflows/docker-size-gates.yml` (lines 145-147)
- `build_hooks.py` (lines 73)
- `docker-compose.yml` (lines 48)
- `docker/entrypoint.sh` (lines 21)
- `pyproject.toml` (lines 239-244)
- `requirements.lock`
- `src/__init__.py`
- `src/api/route_registry.py` (lines 67-71)
- `src/api/services/force_overlay_service.py` (lines 15)
- `src/shared/python/force_overlay/__init__.py` (lines 49-59)
- `src/shared/python/motion_matching/historical_fit/camera.py`
- `src/tools/bunker_shot_gui/objective.py` (lines 27)

## Problem

The production image starts `uvicorn src.api.server:app`. Importing that module registers every route module, and all
but `video` are mandatory. Two mandatory modules cannot be imported in the image: one needs the top-level package
`bunkershot3d`, which lives at `src/bunkershot3d` and is importable only when `<root>/src` is on `sys.path` (the image
puts only `/workspace` and the vendored Tools roots there and never runs `pip install .`); another needs `cv2`, which
is in no lock file and no `Dockerfile` install line. A third dependency, `matplotlib`, is required at import time but
is not a core dependency either (the `Dockerfile` installs it by hand and its comment says the opposite). No CI job
imports the app inside the image.

## Evidence

`Dockerfile:241`:

```dockerfile
    PYTHONPATH="/workspace/vendor/ud-tools/src/shared/python:/workspace/vendor/ud-tools/src:/workspace/vendor/ud-tools/src/python/src:/workspace" \
```

`Dockerfile:115-116` (comment): "`defusedxml and pandas are now core dependencies resolved from requirements.lock, and
matplotlib is imported under TYPE_CHECKING only.`"

`src/api/route_registry.py:67-71`:

```python
_OPTIONAL_MODULES: frozenset[str] = frozenset(
    {
        "video",
    }
)
```

`.github/workflows/docker-size-gates.yml:145-147` — the image "health checks":

```yaml
docker run --rm "$IMAGE" python -c "import mujoco, numpy, scipy; print('Core physics stack OK')"
docker run --rm "$IMAGE" python -c "import fastapi, uvicorn; print('API server stack OK')"
docker run --rm "$IMAGE" python -c "import pinocchio; print('Pinocchio OK')"
```

`grep -n -i "^matplotlib\|^opencv" requirements.lock` → no output; `grep -n "opencv\|cv2" Dockerfile` → no output;
`pyproject.toml:239-244,304` list OpenCV only under extras.

Reproduction — `$W/repro_docker_import.py` rebuilds `sys.path` exactly as `Dockerfile:241` (sibling Tools checkout
standing in for `vendor/ud-tools`) and imports the app; the second mode adds `<root>/src` and makes `cv2` unimportable:

```python
sys.path[:] = [f"{T}/src/shared/python", f"{T}/src", f"{T}/src/python/src", R] + venv_paths
...
import src.api.server  # what docker/entrypoint.sh hands to uvicorn
```

Output:

```text
[image] import src.api.server FAILED: ModuleNotFoundError: No module named 'bunkershot3d'
     src/api/server.py 369 | _root_count = _register_prefixed_routes("")
     src/api/route_registry.py 332 | module = importlib.import_module(full_module_path)
     src/api/routes/analysis_loop_nullspace.py 41 | from src.api.routes.bunker_workbench_jobs import BunkerJobPool
     src/api/routes/bunker_workbench_jobs.py 49 | from src.api.routes.bunker_workbench import (
     src/api/routes/bunker_workbench.py 64 | from src.tools.bunker_shot_gui.objective import (
     src/tools/bunker_shot_gui/objective.py 27 | from bunkershot3d.ball import ObjectiveDisposition
[image+src-nocv] import src.api.server FAILED: ModuleNotFoundError: No module named 'cv2'
     src/api/routes/golf_research.py 14 | from src.api.routes.necromatcher import get_library
     src/api/routes/necromatcher.py 22 | from src.shared.python.workspace import (
     src/shared/python/workspace/__init__.py 59 | from .necromatcher_native import (
     src/shared/python/workspace/necromatcher_native.py 16 | from src.shared.python.motion_matching.historical_fit import CameraProjection
     src/shared/python/motion_matching/historical_fit/__init__.py 43 | from .camera import initialize_camera_hypothesis
     src/shared/python/motion_matching/historical_fit/camera.py 5 | import cv2
```

Before `matplotlib` was installed in the private venv, the same import failed earlier on
`src/api/services/force_overlay_service.py:15` (names resolved through the lazy `__getattr__` in
`src/shared/python/force_overlay/__init__.py:49-59`), so a core-only install (`requirements.lock` + `-e . --no-deps`,
exactly what the `core-only-install` job builds) cannot import the API either; that job never tries
(`ci-standard.yml:2195-2203` runs two `core_only` test files and one example).

Refutation attempts: `<checkouts>/Tools` has no `bunkershot3d` package under any of the three vendored roots
(`ls` returned "No such file"), and the `Dockerfile` copies only five vendored sub-trees, none of which could supply
it. `build_hooks.py:73` registers `bunkershot3d` only for wheel/editable builds, which the image does not perform.
`docker-compose.yml:48` replaces the image `PYTHONPATH` with `/workspace` for the backend service; that path
list also lacks `/workspace/src`, so the compose stack does not avoid the first failure (`src/__init__.py`
bootstraps the vendored Tools roots itself when the submodule is present, which could not be exercised here).
Residual uncertainty: the pinned Tools SHA was not available; if it differs from the sibling checkout in a way that
provides `bunkershot3d` or `cv2`, the first failure would move — the missing `cv2` wheel would remain.

## Why It Is Wrong

The image's only purpose is to run the entrypoint. An image whose entrypoint raises `ModuleNotFoundError` at import is
not deployable, and the `HEALTHCHECK` (`Dockerfile:275`) can never pass. The CI gate named "Run Basic Health Checks"
gives a green signal while testing none of the application code.

## Impact

`docker run <image>` and `docker compose up` (backend service, and the frontend that `depends_on` its health) cannot
serve the API from the current tree. Every downstream claim that relies on "the container runs the same code the
tests verify" (`Dockerfile:235-239` comment) is unverified. Because CI is green, the breakage is invisible until
someone deploys.

## Fix Specification

1. Decide the dependency policy for API import and encode it in one place. Recommended: the API must import with core
   dependencies only.
   - Move the `bunkershot3d` import in `src/tools/bunker_shot_gui/objective.py:27` behind the package's canonical path
     or add `/workspace/src` to the image `PYTHONPATH` **after** the vendored roots (`Dockerfile:241`) and to
     `docker-compose.yml:48,124`. Verify the vendored-first ordering still holds (see the import-order note in
     `Dockerfile:235-239`).
   - Add `bunker_workbench`, `bunker_workbench_jobs`, `analysis_loop_nullspace`, `golf_research`, `necromatcher` (and
     any other module that needs an extra) to `_OPTIONAL_MODULES`, **or** make `historical_fit/camera.py` import `cv2`
     lazily inside the functions that use it and `force_overlay_service.py` import matplotlib-backed names lazily.
     Optional modules that fail to import must be reported by `/api/v1/capabilities` as unavailable with the missing
     package named, not silently dropped.
   - Alternatively add `matplotlib` and `opencv-python-headless` to `[project] dependencies` and regenerate
     `requirements.lock` with `pip-compile`. Do not do both.
2. Correct the comment at `Dockerfile:115-116`.
3. Add an import smoke to `docker-size-gates.yml` after the size check:
   `docker run --rm "$IMAGE" python -c "import src.api.server as s; print(len(s.app.routes))"` and a boot smoke that
   starts the entrypoint with `ENVIRONMENT=development`, polls `/health` for up to 60 s and fails otherwise.
4. Add `python -c "import src.api.server"` to the `core-only-install` job (`ci-standard.yml`, after
   "Create isolated core install"), with the same `PYTHONPATH` the image uses.
5. Do **not** make every route module optional to get the import green; keep auth, core, simulation and engine routes
   mandatory so a real breakage still fails startup.

## Tests to Add

- `tests/unit/api/test_api_import_core_only.py` (marked `unit`): spawn a subprocess whose `sys.meta_path` blocks
  `cv2`, `matplotlib`, `mediapipe`, `torch` and whose `sys.path` omits `<root>/src`; assert `import src.api.server`
  succeeds and that the capability endpoint lists the gated modules as unavailable.
- `tests/docker/test_image_entrypoint_import.py` asserting the workflow contains the import smoke (structural) so the
  step cannot be removed silently.

## Acceptance Criteria

- [ ] `$W/repro_docker_import.py image` and `image+src-nocv` both print `import src.api.server: OK`.
- [ ] The Docker workflow fails if `import src.api.server` fails inside the built image.
- [ ] `/health` answers 200 from a container started with the default entrypoint.
- [ ] The `Dockerfile` comment about matplotlib matches the code.

## Size and Dependencies

M. Independent of the security findings. Needs the pinned `vendor/ud-tools` materialised to validate.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
