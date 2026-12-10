#!/usr/bin/env python3
"""Validate Docker build/deploy contracts that must not silently drift."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT_DOCKERFILES = (
    Path("Dockerfile"),
    Path("Dockerfile.modular"),
    Path("Dockerfile.heavy_test"),
)
PIP_PIN_RE = re.compile(r"\bpip==([0-9][0-9.]+)")


def _read(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(path)
    return path.read_text(encoding="utf-8")


def _root_context_dockerignore_failures(root: Path) -> list[str]:
    """Check root secret rules without implementing Docker's full matcher.

    The terminal rules make any later re-inclusion visible. This covers only
    the root build context, not Dockerfile-specific ignores or nested contexts.
    """
    path = root / ".dockerignore"
    if not path.is_file():
        return ["root .dockerignore is missing"]

    patterns = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if patterns[-3:] != [".env", ".env.*", "!.env.example"]:
        return [
            "root .dockerignore must end with ordered secret rules "
            ".env, .env.*, then !.env.example"
        ]
    return []


# Images the explorer launcher must verify (and rebuild) before every run.
EXPLORER_REQUIRED_IMAGES = (
    "upstream-drift:explorer-headless",
    "upstream-drift:explorer-gui",
    "ud-sim:latest",
    "upstream-drift:full",
)
EXPLORER_STAGES = ("explorer-base", "explorer-headless", "explorer-gui")
# service -> env/volume fragments its block must contain (issue #12878 D).
EXPLORER_SERVICE_REQUIRES: dict[str, tuple[str, ...]] = {
    "explorer-headless": ("QT_QPA_PLATFORM=offscreen", "MUJOCO_GL="),
    "explorer-gui": (
        "QT_QPA_PLATFORM=xcb",
        "MUJOCO_GL=",
        "DISPLAY=:99",
        "NOVNC_PORT=6080",
        "VNC_PORT=5900",
    ),
    # Match the compose volume list entry itself, not a bare path substring.
    "explorer-gui-wslg": ("DISPLAY=", "- /tmp/.X11-unix:/tmp/.X11-unix"),
}
# Display / GL prerequisites the entrypoint must refuse to start without (DbC).
EXPLORER_ENTRYPOINT_GUARDS = ("QT_QPA_PLATFORM", "MUJOCO_GL", "DISPLAY")
# ud-sim:latest is a ControlTower alias for the explorer-headless image (UD #12939).
UD_SIM_IMAGE = "ud-sim:latest"
UD_SIM_BUILD_TARGET = "explorer-headless"
UD_SIM_PROFILE = "explorer-images"
UD_SIM_README = Path("docker/ud-sim/README.md")
UD_SIM_DOC_NEEDLES = ("Dockerfile.modular", "explorer-headless", UD_SIM_IMAGE)
UD_SIM_ENV = ("QT_QPA_PLATFORM=offscreen", "MUJOCO_GL=")


def _service_block(compose: str, name: str) -> str | None:
    """Return the text of one top-level compose service, or None if absent."""
    match = re.search(
        rf"^  {re.escape(name)}:\n(.*?)(?=^  [A-Za-z0-9_-]+:\n|^[A-Za-z]|\Z)",
        compose,
        re.MULTILINE | re.DOTALL,
    )
    return match.group(1) if match else None


def _stage_body(dockerfile: str, stage: str) -> str | None:
    """Return the instructions of ``FROM ... AS <stage>`` up to the next FROM."""
    match = re.search(
        rf"^FROM\s+\S+\s+AS\s+{re.escape(stage)}\s*$(.*?)(?=^FROM\s|\Z)",
        dockerfile,
        re.MULTILINE | re.DOTALL,
    )
    return match.group(1) if match else None


def runtime_retention_failures(modular: str) -> list[str]:
    """Profile images build from ``runtime``; host prune jobs spare only label keep.

    UD #13113: without it, ControlTower's disk guard deleted upstream-drift:full
    (and ud-sim built on it), which then had to be rebuilt over a cellular link.
    Every stage derived from ``runtime`` inherits the label.
    """
    body = _stage_body(modular, "runtime")
    if body is None:
        return ["Dockerfile.modular is missing the runtime stage"]
    if not re.search(r'^LABEL\s+keep="?true"?\s*$', body, re.MULTILINE):
        return [
            'Dockerfile.modular runtime stage must set LABEL keep="true" (host '
            "prune jobs spare it; profile images were deleted without it)"
        ]
    return []


def ud_sim_image_contract_failures(root: Path) -> list[str]:
    """``ud-sim:latest`` has no standalone Dockerfile; compose is the source of truth."""
    failures: list[str] = []
    readme = root / UD_SIM_README
    if not readme.exists():
        failures.append(
            f"{UD_SIM_README} must document how to build ud-sim:latest (UD #12939)"
        )
    else:
        text = _read(readme)
        failures.extend(
            f"{UD_SIM_README} must mention {needle} (ud-sim source of truth)"
            for needle in UD_SIM_DOC_NEEDLES
            if needle not in text
        )

    compose = _read(root / "docker-compose.yml")
    block = _service_block(compose, "ud-sim")
    if block is None:
        failures.append(
            "docker-compose.yml is missing the ud-sim service "
            "(ControlTower ct-run.sh expects ud-sim:latest)"
        )
        return failures

    if not re.search(r"^\s+image:\s+ud-sim:latest\s*$", block, re.MULTILINE):
        failures.append(f"ud-sim service must set image: {UD_SIM_IMAGE}")
    if f"target: {UD_SIM_BUILD_TARGET}" not in block:
        failures.append(
            f"ud-sim must build Dockerfile.modular target {UD_SIM_BUILD_TARGET} "
            "(there is no separate ud-sim Dockerfile)"
        )
    if UD_SIM_PROFILE not in block:
        failures.append(f"ud-sim must use compose profile {UD_SIM_PROFILE}")
    failures.extend(
        f"ud-sim service must set {needle.split('=')[0]} ({needle}) for ct-run jobs"
        for needle in UD_SIM_ENV
        if needle not in block
    )
    if re.search(r"^\s+command:", block, re.MULTILINE):
        failures.append(
            "ud-sim must not set a default command "
            "(ct-run uses `docker run ud-sim:latest <cmd>`)"
        )

    entrypoint = root / "docker" / "explorer" / "entrypoint.sh"
    if entrypoint.exists():
        script = _read(entrypoint)
        if 'exec "$mode" "$@"' not in script:
            failures.append(
                "docker/explorer/entrypoint.sh must exec arbitrary commands "
                "for ud-sim / ct-run compatibility"
            )
    return failures


def explorer_contract_failures(root: Path) -> list[str]:
    """Check the model-explorer Docker surface: stages, services, entrypoint."""
    failures: list[str] = []
    modular = _read(root / "Dockerfile.modular")
    for stage in EXPLORER_STAGES:
        if not re.search(rf"^FROM\s+\S+\s+AS\s+{stage}\s*$", modular, re.MULTILINE):
            failures.append(f"Dockerfile.modular is missing the {stage} stage")
    for stage in ("explorer-headless", "explorer-gui"):
        if not re.search(
            rf"^FROM\s+explorer-base\s+AS\s+{stage}\s*$", modular, re.MULTILINE
        ):
            failures.append(
                f"{stage} must derive from the shared explorer-base stage (DRY)"
            )

    compose = _read(root / "docker-compose.yml")
    for service, needles in EXPLORER_SERVICE_REQUIRES.items():
        block = _service_block(compose, service)
        if block is None:
            failures.append(f"docker-compose.yml is missing the {service} service")
            continue
        failures.extend(
            f"docker-compose {service} must set {needle.split('=')[0]} ({needle})"
            for needle in needles
            if needle not in block
        )
        for port in re.findall(r'-\s*"((?:[\d.]+:)?\d+:\d+)"', block):
            if not port.startswith("127.0.0.1:"):
                failures.append(
                    f"docker-compose {service} port {port} must bind loopback only"
                )

    for build_arg in ("TOOLS_GITLINK_SHA", "TOOLS_SOURCE_SHA256"):
        if build_arg not in compose:
            failures.append(
                f"docker-compose explorer build must pass {build_arg} "
                "(pinned Tools provenance, see scripts/docker/explorer.sh)"
            )
    if not re.search(r"labels:\s*\n\s+keep:", compose):
        failures.append(
            "docker-compose explorer images must carry label keep (host prune jobs "
            "spare it)"
        )
    launcher = root / "scripts" / "docker" / "explorer.sh"
    if not launcher.exists():
        failures.append("scripts/docker/explorer.sh launcher is missing")
    else:
        script = _read(launcher)
        for image in EXPLORER_REQUIRED_IMAGES:
            if image not in script or "docker image inspect" not in script:
                failures.append(
                    f"explorer.sh must health-check image {image} with "
                    "docker image inspect and rebuild it if missing"
                )

    entrypoint = root / "docker" / "explorer" / "entrypoint.sh"
    if not entrypoint.exists():
        failures.append("docker/explorer/entrypoint.sh is missing")
    else:
        script = _read(entrypoint)
        for variable in EXPLORER_ENTRYPOINT_GUARDS:
            if f'[ -n "${{{variable}:-}}" ]' not in script:
                failures.append(
                    f"docker/explorer/entrypoint.sh must fail fast without {variable}"
                )
    failures.extend(ud_sim_image_contract_failures(root))
    return failures


def _maturin_build_fails_closed(run_cmd: str) -> bool:
    """Return True when a maturin crate failure cannot poison the ``/wheels`` cache.

    Two shapes are accepted:

    * a direct guard: ``maturin build ... || exit 1``;
    * a bounded retry loop that runs the build under ``if ...; then``, records
      success with ``built=1`` and exits 1 once the loop drains without a
      successful attempt (``built=0`` is initialised per crate).
    """
    if re.search(r"maturin build\b[^;|]*\|\|\s*exit\s+1\b", run_cmd):
        return True
    retried = re.search(r"if\s+maturin build\b[^;]*;\s*then\b", run_cmd)
    initialised = re.search(r"\bbuilt=0\b", run_cmd)
    recorded = re.search(r"\bbuilt=1\b", run_cmd)
    exhausted = re.search(
        r"if\s+\[\s*\"?\$\{?built\}?\"?\s*-ne\s+1\s*\]\s*;\s*then\b.*?exit\s+1",
        run_cmd,
    )
    return bool(retried and initialised and recorded and exhausted)


def dockerfile_maturin_loop_failures(dockerfile: str) -> list[str]:
    """Ensure Dockerfile maturin crate builds fail closed on any crate error.

    POSIX ``/bin/sh`` (``dash``) returns only the exit status of the last loop
    iteration unless ``set -e`` is active *and* the loop is not part of an ``&&``
    list (where ``set -e`` is suppressed for the entire compound command).
    """
    normalized = re.sub(r"\\\r?\n", " ", dockerfile)
    maturin_runs = [
        line.strip()
        for line in normalized.splitlines()
        if re.match(r"^\s*RUN\s+", line, re.IGNORECASE) and "maturin build" in line
    ]
    if not maturin_runs:
        return ["Dockerfile builder stage must build Rust wheels with maturin build"]

    failures: list[str] = []
    for run_cmd in maturin_runs:
        if not re.search(r"\bset\s+-[a-z]*e[a-z]*\b", run_cmd):
            failures.append(
                "Dockerfile maturin build RUN step must enable set -e so crate "
                "build failures abort the layer"
            )
        if re.search(r"\bdone\s*&&", run_cmd):
            failures.append(
                "Dockerfile maturin build loop must not chain 'done &&' (POSIX "
                "/bin/sh disables set -e inside compound commands before &&)"
            )
        if not _maturin_build_fails_closed(run_cmd):
            failures.append(
                "Dockerfile maturin build invocation must fail closed per crate: "
                "either '|| exit 1' or a bounded retry loop with built=0 / "
                "built=1 and 'exit 1' on exhaustion, to prevent partial /wheels "
                "cache poisoning"
            )
    return failures


def dockerfile_lockfile_pin_drift_failures(dockerfile: str, lockfile: str) -> list[str]:
    """Ensure Dockerfile package pins do not drift from requirements.lock."""
    lock_pins = {
        pkg.lower().replace("_", "-"): ver
        for pkg, ver in re.findall(
            r"^([A-Za-z0-9_.-]+)==([^\s\\;#]+)", lockfile, re.MULTILINE
        )
    }
    failures: list[str] = []
    for pkg, ver in re.findall(
        r"([A-Za-z0-9_.-]+)(?:\[[^\]]+\])?==([0-9A-Za-z_.+-]+)", dockerfile
    ):
        expected = lock_pins.get(pkg.lower().replace("_", "-"))
        if expected is not None and expected != ver:
            failures.append(
                f"Dockerfile pins {pkg}=={ver}, drifting from requirements.lock {expected}"
            )
    return failures


def docker_contract_failures(root: Path = Path(".")) -> list[str]:
    """Check all Dockerfile, compose, and explorer build contracts under ``root``."""
    failures = _root_context_dockerignore_failures(root)
    pin_by_file: dict[str, set[str]] = {}
    for rel_path in ROOT_DOCKERFILES:
        path = root / rel_path
        if not path.exists():
            continue
        pins = set(PIP_PIN_RE.findall(_read(path)))
        if pins:
            pin_by_file[str(rel_path)] = pins

    all_pins = {pin for pins in pin_by_file.values() for pin in pins}
    if len(all_pins) > 1:
        failures.append(f"Dockerfile pip pins diverge: {pin_by_file}")

    dockerfile = _read(root / "Dockerfile")
    failures.extend(dockerfile_maturin_loop_failures(dockerfile))
    lockfile_path = root / "requirements.lock"
    if lockfile_path.is_file():
        failures.extend(
            dockerfile_lockfile_pin_drift_failures(dockerfile, _read(lockfile_path))
        )
    if "ARG SKIP_AUDIT=false" not in dockerfile:
        failures.append("Dockerfile builder audit must default to enabled")
    for required in (
        "pip-audit==2.10.0",
        "check_pip_audit_waivers.py",
        "pip_audit_waivers.json",
    ):
        if required not in dockerfile:
            failures.append(f"Dockerfile builder audit is missing {required}")
    if "MUJOCO_GL=osmesa" not in dockerfile and 'MUJOCO_GL="osmesa"' not in dockerfile:
        failures.append("Dockerfile runtime image must set MUJOCO_GL=osmesa")
    if "urllib.request.urlopen('http://localhost:8001/health'" not in dockerfile:
        failures.append("Dockerfile healthcheck must use Python urllib, not curl")

    modular = _read(root / "Dockerfile.modular")
    failures.extend(runtime_retention_failures(modular))
    first_dry_run = modular.find("install_features.py --profile")
    feature_registry_copy = modular.find("COPY src/shared/python/feature_registry/")
    engine_core_copy = modular.find("COPY src/shared/python/engine_core/")
    feature_install = modular.rfind('install_features.py --profile "$PROFILE"')
    if feature_registry_copy == -1 or (
        first_dry_run != -1 and feature_registry_copy > first_dry_run
    ):
        failures.append(
            "Dockerfile.modular must copy feature_registry before profile dry-run"
        )
    if engine_core_copy == -1 or (
        first_dry_run != -1 and engine_core_copy > first_dry_run
    ):
        failures.append(
            "Dockerfile.modular must copy engine_core before profile dry-run"
        )
    for launcher in ("launch_golf_suite.py", "launch_upstream_drift.py"):
        launcher_copy = modular.find(f"COPY {launcher} ./")
        if launcher_copy == -1 or (
            feature_install != -1 and launcher_copy > feature_install
        ):
            failures.append(
                f"Dockerfile.modular must copy {launcher} before feature install"
            )

    heavy = _read(root / "Dockerfile.heavy_test")
    for package in ("PyQt6", "drake", "opensim", "myosuite"):
        if re.search(rf"pip install {package}\s+\|\|", heavy):
            failures.append(f"Dockerfile.heavy_test masks {package} install failure")
    if "pip install -e .[dev,test]" in heavy and "||" in heavy:
        failures.append("Dockerfile.heavy_test must not mask project install failure")

    compose = _read(root / "docker-compose.yml")
    if "condition: service_healthy" not in compose:
        failures.append("docker-compose frontend must wait for backend health")
    failures.extend(explorer_contract_failures(root))
    return failures


def main(argv: list[str] | None = None) -> int:
    """Run Docker contract checks from the CLI and return an exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    failures = docker_contract_failures(args.root)
    if failures:
        print("\n".join(failures))
        return 1
    print("Docker build contracts are coherent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
