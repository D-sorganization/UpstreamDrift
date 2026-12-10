from __future__ import annotations

from pathlib import Path

import yaml
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"


def _job_steps(workflow: str, job: str) -> list[dict[str, object]]:
    data = yaml.safe_load((WORKFLOWS / workflow).read_text(encoding="utf-8"))
    return data["jobs"][job]["steps"]


@pytest.mark.unit
def test_ci_standard_installs_trivy_and_skips_action_setup() -> None:
    steps = _job_steps("ci-standard.yml", "security-scans")

    installer_index = next(
        index
        for index, step in enumerate(steps)
        if "install_trivy.sh" in str(step.get("run", ""))
    )
    trivy_steps = [
        (index, step)
        for index, step in enumerate(steps)
        if str(step.get("uses", "")).startswith("aquasecurity/trivy-action@")
    ]
    assert trivy_steps
    assert all(index > installer_index for index, _ in trivy_steps)
    assert all(
        step.get("with", {}).get("skip-setup-trivy") == "true"
        for _, step in trivy_steps
    )


@pytest.mark.unit
def test_docker_security_scan_installs_trivy_and_uses_cli_tarball() -> None:
    """The scan runs the installer-provided CLI against the exported tarball.

    PR #16437 replaced the trivy-action steps (which need a loaded image)
    with direct ``trivy image --input <tarball>`` runs: with the shared
    docker-container builder the loaded image is not reliably visible to a
    later scanner step on the same host. The contract is now that the
    checksum-verified installer runs before every CLI scan, no
    trivy-action step remains, and every scan reads the tarball.
    """
    steps = _job_steps("docker-security-scan.yml", "trivy-scan")

    installer_index = next(
        index
        for index, step in enumerate(steps)
        if "install_trivy.sh" in str(step.get("run", ""))
    )
    assert not [
        step
        for step in steps
        if str(step.get("uses", "")).startswith("aquasecurity/trivy-action@")
    ]
    scan_runs = [
        (index, str(step.get("run", "")))
        for index, step in enumerate(steps)
        if "trivy image" in str(step.get("run", ""))
    ]
    assert scan_runs
    assert all(index > installer_index for index, _ in scan_runs)
    assert all("--input" in run for _, run in scan_runs)
    assert all("upstreamdrift-image.tar" in run for _, run in scan_runs)


@pytest.mark.unit
def test_docker_security_scan_runs_when_installer_changes() -> None:
    data = yaml.safe_load(
        (WORKFLOWS / "docker-security-scan.yml").read_text(encoding="utf-8")
    )
    triggers = data.get("on", data.get(True, {}))

    for trigger in ("push", "pull_request"):
        assert "scripts/ci/install_trivy.sh" in triggers[trigger]["paths"]


@pytest.mark.unit
def test_docker_security_scan_builds_have_cold_rebuild_headroom() -> None:
    """Rotating the pinned base digest forces a full cold image build first.

    Run 47632612505 (head 4000da612372): the image build passed 37 minutes
    uncached and the job was cancelled at its 40-minute cap before either
    scan ran.  The sibling docker image-build jobs budget 90-120 minutes
    (docker-size-gates, docker-smoke), so the scan job must not be the
    tightest one in the family.
    """
    data = yaml.safe_load(
        (WORKFLOWS / "docker-security-scan.yml").read_text(encoding="utf-8")
    )
    timeout = data["jobs"]["trivy-scan"]["timeout-minutes"]
    assert 90 <= timeout <= 120
