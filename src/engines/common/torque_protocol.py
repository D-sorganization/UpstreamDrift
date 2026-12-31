"""Offline Stage-1 pins shared with AffineDrift's directional torque checker."""

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.shared.python.parity.integrity_chain import unique_json_object

MANIFEST = "src/config/directional_torque_authority_preregistration.json"
_PIN = Path(__file__).resolve().parents[3] / MANIFEST
_THRESHOLDS = _PIN.with_name("directional_torque_authority_thresholds.json")
_PROTOCOL = "ad-protocol-directional-torque-authority-001"


@dataclass(frozen=True)
class TorqueProtocol:
    """Verified Stage-1 contour settings. Publication remains unavailable."""

    path: str
    sha256: str
    metric: str
    levels: tuple[float, float]
    protocol_id: str = _PROTOCOL

    def require_ancestor(
        self, repository: Path | None, revision: str, ud_commit: str
    ) -> None:
        """Require an ancestral commit recording this exact pin before using a run."""
        if repository is None:
            raise ValueError("recorded runs require an UpstreamDrift repository")
        if not all(re.fullmatch("[0-9a-f]{40}", x) for x in (revision, ud_commit)):
            raise ValueError("expected full preregistration and run commits")
        git = ["git", "--no-replace-objects", "-C", str(repository)]
        try:
            subprocess.run(
                [*git, "merge-base", "--is-ancestor", revision, ud_commit],
                check=True,
                capture_output=True,
            )
            raw = subprocess.check_output(
                [*git, "show", f"{revision}:{MANIFEST}", "--"], stderr=subprocess.PIPE
            )
            expected = _manifest(self.path, self.sha256)
            if json.loads(raw, object_pairs_hook=unique_json_object) != expected:
                raise ValueError("pin mismatch")
        except (OSError, subprocess.CalledProcessError, ValueError) as exc:
            raise ValueError(
                "cannot establish pinned preregistration ancestry"
            ) from exc


def _manifest(path: str, sha256: str) -> dict[str, Any]:
    return {
        "schema_version": "affinedrift.directional-torque-authority-upstream-pins/v1",
        "protocol_id": _PROTOCOL,
        "pinned_artifacts": [{"path": path, "sha256": sha256}],
    }


def load_protocol(thresholds: Path = _THRESHOLDS) -> TorqueProtocol:
    """Read only the packaged pin and matching threshold bytes. No network access."""
    manifest = json.loads(_PIN.read_bytes(), object_pairs_hook=unique_json_object)
    path = "data/research_protocols/directional_torque_authority/thresholds.json"
    raw = thresholds.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if manifest != _manifest(path, digest):
        raise ValueError("preregistration manifest or thresholds digest mismatch")
    doc = json.loads(raw, object_pairs_hook=unique_json_object)
    if (
        doc["schema_version"]
        != "affinedrift.directional-torque-authority-thresholds/v1"
        or doc["protocol_id"] != _PROTOCOL
        or doc["exclusions"] != ["contact-switch", "missing-impact"]
    ):
        raise ValueError("incompatible Stage-1 thresholds")
    zone = doc["dead_zone"]
    lo, hi = zone["useless_below"], zone["inconclusive_below"]
    if zone["metric"] != "relative_gain_over_moment_arm_null" or not 0 <= lo < hi <= 1:
        raise ValueError("invalid Stage-1 dead zone")
    return TorqueProtocol(path, digest, zone["metric"], (lo, hi))
