"""Synthetic Stage-1 atlas integrations and isolated Git history for #17553."""

import json
import subprocess
from pathlib import Path

import pytest

from src.engines.common.swing_atlas import Provenance, export_atlas
from src.engines.common.torque_protocol import MANIFEST, load_protocol
from tests.unit.engines.test_swing_atlas import SOURCE, frame

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
DIGEST = "426abe0d25c75b036a52dca319cd28859f1de847462e8a9070ecec42c76aaa91"


def test_stage_one_pin_and_tamper(tmp_path: Path) -> None:
    manifest = json.loads((ROOT / MANIFEST).read_bytes())
    assert manifest == {
        "schema_version": "affinedrift.directional-torque-authority-upstream-pins/v1",
        "protocol_id": "ad-protocol-directional-torque-authority-001",
        "pinned_artifacts": [
            {
                "path": "data/research_protocols/directional_torque_authority/thresholds.json",
                "sha256": DIGEST,
            }
        ],
    }
    changed = tmp_path / "thresholds.json"
    changed.write_text('{"dead_zone": {}}')
    with pytest.raises(ValueError, match="digest"):
        load_protocol(changed)


def test_signed_headline_reports_null_and_inversion(tmp_path: Path) -> None:
    # Change geometry independently of dynamics. Arm and S now rank in reverse of A.
    sample = frame(geometry=((3, 0, 0), (1, 0, 0), (2, 0, 0)), sensitivity=(3, 1, 2))
    out = tmp_path / "out"
    export_atlas(out, [sample], Provenance.model_validate(SOURCE))
    head = json.loads((out / "heatmaps.json").read_bytes())[0]
    assert (head["rho"], head["null_rho"], head["rho_difference"]) == (-1, 1, -2)
    summary = json.loads((out / "headline.json").read_bytes())
    assert summary["below_null"] == summary["negative_rho"] == 1
    assert summary["above_null"] == summary["undefined"] == 0
    contours = json.loads((out / "contours.json").read_bytes())
    assert contours["thresholds_sha256"] == DIGEST
    assert contours["thresholds_path"].endswith("/thresholds.json")
    assert contours["empirical_status"] == "unavailable"


def test_recorded_requires_ancestral_manifest_before_processing(tmp_path: Path) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(
            [
                "git",
                "-C",
                str(tmp_path),
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                *args,
            ],
            text=True,
        ).strip()

    def commit(message: str) -> str:
        git("add", MANIFEST)
        git("commit", "-qm", message)
        return git("rev-parse", "HEAD")

    git("init", "-q")
    pin = tmp_path / MANIFEST
    pin.parent.mkdir(parents=True)
    pin.write_text("{}")
    unpinned = commit("before protocol")
    pin.write_bytes((ROOT / MANIFEST).read_bytes())
    pinned = commit("record protocol")
    pin.write_bytes(b'{"protocol_id":"other",' + pin.read_bytes()[1:])
    duplicate = commit("ambiguous pin")
    pin.write_bytes((ROOT / MANIFEST).read_bytes() + b"\n")
    later = commit("synthetic run revision")

    def recorded(revision: str, run: str) -> Provenance:
        return Provenance.model_validate(
            SOURCE
            | {"data_kind": "recorded", "protocol_revision": revision, "ud_commit": run}
        )

    out = tmp_path / "run"
    for revision, run in [
        (unpinned, later),
        (duplicate, later),
        (later, pinned),
        ("e" * 40, later),
    ]:
        with pytest.raises(ValueError, match="preregistration"):
            export_atlas(out, [frame()], recorded(revision, run), repository=tmp_path)
        assert not out.exists()
    with pytest.raises(ValueError, match="repository"):
        export_atlas(out, [frame()], recorded(pinned, later))
    path = export_atlas(out, [frame()], recorded(pinned, later), repository=tmp_path)
    assert path.is_file()
