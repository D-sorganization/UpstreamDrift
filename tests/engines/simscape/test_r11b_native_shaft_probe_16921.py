"""Native R2025b shaft-claim probe for GS3DX models (#16921, R11b).

TV-01 Human ships Rigid Shaft active and Flexible Beam Model commented.
TV-02 Every full GS3DX variant is RIGID_ONLY; KD rigs carry no shaft.
TV-03 Synthetic flexible-active model verdicts FLEXIBLE_ACTIVE.
TV-04 Both shaft subsystems active is ambiguous and fails closed.
TV-05 Commented ancestor disables descendants (effective activity).
TV-06 Forged MATLAB evidence (verdict/sha/release) is rejected.
TV-07 DbC hygiene: wrong-type/missing/not-zip inputs raise the contract.
Model: muse/muse-ember-1.1
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from src.engines.simscape.r11b_native_shaft_probe_16921 import (
    NativeShaftProbeError,
    ShaftClaim,
    probe_native_shaft_claim,
    verify_native_shaft_evidence,
)

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[3]
_MODELS = (
    _ROOT
    / "src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/exploratory_gs3dx/models"
)
_EVIDENCE = (
    _ROOT
    / "src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/exploratory_gs3dx"
    / "receipts/R11b_native_shaft_probe_16921.jsonl"
)


def _slx(tmp_path: Path, *, flex_commented: str, rigid_commented: str) -> Path:
    def blk(
        name: str, btype: str, sid: str, commented: str | None, src: str = ""
    ) -> str:
        c = f'<P Name="Commented">{commented}</P>' if commented else ""
        s = f'<P Name="SourceBlock">{src}</P>' if src else ""
        return f'<Block BlockType="{btype}" Name="{name}" SID="{sid}">{c}{s}</Block>'

    club = blk("Flexible Beam Model", "SubSystem", "20", flex_commented) + blk(
        "Rigid Shaft", "SubSystem", "10", rigid_commented
    )
    files = {
        "simulink/systems/system_root.xml": (
            '<?xml version="1.0"?><System>'
            + blk("Club", "SubSystem", "30", None)
            + "</System>"
        ),
        "simulink/systems/system_30.xml": f'<?xml version="1.0"?><System>{club}</System>',
        "simulink/systems/system_10.xml": (
            '<?xml version="1.0"?><System>'
            + blk(
                "Rigid Shaft",
                "Reference",
                "11",
                None,
                "sm_lib/Body Elements/Cylindrical Solid",
            )
            + "</System>"
        ),
        "simulink/systems/system_20.xml": (
            '<?xml version="1.0"?><System>'
            + blk(
                "Flexible Cylindrical Beam",
                "Reference",
                "21",
                None,
                "sm_lib/Body Elements/Flexible Bodies/Beams/Flexible Cylindrical Beam",
            )
            + "</System>"
        ),
    }
    path = tmp_path / "synthetic.slx"
    with zipfile.ZipFile(path, "w") as zf:
        for name, text in files.items():
            zf.writestr(name, text)
    return path


def test_tv01_human_ships_rigid_shaft_active() -> None:
    probe = probe_native_shaft_claim(_MODELS / "GS3DX_Human.slx")
    assert probe.claim is ShaftClaim.RIGID_ONLY
    assert probe.rigid_subsystem_path == "GS3DX_Human/Club/Rigid Shaft"
    assert probe.rigid_reference_source == "sm_lib/Body Elements/Cylindrical Solid"
    assert probe.flexible_subsystem_commented is True
    assert probe.flexible_reference_active is False


def test_tv02_all_gs3dx_variants_classified() -> None:
    slxs = sorted(_MODELS.glob("*.slx"))
    assert len(slxs) == 20
    for slx in slxs:
        probe = probe_native_shaft_claim(slx)
        expected = ShaftClaim.NO_SHAFT if "KD" in slx.stem else ShaftClaim.RIGID_ONLY
        assert probe.claim is expected, slx.name


@pytest.mark.parametrize(
    "flex,rigid,expected",
    [
        ("off", "on", ShaftClaim.FLEXIBLE_ACTIVE),
        ("through", "on", ShaftClaim.NO_SHAFT),
    ],
)
def test_tv03_tv05_synthetic_claims(
    tmp_path: Path, flex: str, rigid: str, expected: ShaftClaim
) -> None:
    probe = probe_native_shaft_claim(
        _slx(tmp_path, flex_commented=flex, rigid_commented=rigid)
    )
    assert probe.claim is expected
    assert probe.flexible_reference_active is (expected is ShaftClaim.FLEXIBLE_ACTIVE)


def test_tv04_both_active_fails_closed(tmp_path: Path) -> None:
    path = _slx(tmp_path, flex_commented="off", rigid_commented="off")
    with pytest.raises(NativeShaftProbeError):
        probe_native_shaft_claim(path)


def test_tv06_forged_matlab_evidence_rejected() -> None:
    records = [
        json.loads(line)
        for line in _EVIDENCE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert sorted(r["model_file"] for r in records) == sorted(
        p.name for p in _MODELS.glob("*.slx")
    )
    for record in records:
        verify_native_shaft_evidence(record, _MODELS / record["model_file"])
    forged = dict(records[0])
    forged["claim"] = "flexible_active"
    with pytest.raises(NativeShaftProbeError):
        verify_native_shaft_evidence(forged, _MODELS / forged["model_file"])
    forged_sha = dict(records[0])
    forged_sha["model_sha256"] = "0" * 64
    with pytest.raises(NativeShaftProbeError):
        verify_native_shaft_evidence(forged_sha, _MODELS / forged_sha["model_file"])
    for field, value in [
        ("matlab_release", "R2026a"),
        ("matlab_release", True),
        ("claim", float("nan")),
        ("model_sha256", float("inf")),
        ("flexible_reference_active", 0),
    ]:
        forged = {**records[0], field: value}
        with pytest.raises(NativeShaftProbeError):
            verify_native_shaft_evidence(forged, _MODELS / forged["model_file"])
    bad_records: list[object] = [True, None, "x", [], float("nan")]
    for bad_record in bad_records:
        with pytest.raises(NativeShaftProbeError):
            verify_native_shaft_evidence(
                bad_record,
                _MODELS / "GS3DX_Human.slx",  # type: ignore[arg-type]
            )


@pytest.mark.parametrize("bad", [True, 3.5, None, "GS3DX_Human.slx", ["x"]])
def test_tv07_wrong_type_inputs_raise(bad: object) -> None:
    with pytest.raises(NativeShaftProbeError):
        probe_native_shaft_claim(bad)  # type: ignore[arg-type]


def test_tv07_missing_and_not_zip_raise(tmp_path: Path) -> None:
    with pytest.raises(NativeShaftProbeError):
        probe_native_shaft_claim(tmp_path / "missing.slx")
    not_zip = tmp_path / "not_zip.slx"
    not_zip.write_text("nope", encoding="utf-8")
    with pytest.raises(NativeShaftProbeError):
        probe_native_shaft_claim(not_zip)
