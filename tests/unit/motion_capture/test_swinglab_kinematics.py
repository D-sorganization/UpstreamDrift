"""Cross-check the offline viewer against the compiled driver (#17966)."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching.execution.golfer_reference_specs import (
    reference_spec,
)
from src.shared.python.motion_matching.full_body_spec import canonical_sha256

mj = pytest.importorskip("mujoco")
pytestmark = pytest.mark.unit


def test_versioned_manifest() -> None:
    from src.engines.physics_engines.mujoco.python.swinglab_manifest import (
        manifest_bytes,
    )

    raw = manifest_bytes()
    assert raw == manifest_bytes()
    doc = json.loads(raw)
    assert doc["schema"] == "swinglab-kinematics/1"
    assert doc["model"] == "full_body_skinned_flex_v2"
    assert doc["source_sha256"] == canonical_sha256(reference_spec("driver"))
    bodies = {b["name"]: b for b in doc["bodies"]}
    assert bodies["femur_l"]["pos"][1] == -bodies["femur_r"]["pos"][1] > 0
    assert {"Grip", "Clubhead", "LW", "RW", "Spine"} <= doc["frames"].keys()
    joints = [j["name"] for b in bodies.values() for j in b["joints"]]
    assert len(set(joints)) == len(joints) == 52
    assert sum(n.startswith("shaft_bend_") for n in joints) == 8


# Use the viewer's pinned Three.js and the same web crypto API as the offline page.
RUNNER = """
import assert from 'node:assert/strict';
import { createHash, webcrypto } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { loadKinematics } from './src/motion_capture/swinglab_viewer/kinematics.mjs';
import { MODULES } from './src/motion_capture/swinglab_viewer/build.mjs';
assert.ok(MODULES.includes('kinematics.mjs'));
globalThis.THREE = createRequire(import.meta.url)('./src/apps/putting_studio/vendor/three.min.js');
if (!globalThis.crypto) globalThis.crypto = webcrypto;
const { raw, hash, poses } = JSON.parse(readFileSync(0, 'utf8'));
await assert.rejects(loadKinematics(raw + ' ', hash), /hash/);
for (const change of [
  doc => { doc.schema = 'swinglab-kinematics/2'; },
  doc => { doc.bodies[0].parent = 1; },
  doc => { doc.bodies[0].joints[0].unit = 'deg'; },
  doc => { doc.bodies[0].joints[0].unit = 'rad'; },
  doc => { doc.bodies[0].joints[3].unit = 'm'; },
  doc => { doc.source_sha256 = [doc.source_sha256]; },
]) {
  const doc = JSON.parse(raw);
  change(doc);
  const bad = JSON.stringify(doc);
  await assert.rejects(loadKinematics(bad, createHash('sha256').update(bad).digest('hex')), /manifest/);
}
const solve = await loadKinematics(raw, hash);
assert.throws(() => solve({}), /pose/);
assert.throws(() => solve({ ...poses[0], HipInputX: NaN }), /pose/);
assert.throws(() => solve({ ...poses[0], extra: 0 }), /pose/);
process.stdout.write(JSON.stringify(poses.map(solve)));
"""


def _browser(raw: bytes, poses: list[dict[str, float]]) -> list[dict[str, Any]]:
    node = shutil.which("node")
    assert node
    request = {
        "raw": raw.decode(),
        "hash": hashlib.sha256(raw).hexdigest(),
        "poses": poses,
    }
    result = subprocess.run(
        [node, "--input-type=module", "-e", RUNNER],
        cwd=Path(__file__).resolve().parents[3],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_browser_body_and_frame_poses_match_native_fk() -> None:
    from src.engines.physics_engines.mujoco.python.full_body_model import (
        NativeMujocoFullBodyModel,
    )
    from src.engines.physics_engines.mujoco.python.swinglab_manifest import (
        manifest_bytes,
    )

    native = NativeMujocoFullBodyModel(json.dumps(reference_spec("driver")).encode())
    m, d = native.model, native.data
    names = [m.joint(i).name for i in range(m.njnt)]
    rng = np.random.default_rng(17966)
    samples = [m.qpos0, *rng.uniform(-0.6, 0.6, (12, m.nq))]
    poses = [dict(reversed(list(zip(names, q, strict=True)))) for q in samples]
    results = _browser(manifest_bytes(), poses)
    for q, result in zip(samples, results, strict=True):
        d.qpos[:] = q
        mj.mj_forward(m, d)
        for i in range(1, m.nbody):
            _compare(result["bodies"][m.body(i).name], d.xpos[i], d.xmat[i])
        for name, site in native.metadata["frame_sites"].items():
            actual = d.site(site)
            _compare(result["frames"][name], actual.xpos, actual.xmat)


def _compare(values: list[float], xyz: np.ndarray, rotation: np.ndarray) -> None:
    world = np.reshape(values, (4, 4), order="F")
    assert np.linalg.norm(world[:3, 3] - xyz) < 0.0001
    np.testing.assert_allclose(
        world[:3, :3], rotation.reshape(3, 3), atol=1e-10, rtol=0
    )


def test_export_prints_external_pin_and_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from src.engines.physics_engines.mujoco.python.swinglab_manifest import main

    path = tmp_path / "driver.json"
    monkeypatch.setattr("sys.argv", ["swinglab_manifest", str(path)])
    main()
    raw = path.read_bytes()
    assert capsys.readouterr().out.strip() == hashlib.sha256(raw).hexdigest()
    path.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        main()
    assert path.read_bytes() == b"preserve"
