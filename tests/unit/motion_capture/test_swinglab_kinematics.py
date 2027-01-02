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
const { raw, hash, poses, alignCuffs } = JSON.parse(readFileSync(0, 'utf8'));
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
const solve = await loadKinematics(raw, hash, {alignCuffs});
assert.throws(() => solve({}), /pose/);
assert.throws(() => solve({ ...poses[0], HipInputX: NaN }), /pose/);
assert.throws(() => solve({ ...poses[0], extra: 0 }), /pose/);
process.stdout.write(JSON.stringify(poses.map(solve)));
"""


def _browser(
    raw: bytes, poses: list[dict[str, float]], *, align: bool = False
) -> list[dict[str, Any]]:
    node = shutil.which("node")
    assert node
    request = {
        "raw": raw.decode(),
        "hash": hashlib.sha256(raw).hexdigest(),
        "poses": poses,
        "alignCuffs": align,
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


@pytest.mark.parametrize("align", [False, True])
def test_browser_body_and_frame_poses_match_native_fk(align: bool) -> None:
    from src.engines.physics_engines.mujoco.python.full_body_model import (
        NativeMujocoFullBodyModel,
    )
    from src.engines.physics_engines.mujoco.python.swinglab_manifest import (
        export_tree,
        manifest_bytes,
    )
    from src.shared.python.motion_matching.execution.skinned_hand_wrists import (
        align_wrist_zero_to_forearm_cuffs,
        wrist_zero_to_cuff_deg,
    )
    from src.shared.python.motion_matching.full_body_v2 import derive_full_body_v2_spec
    from src.shared.python.motion_matching.full_body_v2_geometry import (
        landmark_trunk_locations,
    )

    spec = reference_spec("driver")
    if align:
        spec = derive_full_body_v2_spec(
            spec, landmark_trunk_locations(spec), provenance="SwingLab driver"
        )
        raw = export_tree(spec)
        spec = align_wrist_zero_to_forearm_cuffs(spec)
        assert max(wrist_zero_to_cuff_deg(spec).values()) < 1e-5
    else:
        raw = manifest_bytes()
    native = NativeMujocoFullBodyModel(json.dumps(spec).encode())
    m, d = native.model, native.data
    names = [m.joint(i).name for i in range(m.njnt)]
    rng = np.random.default_rng(17966)
    samples = [m.qpos0, *rng.uniform(-0.6, 0.6, (12, m.nq))]
    poses = [dict(reversed(list(zip(names, q, strict=True)))) for q in samples]
    results = _browser(raw, poses, align=align)
    for q, result in zip(samples, results, strict=True):
        d.qpos[:] = q
        mj.mj_forward(m, d)
        for i in range(1, m.nbody):
            # Aligned native wrist bodies use new local axes. The viewer
            # retains original mesh binds. Check their physical sites below.
            if align and m.body(i).name.endswith(
                ("/Clubface Vector", "/RHandStandoff")
            ):
                np.testing.assert_allclose(
                    result["bodies"][m.body(i).name][12:15], d.xpos[i], atol=1e-10
                )
                continue
            _compare(result["bodies"][m.body(i).name], d.xpos[i], d.xmat[i])
        for name, site in native.metadata["frame_sites"].items():
            actual = d.site(site)
            _compare(result["frames"][name], actual.xpos, actual.xmat)


def _compare(values: list[float], xyz: np.ndarray, rotation: np.ndarray) -> None:
    world: np.ndarray = np.reshape(values, (4, 4), order="F")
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


FIT_RUNNER = """
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import {webcrypto} from 'node:crypto';
globalThis.THREE=createRequire(import.meta.url)('./src/apps/putting_studio/vendor/three.min.js');
if(!globalThis.crypto)globalThis.crypto=webcrypto;
const assets=JSON.parse(readFileSync(0,'utf8'));
// INSERT_FIT_MODULES
// Wrist angles carry no penalty away from the joint stops (PR 18552 review).
const rad=Math.PI/180;
for(const name of ['LWInputX','LWInputY','RWInputX','RWInputY']){
  const [lo,hi]=limits[name];
  for(const deg of [lo+3,lo/2,0,hi/2,hi-3])assert.equal(wristResidual(name,deg*rad),0);
  assert.ok(wristResidual(name,lo*rad)<0 && wristResidual(name,hi*rad)>0);
}
const ring=[new V(1,0,0),new V(0,1,0),new V(-1,0,0),new V(0,-1,0)];
const shrunken=ring.map(p=>p.clone().multiplyScalar(.25));
restoreRadius(shrunken,ring);
assert.ok(shrunken.every(p=>Math.abs(p.length()-1)<1e-10));
const gripProfile=[new V(.02,0,-1),new V(.01,0,1)];
const contact=gripContact(gripProfile);
const inside=contact(new V(.003,.004,0));
assert.ok(Math.abs(inside.length()-.015)<1e-9);
assert.deepEqual(contact(new V(.04,0,0)),new V(.04,0,0));
assert.deepEqual(contact(new V(.001,0,2)),new V(.001,0,2));
const model=fk(seed);
const frame=Object.fromEntries(['Hip','tibia_l','tibia_r','talus_l','talus_r'].map(key=>
  [key,(model.frames[key]||model.bodies[key]).slice(12,15).map(x=>2*x)]));
const normalize=normalizer([frame,{},frame]);
assert.ok(Math.abs(normalize.scale-.5)<1e-10);
const address={Hip:[0,0,.86],Head:[.26,0,1.5],LW:[.43,.045,.87],RW:[.46,-.04,.82],
  tibia_l:[.16,.19,.47],tibia_r:[.16,-.19,.47],talus_l:[.07,.24,.09],talus_r:[.07,-.24,.09],
  Clubhead:[1.12,0,.06]};
const fit=fitFrame(address,normalizer([address]),seed,24,true);
assert.ok(fit.gapM<.002 && fit.twistRad<Math.PI/180);
assert.ok(fit.clubErrorM>0 && Math.abs(fit.segments.Clubhead-fit.clubErrorM)<1e-10);
const {LW,...trailOnly}=address;
const sample={...address,Clubhead:[.43,.045,.12]};
const n=normalizer([sample,address,sample]);
assert.ok(Math.abs(n.implement.length-.75*n.scale)<1e-10);
const resized=fk(seed,n.implement).frames;
const point=m=>new THREE.Vector3(...m.slice(12,15));
assert.ok(Math.abs(point(resized.LW).distanceTo(point(resized.Clubhead))-n.implement.length)<1e-9);
assert.deepEqual(resized.Grip,model.frames.Grip);
assert.ok(normalizer([trailOnly]).implement.key==='RW');
assert.equal(normalizer([frame]).implement,undefined);
assert.deepEqual(cuffLoop([[1,2],[3,1],[2,3]]),[1,2,3]);
assert.throws(()=>cuffLoop([[1,2],[2,3]]),/cuff/);
assert.match(fit.label,/Club adjusted.*face inferred.*wrists prior-dominated/);
for(const name of ['LWInputX','LWInputY','RWInputX','RWInputY']){
  const [lo,hi]=limits[name],angle=fit.pose[name]*180/Math.PI;
  assert.ok(angle>=lo-1e-10 && angle<=hi+1e-10);
}
assert.deepEqual(fitFrame({},normalize,fit.pose,4,true).pose,fit.pose);

// A known lead wrist angle is recovered from markers and face corners.
const base=fitFrame(address,normalizer([address]),seed,24,true).pose;
function recloseTrailArm(pose){
  const arm=jointNames.filter(k=>/^R(Scap|S|E|F|W)/.test(k));
  const gap=()=>{
    const [a,b]=weldSites(fk(pose).bodies).map(m=>m.elements);
    return [0,1,2,4,5,6,8,9,10,12,13,14].map(i=>a[i]-b[i]);
  };
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
  for(let it=0;it<80;it++){
    const r=gap();
    const jac=arm.map(k=>{
      const old=pose[k];pose[k]+=1e-6;const v=gap();pose[k]=old;
      return v.map((x,j)=>(x-r[j])/1e-6);
    });
    const a=jac.map((v,i)=>[...jac.map((w,j)=>dot(v,w)+(i===j?1e-5:0)),-dot(v,r)]);
    for(let i=0;i<a.length;i++)for(let j=i+1;j<a.length;j++){
      const f=a[j][i]/a[i][i];
      for(let k=i;k<=a.length;k++)a[j][k]-=f*a[i][k];
    }
    const d=[];
    for(let i=a.length-1;i>=0;i--){
      let t=a[i][a.length];for(let j=i+1;j<a.length;j++)t-=a[i][j]*d[j];
      d[i]=t/a[i][i];
    }
    arm.forEach((k,j)=>{
      const [lo,hi]=limits[k]||[-Infinity,Infinity];
      pose[k]=THREE.MathUtils.clamp(pose[k]+d[j],lo*rad,hi*rad);
    });
  }
  assert.ok(Math.hypot(...gap().slice(9))<1e-4);
}
function wristCapture(deg){
  const truth={...base,LWInputX:deg*rad};
  recloseTrailArm(truth);
  const world=fk(truth),head=new M().fromArray(world.frames.Clubhead);
  const capture=Object.fromEntries(['Hip','LS','LE','LW','Head','Clubhead'].map(k=>
    [k,(world.frames[k]||world.bodies[k]).slice(12,15)]));
  const n=vec(faceAxis).transformDirection(head);
  const u=new V(1,0,0).cross(n).normalize(),v=n.clone().cross(u);
  capture.cornerA=capture.Clubhead;
  capture.cornerB=vec(capture.cornerA).addScaledVector(u,.05).toArray();
  capture.cornerC=vec(capture.cornerA).addScaledVector(v,.05).toArray();
  return {truth,capture};
}
for(const deg of [-30,-25,18]){
  const {truth,capture}=wristCapture(deg);
  const found=solveFrame(capture,p=>p,truth,60,true);
  assert.ok(Math.abs(found.pose.LWInputX/rad-deg)<1,deg+' fitted '+found.pose.LWInputX/rad);
  assert.doesNotMatch(found.label,/joint limit/);
}
// A wrist resting on a stop is disclosed rather than hidden.
const stopped=wristCapture(-35);
assert.match(solveFrame(stopped.capture,p=>p,stopped.truth,60,true).label,/Wrist at joint limit/);

// Reach outside the physical range keeps native geometry and says so.
for(const tip of [[.43,.045,.40],[3,0,.06],[1120,0,60]]){
  const bad={...address,Clubhead:tip};
  const norm=normalizer([bad]);
  assert.equal(norm.implement,undefined);
  assert.match(fitFrame(bad,norm,seed,4,true).label,
    /Club native \\(inferred reach [\\d.]+ m outside 0\\.60-1\\.30 m, tip discrepancy \\d+ mm\\)/);
}

const partial=fitFrame(trailOnly,normalizer([address]),fit.pose,4,true);
assert.match(partial.label,/Club adjusted/);
assert.ok(!('LW' in partial.segments));
assert.ok(partial.gapM<.002);
"""


def test_canonical_fit_scale_and_closure() -> None:
    from src.engines.physics_engines.mujoco.python.full_body_model import (
        NativeMujocoFullBodyModel,
    )
    from src.engines.physics_engines.mujoco.python.swinglab_manifest import export_tree
    from src.shared.python.motion_matching.full_body_v2 import (
        derive_full_body_v2_spec,
        v2_trunk_ranges_deg,
    )
    from src.shared.python.motion_matching.full_body_v2_geometry import (
        landmark_trunk_locations,
    )

    spec = reference_spec("driver")
    spec = derive_full_body_v2_spec(
        spec, landmark_trunk_locations(spec), provenance="SwingLab driver"
    )
    raw = export_tree(spec)
    m = NativeMujocoFullBodyModel(json.dumps(spec).encode()).model
    closure = [
        {
            "body": m.body(m.site_bodyid[i]).name,
            "pos": m.site_pos[i].tolist(),
            "quat": m.site_quat[i].tolist(),
        }
        for i in m.eq_obj1id.tolist() + m.eq_obj2id.tolist()
    ]
    assets = [
        raw.decode(),
        hashlib.sha256(raw).hexdigest(),
        spec["coordinate_ranges_deg"] | v2_trunk_ranges_deg(),
        closure,
        [],
        [1, 0, 0],
    ]
    root = Path(__file__).resolve().parents[3]
    viewer = root / "src/motion_capture/swinglab_viewer"
    sources = "\n".join(
        line
        for name in ("kinematics", "capture", "fit")
        for line in (viewer / f"{name}.mjs").read_text(encoding="utf8").splitlines()
        if not line.startswith("import ")
    )
    code = FIT_RUNNER.replace("// INSERT_FIT_MODULES", sources)
    node = shutil.which("node")
    assert node
    result = subprocess.run(
        [node, "--input-type=module", "-e", code],
        input=json.dumps(assets),
        cwd=root,
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert result.returncode == 0, result.stderr
