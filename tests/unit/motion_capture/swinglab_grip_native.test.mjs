/** Synthetic native admission; optional engine dependencies remain optional. */
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync,mkdtempSync,rmSync} from 'node:fs';
import {spawnSync} from 'node:child_process';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {runInNewContext} from 'node:vm';
import {createGripRig,defaultGrip,validateGrip,planeDirection} from '../../../src/motion_capture/swinglab_viewer/grip.mjs';
const gripSource=name=>readFileSync(new URL('../../../src/motion_capture/swinglab_viewer/'+name,import.meta.url),'utf8');

test('native wrists and forearms re-solve within bounds and reset deterministically',async t=>{
  let assets;
  if(process.env.SWINGLAB_GRIP_ASSETS) assets=JSON.parse(readFileSync(process.env.SWINGLAB_GRIP_ASSETS,'utf8'));
  else {
    const cwd=fileURLToPath(new URL('../../../',import.meta.url)), python=process.env.PYTHON||'python3';
    const probe=spawnSync(python,['-c','import mujoco, numpy, scipy, pyproj'],{cwd,encoding:'utf8',windowsHide:true});
    if(probe.status!==0){t.skip('Optional native scientific dependencies are unavailable');return;}
    const dir=mkdtempSync(join(tmpdir(),'swinglab-grip-')), html=join(dir,'native.html');
    try {
      const build=spawnSync(python,['-m','src.motion_capture.swinglab_viewer.canonical',html],{cwd,encoding:'utf8',windowsHide:true});
      assert.equal(build.status,0,build.stderr);
      assets=JSON.parse(readFileSync(html,'utf8').split('const assets=')[1].split(';\n')[0]);
    } finally {rmSync(dir,{recursive:true,force:true});}
  }
  const ctx={};
  runInNewContext(readFileSync(new URL('../../../src/apps/putting_studio/vendor/three.min.js',import.meta.url),'utf8'),ctx);
  const AsyncFunction=Object.getPrototypeOf(async function(){}).constructor;
  const model=await new AsyncFunction('assets','THREE','createGripRig','defaultGrip','validateGrip','planeDirection','mean',
    gripSource('kinematics.mjs').replaceAll('export ','')+gripSource('fit.mjs')+';return {fitGripFrame,gripRig,seed,limits,normalizer,mixFittedPose,sparseRaisedWrist,surfaceOffset,fitFrame};'
  )(assets,ctx.THREE,createGripRig,defaultGrip,validateGrip,planeDirection,(a,b)=>a.map((v,i)=>(v+b[i])/2));
  for(const side of ['L','R']) {
    const sample={surfaceMarkers:{[side+'E']:[side+'UprArm']}};
    assert.equal(model.surfaceOffset(sample,side+'E'),undefined,'uncalibrated upper-arm samples keep the original joint target');
  }
  const failed=model.fitFrame({},p=>p,model.seed,0,true);
  assert.ok(failed.gapM>.002,'the synthetic open seed fails the existing closure check');
  assert.equal(failed.failedQualityCheck,true);
  assert.match(failed.label,/Grip closure unresolved/);
  const marker={Hip:[0,0,.86],Head:[.26,0,1.5],LW:[.43,.045,.87],RW:[.46,-.04,.82],
    tibia_l:[.16,.19,.47],tibia_r:[.16,-.19,.47],talus_l:[.07,.24,.09],talus_r:[.07,-.24,.09],Clubhead:[1.12,0,.06]};
  const stance={...marker,cornerA:[0,0,0],cornerB:[0,0,1],cornerC:[0,1,0]};
  const {normalize,toDisplay}=model.normalizer([stance]);
  assert.equal(normalize.sign,-1);
  assert.ok(new ctx.THREE.Vector3(...normalize(marker.LW)).applyMatrix4(toDisplay)
    .distanceTo(new ctx.THREE.Vector3(...marker.LW))<1e-9);
  const aligned=model.fitGripFrame(stance,normalize,model.seed,24,true,defaultGrip());
  assert.ok(aligned.gapM<.002);
  assert.equal(aligned.failedQualityCheck,false);
  const sparse={...marker,LE:[.3,.25,1.3],RE:[.4,-.1,1.3],LW:[.4,.2,1.5]};
  delete sparse.RW;
  assert.ok(model.sparseRaisedWrist(sparse,normalize,true));
  assert.ok(!model.sparseRaisedWrist({...sparse,RW:marker.RW},normalize,true));
  const raised=model.fitGripFrame(sparse,normalize,model.seed,24,true,defaultGrip());
  assert.ok(raised.gapM<=.002);
  // A short measured reach must still influence the fixed driver's endpoint.
  const short={...sparse,Clubhead:[.65,.1,.85]};
  const seated=model.fitGripFrame(short,normalize,model.seed,24,true,defaultGrip());
  assert.ok(seated.gapM<=.002);
  assert.match(seated.label,/tip discrepancy/);
  assert.ok(seated.clubErrorM<.42, String(seated.clubErrorM));
  const hybrid=model.mixFittedPose(aligned.pose,raised.pose);
  for(const k of ['HipInputZ','NeckInputX','hip_flexion_l','thoracic_flexion'])
    assert.equal(hybrid[k],aligned.pose[k]);
  for(const k of ['LScapInputX','RSInputZ','LEInput','RFInput','LWInputX','shaft_bend_z_3'])
    assert.equal(hybrid[k],raised.pose[k]);
  assert.deepEqual(model.mixFittedPose(raised.pose,raised.pose),raised.pose);
  const copy=JSON.stringify(marker), neutral=model.fitGripFrame(marker,p=>p,model.seed,40,true,defaultGrip());
  const settings={...defaultGrip(),lead:15,trail:-15,club:20};
  const changed=model.fitGripFrame(marker,p=>p,model.seed,40,true,settings);
  assert.equal(JSON.stringify(marker),copy);
  for(const side of ['L','R']) assert.ok(['FInput','WInputX','WInputY'].some(s=>Math.abs(changed.pose[side+s]-neutral.pose[side+s])>1e-3));
  for(const [k,[lo,hi]] of Object.entries(model.limits)) if(k in changed.pose) {
    assert.ok(changed.pose[k]>=lo*Math.PI/180-1e-9,k+' lower');
    assert.ok(changed.pose[k]<=hi*Math.PI/180+1e-9,k+' upper');
  }
  const oldWorld=model.gripRig.evaluate(neutral.pose,defaultGrip()), newWorld=model.gripRig.evaluate(changed.pose,settings);
  const face=w=>new ctx.THREE.Vector3(...assets[5]).transformDirection(new ctx.THREE.Matrix4().fromArray(w.frames.Clubhead));
  assert.ok(face(oldWorld).angleTo(face(newWorld))*180/Math.PI>10,'club rotation changes the fitted face');
  assert.match(changed.label,/adjusted by user/);
  assert.deepEqual(model.fitGripFrame(marker,p=>p,model.seed,40,true,defaultGrip()).pose,neutral.pose);
});
