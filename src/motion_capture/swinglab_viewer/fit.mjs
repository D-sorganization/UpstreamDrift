const [raw,pin,limits,closure,layers,faceAxis]=assets, nativeFK=await loadKinematics(raw,pin,{alignCuffs:true});
const gripRig=createGripRig(THREE,JSON.parse(raw),nativeFK);
let activeGrip=defaultGrip();
const fk=pose=>gripRig.evaluate(pose,activeGrip);
const V=THREE.Vector3, M=THREE.Matrix4;
const {bodies:fitBodies,fitMarkers}=JSON.parse(raw);
const jointNames=fitBodies.flatMap(b=>b.joints.map(j=>j.name));
const weld=closure.map(c=>[c.body,placement(c)]);
const initial={TranslationInputZ:.88,HipInputY:.3,lumbar_flexion:.12,thoracic_flexion:.15,LSInputY:.95,RSInputY:.95,
  LEInput:-.35,REInput:-.4,RWInputX:-10*Math.PI/180,
  hip_flexion_r:.58,hip_flexion_l:.58,knee_angle_l:-.42,knee_angle_r:-.42,ankle_angle_l:.14,ankle_angle_r:.14};
const seed=Object.fromEntries(jointNames.map(k=>[k,initial[k]||0]));
const vec=p=>new V().fromArray(p);
const reference=fk(seed);
const seedPosition=k=>(reference.frames[k]||reference.bodies[k]).slice(12,15);
// Both scapulae descend from the thorax. Copy the whole distal chain,
// including the flexible shaft, to preserve the solved hand weld.
const distalJoints=jointNames.filter(k=>/^(?:[LR](?:Scap|S|E|F|W)Input|shaft_bend_)/.test(k));
function mixFittedPose(body,arms){
  const pose={...body};
  for(const joint of distalJoints)pose[joint]=arms[joint];
  return pose;
}
const wristLever=vec(seedPosition('Grip')).distanceTo(vec(seedPosition('LW')));
const closureLimitM=.002; // refit_gate_receipt.CLOSURE_TOL_MM
function weldSites(bodies){
  return weld.map(([name,t],i)=>{
    const m=new M().fromArray(bodies[name]);
    if(i===1)m.multiply(gripRig.spin(-activeGrip.trail-activeGrip.club));
    return m.multiply(t);
  });
}
function siteGap(a,b){
  return new V().setFromMatrixPosition(a).distanceTo(new V().setFromMatrixPosition(b));
}
function surfaceOffset(frame,key){
  const names=frame.surfaceMarkers?.[key];
  if(!names)return;
  // No calibrated attachment exists for a position-only upper-arm sample.
  // Keep its original joint-target comparison; do not invent a segment fraction.
  if(names.length===1 && names[0]===key[0]+'UprArm')return;
  const sites=names.map(name=>fitMarkers[name]);
  if(!sites.every(site=>site&&site.body===sites[0].body))throw Error('Missing marker attachment');
  return {body:sites[0].body,offset:mean(...sites.map(site=>site.offset_m))};
}
function normalizer(frames){
  const f=frames.find(p=>p.talus_l&&p.talus_r&&p.Hip);
  if(!f)throw Error('Cannot identify stance and pelvis');
  const base=vec(mean(f.talus_l,f.talus_r)), vertical=vec(f.Head||f.Hip).sub(base);
  const up=['x','y','z'].sort((a,b)=>Math.abs(vertical[b])-Math.abs(vertical[a]))[0];
  const z=new V();z[up]=Math.sign(vertical[up]);
  const x=vec(f.talus_l).sub(vec(f.talus_r)).cross(z).normalize(),y=z.clone().cross(x);
  if(!x.length()||vertical.length()<.3)throw Error('Invalid stance');
  // Match the bilateral leg chain once per capture. Use chain lengths
  // rather than standing height so flexion does not shorten the subject.
  const legs=['l','r'].map(side=>['tibia_'+side,'talus_'+side]);
  function chain(hip,knee,ankle){
    return vec(hip).distanceTo(vec(knee))+vec(knee).distanceTo(vec(ankle));
  }
  const ratios=[];
  for(const frame of frames){
    if(!frame.Hip)continue;
    const hip=vec(frame.Hip);
    const pelvis=surfaceOffset(frame,'Hip');
    if(pelvis){
      const [a,b,c]=pelvis.offset;
      hip.addScaledVector(x,-a).addScaledVector(y,-b).addScaledVector(z,-c);
    }
    for(const [k,a] of legs){
      if(!frame[k]||!frame[a])continue;
      const length=chain(hip.toArray(),frame[k],frame[a]);
      if(length>0)ratios.push(chain(seedPosition('Hip'),seedPosition(k),seedPosition(a))/length);
    }
  }
  ratios.sort((a,b)=>a-b);
  const mid=Math.floor(ratios.length/2);
  const scale=ratios.length?(ratios[mid]+ratios[Math.floor((ratios.length-1)/2)])/2:1;
  if(!Number.isFinite(scale)||scale<=0)throw Error('Invalid body scale');
  const normalize=p=>{
    const d=vec(p).sub(base).multiplyScalar(scale);
    return [x.dot(d),y.dot(d),z.dot(d)+.085];
  };
  // A single RW3 head sensor has no anatomical point definition. Calibrate
  // its offset at stance relative to the shoulder midpoint and neck pivot.
  const offsets={};
  if(f.Head&&!surfaceOffset(f,'Head')&&f.LS&&f.RS){
    const neck=vec(normalize(mean(f.LS,f.RS))).add(vec(seedPosition('Head')).sub(vec(seedPosition('Hub'))));
    offsets.Head={body:'Head',offset:vec(normalize(f.Head)).sub(neck).toArray()};
  }
  // Transfer the trail wrist through the reference weld. Its seed arm
  // is open, so its world distance to the clubhead is not a club length.
  const [hand,grip]=weldSites(reference.bodies);
  const trail=vec(seedPosition('RW')).applyMatrix4(hand.invert()).applyMatrix4(grip);
  const head=vec(seedPosition('Clubhead'));
  const reach={LW:head.distanceTo(vec(seedPosition('LW'))),RW:head.distanceTo(trail)};
  const winding=frames.map(p=>planeDirection(p.cornerA,p.cornerB,p.cornerC,1)).find(Boolean);
  normalize.sign=winding?.[0]<0?-1:1;
  const toDisplay=new M().makeBasis(x,y,z).scale(new V(1/scale,1/scale,1/scale))
    .setPosition(base.clone().addScaledVector(z,-.085/scale));
  return {normalize:Object.assign(normalize,{scale,offsets,reach}),toDisplay};
}

// Damped least squares. Solve the positive definite normal equations in place.
function step(jac,r,prior){
  const dot=(a,b)=>{let v=0;for(let i=0;i<a.length;i++)v+=a[i]*b[i];return v;};
  const a=jac.map((v,i)=>{
    const row=new Float64Array(jac.length+1);
    for(let j=i;j<jac.length;j++)row[j]=dot(v,jac[j]);
    const reg=jointNames[i].startsWith('shaft')?60:.004;
    row[i]+=.014+reg;row[jac.length]=-dot(v,r)+reg*prior[i];return row;
  });
  const n=a.length,delta=new Float64Array(n);
  for(let i=0;i<n;i++)for(let j=i+1;j<n;j++){
    const t=a[i][j]/a[i][i];
    for(let k=j;k<=n;k++)a[j][k]-=t*a[i][k];
  }
  for(let i=n-1;i>=0;i--){
    let t=a[i][n];for(let j=i+1;j<n;j++)t-=a[i][j]*delta[j];
    delta[i]=t/a[i][i];
  }
  return delta;
}
function sparseRaisedWrist(frame,normalize,club){
  return Boolean(club && frame.Hip && frame.LE && frame.RE && !frame.LS && !frame.RS &&
    Boolean(frame.LW)!==Boolean(frame.RW) && normalize(frame.LW||frame.RW)[2]>normalize(frame.Hip)[2]);
}

function fitFrame(frame,normalize,previous,iterations,club,faceTarget=null){
  const {cornerA,cornerB,cornerC,...landmarks}=frame;
  const plane=cornerA&&cornerB&&cornerC&&planeDirection(normalize(cornerA),normalize(cornerB),normalize(cornerC),normalize.sign);
  const normal=faceTarget||(plane&&vec(plane));
  const targets=Object.entries(landmarks).map(([key,p])=>[key,normalize(p),surfaceOffset(frame,key)||normalize.offsets?.[key]]);
  // Retarget the observed club direction to the fixed driver instead of
  // shrinking the club with the skeleton or assuming a particular club length.
  let adjustedClub=false;
  const anchor=frame.LW?'LW':'RW';
  const reach=normalize.reach?.[anchor];
  if(reach&&frame[anchor]&&frame.Clubhead){
    const wrist=vec(normalize(frame[anchor]));
    const tip=targets.find(([key])=>key==='Clubhead');
    const direction=vec(tip[1]).sub(wrist);
    if(direction.length()){
      direction.setLength(reach);
      // The canonical ground datum is z=0. Preserve azimuth and reach
      // when a shorter implement would drive the fitted head below it.
      if(wrist.z>0&&wrist.z+direction.z<0&&Math.hypot(direction.x,direction.y)>0){
        direction.z=0;
        direction.setLength(Math.sqrt(reach**2-wrist.z**2));
        direction.z=-wrist.z;
      }
      tip[1]=wrist.add(direction).toArray();
      adjustedClub=true;
    }
  }
  const pose={...previous};
  if(previous===seed && frame.LS && frame.RS){
    const line=vec(normalize(frame.LS)).sub(vec(normalize(frame.RS)));
    const yaw=Math.atan2(-line.x,line.y);
    pose.HipInputZ=yaw*.5;
    pose.thoracic_axial_rotation=THREE.MathUtils.clamp(yaw*.5,-.85,.85);
  }
  const highSparse=sparseRaisedWrist(frame,normalize,club);
  // Keep the direction-retargeted driver, but constrain it to the original
  // observation too when a single wrist leaves the seating ambiguous.
  const measured=highSparse&&adjustedClub?normalize(frame.Clubhead):null;
  const radius=vec(seedPosition('LS')).distanceTo(vec(seedPosition('RS')))/2;
  let closing=false,project=false;
  function errors(weighted){
    const {frames,bodies}=fk(pose),r=[];
    for(const [key,p,site] of targets){
      const body=site?.body||key,offset=site?.offset;
      const m=frames[body]||bodies[body];
      const w=!weighted?1:key==='Clubhead'?2:measured&&key===anchor?1.5:1;
      for(let i=0;i<3;i++){
        const shift=offset?offset[0]*m[i]+offset[1]*m[4+i]+offset[2]*m[8+i]:0;
        const point=m[12+i]+shift;
        r.push(w*(point-p[i]));
      }
    }
    if(weighted){
      for(const k of ['LWInputX','LWInputY','RWInputX','RWInputY'])r.push((k.endsWith('X') ? .75 : wristLever)*pose[k]);
      if(normal){
        const n=vec(faceAxis).transformDirection(new M().fromArray(frames.Clubhead));
        const axis=vec(gripRig.shaftDirection({bodies}));
        const radial=v=>v.clone().addScaledVector(axis,-axis.dot(v)).normalize();
        r.push(...radial(n).sub(radial(normal)).multiplyScalar(.85).toArray());
      }
      if(measured)for(let i=0;i<3;i++)r.push(1.5*(frames.Clubhead[12+i]-measured[i]));
      if(highSparse){
        // Sparse arm sensors can admit a lower residual through the rib cage.
        // Penalize forearm and shaft intrusion into a capsule on the trunk.
        const point=k=>vec(frames[k].slice(12,15));
        const hub=point('Hub'),trunk=new THREE.Line3(hub,point('Hip'));
        const front=point('LS').sub(point('RS')).cross(hub.clone().sub(point('Hip'))).normalize();
        for(const k of ['LW','RW','LE','RE']){
          const depth=front.dot(point(k).sub(hub));
          r.push(3*Math.max(0,(k.endsWith('W')?radius:0)-depth));
        }
        for(const [a,b] of [['LE','LW'],['RE','RW'],['Grip','Clubhead']]){
          const start=point(a),end=point(b);
          for(const fraction of [0,.25,.5,.75,1]){
            const p=start.clone().lerp(end,fraction);
            r.push(4*Math.max(0,radius-trunk.closestPointToPoint(p,true,new V()).distanceTo(p)));
          }
        }
      }
      if(project)r.length=0;
      const [a,b]=weldSites(bodies).map(m=>m.elements);
      for(const i of [12,13,14])r.push((closing?40:8)*(a[i]-b[i]));
      for(const i of [0,1,2,4,5,6,8,9,10])r.push((closing?4:.35)*(a[i]-b[i]));
    }
    return r;
  }
  // Finish with two stiff weld steps. Spend extra iterations only on
  // unresolved hand separation, with a finite cap for unreachable targets.
  for(let i=0;i<iterations+12&&targets.length;i++){
    project=i>=iterations+8;
    if(i>=iterations+2){
      const [a,b]=weldSites(fk(pose).bodies);
      if(siteGap(a,b)<=closureLimitM)break;
    }
    closing=i>=iterations;
    const r=errors(true);
    const jac=jointNames.map(k=>{
      const old=pose[k];pose[k]+=.00001;const v=errors(true);pose[k]=old;
      return v.map((x,j)=>(x-r[j])*1e5);
    });
    const prior=jointNames.map(k=>project?0:seed[k]-pose[k]);
    let delta=step(jac,r,prior);
    for(let pass=0;pass<4;pass++){
      let blocked=false;
      jointNames.forEach((k,j)=>{
        if(!limits[k])return;
        const bound=limits[k][delta[j]>0?1:0]*Math.PI/180;
        if(Math.abs(pose[k]-bound)<1e-7&&delta[j]){
          jac[j].fill(0);prior[j]=0;blocked=true;
        }
      });
      if(!blocked)break;
      delta=step(jac,r,prior);
    }
    const scale=Math.max(1,Math.hypot(...delta)/.6);
    const old={...pose};
    for(let t=1;t>=.0625;t/=2){
      jointNames.forEach((k,j)=>{
        const [lo,hi]=limits[k]||[-Infinity,Infinity];
        pose[k]=THREE.MathUtils.clamp(old[k]+t*delta[j]/scale,lo*Math.PI/180,hi*Math.PI/180);
      });
      if(Math.hypot(...errors(true))<=Math.hypot(...r))break;
      Object.assign(pose,old);
    }
  }
  const residual=errors(false);
  const segments=Object.fromEntries(targets.map(([key],j)=>[key,Math.hypot(...residual.slice(3*j,3*j+3))]));
  const final=fk(pose);
  const [hand,grip]=weldSites(final.bodies);
  const gapM=siteGap(hand,grip);
  const rotation=m=>new THREE.Quaternion().setFromRotationMatrix(m);
  const twistRad=rotation(hand).angleTo(rotation(grip));
  const clubErrorM=frame.Clubhead?vec(normalize(frame.Clubhead)).distanceTo(vec(final.frames.Clubhead.slice(12,15))):null;
  const rawDistances=targets.map(([key])=>vec(normalize(frame[key]))
    .distanceTo(vec((final.frames[key]||final.bodies[key]).slice(12,15))));
  const rawMm=1000*Math.hypot(...rawDistances)/(normalize.scale||1)/Math.sqrt(targets.length||1);
  const rms=targets.length?'Computed '+Math.round(1000*Math.hypot(...residual)/Math.sqrt(targets.length))+' mm target RMS · '+Math.round(rawMm)+' mm original landmark RMS':'Gap · pose held';
  const clubLabel=adjustedClub?
    'Club adjusted (tip discrepancy '+Math.round(1000*clubErrorM/normalize.scale)+' mm)':'Club fitted';
  const source=!club?'No club data':plane?clubLabel+' · face plane adjusted':frame.Clubhead?clubLabel+' · face inferred':'Club and face inferred';
  const failedQualityCheck=gapM>closureLimitM;
  const warning=failedQualityCheck?' · Grip closure unresolved':'';
  return {pose,club,segments,gapM,twistRad,clubErrorM,failedQualityCheck,label:rms+warning+' · '+source+' · Joint centers inferred · wrists prior-dominated'};
}

/** Re-solve from the neutral fit, never accumulate edits into measured landmarks. */
function fitGripFrame(frame,normalize,previous,iterations,club,settings){
  settings=validateGrip(settings);
  activeGrip=defaultGrip();
  let neutral=fitFrame(frame,normalize,previous,iterations,club);
  // With no shoulder line, try a flexed-elbow start. Paired raised
  // hands allow a turn seed from the bilateral upper-arm sensors.
  const paired=club && frame.LE && frame.RE && frame.Hip && frame.LW && frame.RW && !frame.LS && !frame.RS &&
    frame.surfaceMarkers?.LE?.[0]==='LUprArm' && frame.surfaceMarkers?.RE?.[0]==='RUprArm' &&
    Math.min(normalize(frame.LW)[2],normalize(frame.RW)[2])>normalize(frame.Hip)[2];
  if(paired || sparseRaisedWrist(frame,normalize,club)){
    const raised={...seed,LSInputX:1.5,RSInputX:-1.5,
      LSInputY:1.5,RSInputY:1.5,LEInput:-1.5,REInput:-1.5};
    if(paired){
      const offset=vec(normalize(frame.LE)).sub(vec(normalize(frame.RE)));
      const yaw=Math.atan2(-offset.x,offset.y);
      raised.HipInputZ=.6*yaw;
      raised.thoracic_axial_rotation=THREE.MathUtils.clamp(.4*yaw,-.85,.85);
    }
    const bent=fitFrame(frame,normalize,raised,36,club);
    const loss=fit=>Math.hypot(...Object.values(fit.segments));
    if(bent.gapM<=closureLimitM && (neutral.gapM>closureLimitM || loss(bent)<loss(neutral)))neutral=bent;
  }
  if(!club || !['lead','trail','club'].some(k=>settings[k]))return {...neutral,neutralPose:neutral.pose};
  const world=fk(neutral.pose);
  const target=vec(faceAxis).transformDirection(new M().fromArray(world.frames.Clubhead));
  target.applyAxisAngle(vec(gripRig.shaftDirection(world)),settings.club*Math.PI/180);
  activeGrip=settings;
  try{
    const fit=fitFrame(frame,normalize,neutral.pose,24,club,target);
    return {...fit,neutralPose:neutral.pose,label:fit.label+' · Face adjusted by user · Wrists/forearms adjusted (IK, unmeasured)'};
  }finally{activeGrip=defaultGrip();}
}
