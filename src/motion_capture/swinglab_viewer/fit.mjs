const [raw,pin,limits,closure,layers,faceAxis]=assets, nativeFK=await loadKinematics(raw,pin);
const gripRig=createGripRig(THREE,JSON.parse(raw),nativeFK);
let activeGrip=defaultGrip();
const fk=pose=>gripRig.evaluate(pose,activeGrip);
const V=THREE.Vector3, M=THREE.Matrix4;
const jointNames=JSON.parse(raw).bodies.flatMap(b=>b.joints.map(j=>j.name));
const weld=closure.map(c=>[c.body,placement(c)]);
const initial={TranslationInputZ:.88,HipInputY:.3,lumbar_flexion:.12,thoracic_flexion:.15,LSInputY:.95,RSInputY:.95,
  LEInput:-.35,REInput:-.4,LFInput:.85,RFInput:-.55,LWInputX:-.65,LWInputY:.6,RWInputX:-.5,RWInputY:-.6,
  hip_flexion_r:.58,hip_flexion_l:.58,knee_angle_l:-.42,knee_angle_r:-.42,ankle_angle_l:.14,ankle_angle_r:.14};
const seed=Object.fromEntries(jointNames.map(k=>[k,initial[k]||0]));
const vec=p=>new V().fromArray(p);
function normalizer(frames){
  const f=frames.find(p=>p.talus_l&&p.talus_r&&p.Hip);
  if(!f)throw Error('Cannot identify stance and pelvis');
  const base=vec(mean(f.talus_l,f.talus_r)), vertical=vec(f.Head||f.Hip).sub(base);
  const up=['x','y','z'].sort((a,b)=>Math.abs(vertical[b])-Math.abs(vertical[a]))[0];
  const z=new V();z[up]=Math.sign(vertical[up]);
  const x=vec(f.talus_l).sub(vec(f.talus_r)).cross(z).normalize(),y=z.clone().cross(x);
  if(!x.length()||vertical.length()<.3)throw Error('Invalid stance');
  const toDisplay=new M().makeBasis(x,y,z).setPosition(base.addScaledVector(z,-.085));
  const inverse=toDisplay.clone().invert();
  return {toDisplay, normalize:p=>vec(p).applyMatrix4(inverse).toArray()};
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
function fitFrame(frame,normalize,previous,iterations,club,faceTarget=null){
  const {cornerA,cornerB,cornerC,...landmarks}=frame;
  let normal;
  if(cornerA&&cornerB&&cornerC){
    const [a,b,c]=[cornerA,cornerB,cornerC].map(p=>vec(normalize(p)));
    normal=b.sub(a).cross(c.sub(a)).normalize();
    if(!normal.length())normal=null;
  }
  if(faceTarget)normal=faceTarget;
  const targets=Object.entries(landmarks).map(([key,p])=>[key,normalize(p)]);
  const pose={...previous};
  function errors(weighted){
    const {frames,bodies}=fk(pose),r=[];
    for(const [key,p] of targets){
      const m=frames[key]||bodies[key],w=weighted&&key==='Clubhead'?2:1;
      for(let i=0;i<3;i++)r.push(w*(m[12+i]-p[i]));
    }
    if(weighted){
      if(normal){
        const n=vec(faceAxis).transformDirection(new M().fromArray(frames.Clubhead));
        r.push(...(faceTarget?n.sub(normal):n.cross(normal)).multiplyScalar(.18).toArray());
      }
      const [a,b]=weld.map(([name,t],i)=>{
        const m=new M().fromArray(bodies[name]);
        if(i===1)m.multiply(gripRig.spin(-activeGrip.trail-activeGrip.club));
        return m.multiply(t).elements;
      });
      for(const i of [12,13,14,0,1,2,4,5,6,8,9,10])r.push((i>=12?8:.35)*(a[i]-b[i]));
    }
    return r;
  }
  for(let i=0;i<iterations&&targets.length;i++){
    const r=errors(true);
    const jac=jointNames.map(k=>{
      const old=pose[k];pose[k]+=.00001;const v=errors(true);pose[k]=old;
      return v.map((x,j)=>(x-r[j])*1e5);
    });
    const prior=jointNames.map(k=>seed[k]-pose[k]);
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
  const rms=targets.length?Math.round(1000*Math.hypot(...errors(false))/Math.sqrt(targets.length))+' mm RMS':'Gap · pose held';
  const source=!club?'No club data':normal?'Club fitted · face plane fitted':frame.Clubhead?'Club fitted · face inferred':'Club inferred';
  return {pose,club,label:rms+' · '+source+' · Joint centers inferred'};
}

/** Re-solve from the neutral fit, never accumulate edits into measured landmarks. */
function fitGripFrame(frame,normalize,previous,iterations,club,settings){
  settings=validateGrip(settings);
  activeGrip=defaultGrip();
  const neutral=fitFrame(frame,normalize,previous,iterations,club);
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
