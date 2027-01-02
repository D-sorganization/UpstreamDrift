const [raw,pin,limits,closure,layers,faceAxis]=assets, nativeFK=await loadKinematics(raw,pin,{alignCuffs:true});
const V=THREE.Vector3, M=THREE.Matrix4, scene=new THREE.Scene(), camera=new THREE.PerspectiveCamera(36,1,.1,50);
const {bodies:fitBodies,fitMarkers,frames:fitSites}=JSON.parse(raw);
const jointNames=fitBodies.flatMap(b=>b.joints.map(j=>j.name));
const weld=closure.map(c=>[c.body,placement(c)]);
const initial={TranslationInputZ:.88,HipInputY:.3,lumbar_flexion:.12,thoracic_flexion:.15,LSInputY:.95,RSInputY:.95,
  LEInput:-.35,REInput:-.4,RWInputX:-10*Math.PI/180,
  hip_flexion_r:.58,hip_flexion_l:.58,knee_angle_l:-.42,knee_angle_r:-.42,ankle_angle_l:.14,ankle_angle_r:.14};
const seed=Object.fromEntries(jointNames.map(k=>[k,initial[k]||0]));
const vec=p=>new V().fromArray(p);
const reference=nativeFK(seed);
const links=fitBodies.filter(b=>b.name.includes('/Shaft Link ')).map(b=>b.name);
function shaftRoot(bodies){
  if(links.length!==4)throw Error('Expected four flexible shaft links');
  return vec(bodies[links[0]].slice(12,15));
}
function fk(pose,implement){
  const world=nativeFK(pose);
  if(implement){
    const root=shaftRoot(world.bodies);
    for(const mat of [world.frames.Clubhead,...links.map(k=>world.bodies[k])]){
      for(let j=0;j<3;j++)mat[12+j]+=(implement.ratio-1)*(mat[12+j]-root.getComponent(j));
    }
  }
  return world;
}
const xyz=k=>(reference.frames[k]||reference.bodies[k]).slice(12,15);
const wristLever=vec(xyz('Grip')).distanceTo(vec(xyz('LW')));
const closureLimitM=.002; // refit_gate_receipt.CLOSURE_TOL_MM
function weldSites(bodies){
  return weld.map(([name,t])=>new M().fromArray(bodies[name]).multiply(t));
}
function siteGap(a,b){
  return new V().setFromMatrixPosition(a).distanceTo(new V().setFromMatrixPosition(b));
}
function surfaceOffset(frame,key){
  const names=frame.surfaceMarkers?.[key];
  if(!names)return;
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
      if(length>0)ratios.push(chain(xyz('Hip'),xyz(k),xyz(a))/length);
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
    const neck=vec(normalize(mean(f.LS,f.RS))).add(vec(xyz('Head')).sub(vec(xyz('Hub'))));
    offsets.Head={body:'Head',offset:vec(normalize(f.Head)).sub(neck).toArray()};
  }
  // Transfer the trail wrist through the reference weld. Its seed arm
  // is open, so its world distance to the clubhead is not a club length.
  const [hand,grip]=weldSites(reference.bodies);
  const trail=vec(xyz('RW')).applyMatrix4(hand.invert()).applyMatrix4(grip);
  const head=vec(xyz('Clubhead'));
  const root=shaftRoot(reference.bodies),axis=head.clone().sub(root);
  const restarts=new WeakSet(frames.filter((_,i)=>i%10===0));
  let gripFit;
  for(const [key,origin] of [['Grip',vec(xyz('Grip'))],['LW',vec(xyz('LW'))],['RW',trail]]){
    const lengths=frames.filter(p=>p[key]&&p.Clubhead).map(p=>
      scale*vec(p[key]).distanceTo(vec(p.Clubhead))).filter(x=>x>0).sort((a,b)=>a-b);
    if(!lengths.length)continue;
    const length=(lengths[lengths.length>>1]+lengths[(lengths.length-1)>>1])/2;
    const d=root.clone().sub(origin),projection=d.dot(axis)/axis.length();
    const ratio=(Math.sqrt(length**2-d.lengthSq()+projection**2)-projection)/axis.length();
    if(ratio>0&&Number.isFinite(ratio)){
      if(key==='Grip'){
        gripFit={ratio,length};continue;
      }
      return Object.assign(normalize,{scale,offsets,restarts,implement:gripFit?{key:'Grip',length:gripFit.length,ratio:(gripFit.ratio+ratio)/2}:{length,ratio,key}});
    }
  }
  if(gripFit)return Object.assign(normalize,{scale,offsets,restarts,implement:{...gripFit,key:'Grip'}});
  return Object.assign(normalize,{scale,offsets});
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
const targetWeights={Clubhead:20,Grip:8,LE:10,RE:7,Head:9,Hip:5,LW:8,RW:7,LS:4,RS:4};
function fitFrame(frame,normalize,previous,iterations,club){
  const fit=trackFrame(frame,normalize,previous,iterations,club);
  // A contact with a stop can be a transient solver stall. Resume from
  // that pose with the same bounds and priors before accepting saturation.
  if(['LWInputX','RWInputX'].some(k=>limits[k].some(deg=>fit.pose[k]===deg*Math.PI/180))){
    const retry=solveFrame(frame,normalize,fit.pose,iterations,club,true);
    if(retry.gapM<=closureLimitM)return retry;
  }
  return fit;
}
function trackFrame(frame,normalize,previous,iterations,club){
  const warm=solveFrame(frame,normalize,previous,iterations,club);
  if(!normalize.implement||!frame.Clubhead)return warm;
  const score=r=>Math.hypot(...Object.values(r.segments),2*(r.segments.LE||0),2*(r.segments.RE||0),2*(r.segments.Grip||0),3*r.clubErrorM,40*r.gapM,4*r.twistRad);
  if(previous!==seed&&(score(warm)<.25||!normalize.restarts.has(frame)))return warm;

  const alternatives=[warm];
  for(const [LFInput,RFInput,LSInputZ,RSInputZ,LWInputY] of [
    [-1,1,1,-1,-1],[-1,-1,-1,1,-1],[-1,-1,-1,1,1]]){
    alternatives.push(solveFrame(frame,normalize,
      {...seed,LFInput,RFInput,LSInputZ,RSInputZ,LWInputY},40,club));
  }
  return alternatives.sort((a,b)=>score(a)-score(b))[0];
}
function worldHeight(p,m){
  return p.x*m[2]+p.y*m[6]+p.z*m[10]+m[14];
}
function lowestPoint(points,m){
  if(!points.length)throw Error('Empty support surface');
  let low=Infinity,point;
  for(const p of points){
    const z=worldHeight(p,m);
    if(z<low){low=z;point=p;}
  }
  return point;
}
function rigidSurface([,,vertices,,[[body,pos,quat]]]){
  const local=placement({pos,quat:quat.map(x=>x/Math.hypot(...quat))});
  return {body,points:vertices.map(p=>vec(p).applyMatrix4(local))};
}
const soles=layers.filter(([name])=>name.endsWith('_sole0')).map(rigidSurface);
const headLayer=layers.find(([name])=>name.endsWith('_10_head'));
const headSurface=headLayer&&rigidSurface(headLayer);
const headRadius=headSurface&&Math.max(...headSurface.points.map(p=>p.distanceTo(vec(fitSites.Clubhead.pos))));
// Correct only the leg chain. Recompute unweighted marker errors afterwards.
function supportFeet(pose){
  for(const side of ['l','r']){
    const parts=soles.filter(p=>p.body.endsWith('_'+side));
    if(!parts.length)continue;
    const keys=jointNames.filter(k=>k.endsWith('_'+side));
    let active;
    const height=(update=false)=>{
      const {bodies}=nativeFK(pose);
      if(update){
        let low=Infinity;
        for(const {points,body} of parts){
          const m=bodies[body];
          const p=lowestPoint(points,m),z=worldHeight(p,m);
          if(z<low){low=z;active={p,body};}
        }
      }
      return worldHeight(active.p,bodies[active.body]);
    };
    for(let pass=0;pass<24;pass++){
      const z=height(true);
      if(z>=0)break;
      const gradient=keys.map(k=>{
        const old=pose[k];pose[k]+=.00001;
        const slope=(height()-z)*1e5;pose[k]=old;
        const [lo,hi]=limits[k].map(d=>d*Math.PI/180);
        return (old>=hi&&slope>0)||(old<=lo&&slope<0)?0:slope;
      });
      const norm=Math.hypot(...gradient);
      if(norm<1e-8)break;
      const step=Math.min(.2,(1e-4-z)/norm);
      keys.forEach((k,i)=>{
        const [lo,hi]=limits[k].map(d=>d*Math.PI/180);
        pose[k]=THREE.MathUtils.clamp(pose[k]+gradient[i]*step/norm,lo,hi);
      });
    }
  }
}

function solveFrame(frame,normalize,previous,iterations,club,retry=false){
  const {cornerA,cornerB,cornerC,...landmarks}=frame;
  let normal;
  if(cornerA&&cornerB&&cornerC){
    const [a,b,c]=[cornerA,cornerB,cornerC].map(p=>vec(normalize(p)));
    normal=b.sub(a).cross(c.sub(a)).normalize();
    if(!normal.length())normal=null;
  }
  const targets=Object.entries(landmarks).map(([key,p])=>[key,normalize(p),surfaceOffset(frame,key)||normalize.offsets?.[key]]);
  const {implement}=normalize;
  // Without shoulders or grip the head sensor has no calibrated offset.
  const uncalibrated=!frame.LS&&!frame.RS&&!frame.Grip;
  const priorities=uncalibrated?{...targetWeights,Head:4,RE:16,LW:6,RW:6}:targetWeights;
  const pose={...previous};
  let closing=false,project=false;
  // Freeze the active support vertex during each finite-difference step.
  const tipTarget=targets.find(([key])=>key==='Clubhead');
  const nearGround=headSurface&&tipTarget&&Math.abs(tipTarget[1][2])<headRadius/2;
  let solePoint;
  function refreshHead(){
    const {body,points}=headSurface,m=fk(pose,implement).bodies[body];
    solePoint=lowestPoint(points,m).clone().addScaledVector(vec(fitSites.Clubhead.pos),(implement?.ratio??1)-1);
  }
  function errors(weighted){
    const {frames,bodies}=fk(pose,implement),r=[];
    for(const [key,p,site] of targets){
      const body=site?.body||key,offset=site?.offset;
      const m=frames[body]||bodies[body],w=weighted?(priorities[key]||1):1;
      for(let i=0;i<3;i++){
        const shift=offset?offset[0]*m[i]+offset[1]*m[4+i]+offset[2]*m[8+i]:0;
        r.push(w*(m[12+i]+shift-p[i]));
      }
    }
    if(weighted){
      for(const k of ['LWInputX','LWInputY','RWInputX','RWInputY'])r.push(wristResidual(k,pose[k])*(retry&&k.endsWith('X')?2:1));
      if(nearGround)r.push((closing?400:40)*worldHeight(solePoint,bodies[headSurface.body]));
      if(normal){
        const n=vec(faceAxis).transformDirection(new M().fromArray(frames.Clubhead));
        r.push(...n.cross(normal).multiplyScalar(.18).toArray());
      }
      if(project)r.length=0;
      const [a,b]=weldSites(bodies).map(m=>m.elements);
      for(const i of [12,13,14])r.push((closing?80:16)*(a[i]-b[i]));
      for(const i of [0,1,2,4,5,6,8,9,10])r.push((closing?8:.7)*(a[i]-b[i]));
    }
    return r;
  }
  // Finish with two stiff weld steps. Spend extra iterations only on
  // unresolved hand separation, with a finite cap for unreachable targets.
  for(let i=0;i<iterations+12&&targets.length;i++){
    project=i>=iterations+8;
    if(i>=iterations+2){
      const [a,b]=weldSites(fk(pose,implement).bodies);
      if(siteGap(a,b)<=closureLimitM)break;
    }
    closing=i>=iterations;
    if(nearGround)refreshHead();
    const r=errors(true);
    const jac=jointNames.map(k=>{
      if(project&&/^[LR]WInputX$/.test(k))return r.map(()=>0);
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
  if(targets.length)supportFeet(pose);
  const residual=errors(false);
  const segments=Object.fromEntries(targets.map(([key],j)=>[key,Math.hypot(...residual.slice(3*j,3*j+3))]));
  const final=fk(pose,implement);
  const [hand,grip]=weldSites(final.bodies);
  const gapM=siteGap(hand,grip);
  const rotation=m=>new THREE.Quaternion().setFromRotationMatrix(m);
  const twistRad=rotation(hand).angleTo(rotation(grip));
  const clubErrorM=frame.Clubhead?vec(normalize(frame.Clubhead)).distanceTo(vec(final.frames.Clubhead.slice(12,15))):null;
  const rms=targets.length?Math.round(1000*Math.hypot(...residual)/Math.sqrt(targets.length))+' mm target RMS':'Gap · pose held';
  const clubLabel=implement&&frame.Clubhead?
    'Club adjusted (inferred reach, tip discrepancy '+Math.round(1000*clubErrorM/normalize.scale)+' mm)':'Club fitted';
  const source=!club?'No club data':normal?clubLabel+' · face plane adjusted':frame.Clubhead?clubLabel+' · face inferred':'Club and face inferred';
  const warning=(gapM>closureLimitM?' · Grip closure unresolved':'')+
    (nearGround?' · Ground contact inferred':'');
  return {pose,club,implement,segments,gapM,twistRad,clubErrorM,label:rms+warning+' · '+source+' · Joint centers inferred · wrists prior-dominated'};
}
function cuffLoop(edges){
  const next=new Map(edges),ring=[];
  let id=edges[0]?.[0];
  while(next.has(id)){
    ring.push(id);
    const following=next.get(id);
    next.delete(id);id=following;
  }
  if(ring.length<3||ring.length!==edges.length||id!==ring[0])throw Error('Invalid wrist cuff');
  return ring;
}

function wristResidual(key,angle){
  const scale=key.endsWith('X') ? .16:Math.PI/4.4;
  return wristLever*angle*(1+(angle/scale)**4);
}

// Preserve the average cross section lost to Laplacian smoothing.
function restoreRadius(points,original){
  const center=ps=>ps.reduce((a,p)=>a.add(p),new V()).divideScalar(ps.length);
  const radius=(ps,c)=>Math.hypot(...ps.map(p=>p.distanceTo(c)));
  const c=center(points),r=radius(points,c);
  if(!r)throw Error('Collapsed wrist boundary');
  const scale=radius(original,center(original))/r;
  for(const p of points)p.sub(c).multiplyScalar(scale).add(c);
}

// Native grip vertices are a tapered cylinder along mesh-local Z.
function gripContact(vertices){
  const ends=[Infinity,-Infinity],radii=[0,0];
  for(const {z} of vertices){
    ends[0]=Math.min(ends[0],z);ends[1]=Math.max(ends[1],z);
  }
  if(!(ends[1]>ends[0]))throw Error('Missing grip span');
  for(const {x,y,z} of vertices){
    const i=z>(ends[0]+ends[1])/2?1:0;
    radii[i]=Math.max(radii[i],Math.hypot(x,y));
  }
  if(!radii.every(r=>r>0))throw Error('Missing grip rim');
  return p=>{
    const t=(p.z-ends[0])/(ends[1]-ends[0]),r=Math.hypot(p.x,p.y);
    const min=radii[0]+t*(radii[1]-radii[0]);
    if(t>=0&&t<=1&&r<min){
      if(!r)throw Error('Ambiguous grip contact');
      p.x*=min/r;p.y*=min/r;
    }
    return p;
  };
}

function relaxCuff(original,average,fraction){
  if(!(fraction>=0&&fraction<=1))throw Error('Invalid cuff depth');
  return average.clone().lerp(original,fraction**4);
}
