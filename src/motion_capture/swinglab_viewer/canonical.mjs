// Keep digitized centres and face points in the same transforms as the
// measured tracks without adding synthetic channels to reports or exports.
function fitTracks(parsed){
  const frames=parsed.rows.map(row=>landmarks(parsed,row));
  const names=new Set(frames.flatMap(Object.keys));
  return Array.from(names,key=>{
    const valid=Uint8Array.from(frames,f=>Number(Boolean(f[key])));
    return {item:key,attachments:frames.map(f=>f.surfaceMarkers[key]),frames:frames.length,valid,
      status:valid.map(ok=>ok?FRAME_STATUS.TRACKED:FRAME_STATUS.DROPOUT),
      positions:Float32Array.from(frames.flatMap(f=>f[key]||[0,0,0]))};
  });
}
function fitTargets(points,i){
  const placed=points.filter(t=>isPlaced(t,i));
  const frame=Object.fromEntries(placed.map(t=>[t.item,trackPoint(t,i)]));
  const surfaceMarkers=Object.fromEntries(placed.map(t=>[t.item,t.attachments?.[i]]));
  return Object.defineProperty(frame,'surfaceMarkers',{value:surfaceMarkers});
}

// Fan the shared cut edges to each shoulder's moving centroid. Independent
// buffers keep cap normals out of the original skin and the full-body draw.
function shoulderCaps(arms,bodyFaces,side,mesh,figure){
  const edges=new Map(),key=(a,b)=>Math.min(a,b)*side.length+Math.max(a,b);
  function visit(indices,fn){
    for(let i=0;i<indices.length;i+=3)
      for(let j=0;j<3;j++)fn(indices[i+j],indices[i+(j+1)%3]);
  }
  if(!arms.length||!bodyFaces.length)return ()=>{};
  visit(bodyFaces,(a,b)=>edges.set(key(a,b),true));
  const rims=[[],[]];
  visit(arms,(a,b)=>{
    if(edges.has(key(a,b)))rims[(side[a]||side[b])>0?1:0].push([a,b]);
  });
  const pieces=rims.filter(r=>r.length).map(rim=>{
    const adjacent=new Map();
    for(const edge of rim)for(const id of edge){
      if(!adjacent.has(id))adjacent.set(id,[]);
      adjacent.get(id).push(edge[0]===id?edge[1]:edge[0]);
    }
    const g=new THREE.BufferGeometry();
    const points=new THREE.Float32BufferAttribute(new Float32Array(9*rim.length),3);
    g.setAttribute('position',points);
    const cap=new THREE.Mesh(g,new THREE.MeshPhongMaterial({color:mesh.material.color.clone(),side:THREE.DoubleSide}));
    cap.frustumCulled=false;
    figure.add(cap);
    return (part,pos)=>{
      cap.visible=part!=='both';
      if(!cap.visible)return;
      const center=new V(),v=new V();
      // Round the zig-zag seam only after skinning the isolated layer.
      for(let pass=0;pass<3;pass++){
        const smooth=[];
        for(const [i,neighbors] of adjacent){
          const p=new V().fromBufferAttribute(pos,i).multiplyScalar(neighbors.length);
          for(const j of neighbors)p.add(v.fromBufferAttribute(pos,j));
          smooth.push([i,p.divideScalar(2*neighbors.length)]);
        }
        for(const [i,p] of smooth)pos.setXYZ(i,p.x,p.y,p.z);
      }
      for(const [a,b] of rim)center.add(v.fromBufferAttribute(pos,a)).add(v.fromBufferAttribute(pos,b));
      center.divideScalar(2*rim.length);
      rim.forEach(([a,b],i)=>{
        points.copyAt(3*i,pos,b);points.copyAt(3*i+1,pos,a);
        points.setXYZ(3*i+2,center.x,center.y,center.z);
      });
      points.needsUpdate=true;g.computeVertexNormals();
    };
  });
  return (part,pos)=>pieces.forEach(update=>update(part,pos));
}

function createStudio(THREE,tracks,bounds,floor,reference=false){
  const object=new THREE.Group(),figure=new THREE.Group(),painters=[];
  const lights=reference?null:studioLights(THREE,object,bounds,floor);
  object.add(figure);
  const source=tracks[0].targets;
  let basis;
  try {basis=normalizer(Array.from({length:tracks[0].frames},(_,i)=>fitTargets(source,i)));}
  catch { /* Markers only without a usable stance. */ }
  if(basis)figure.applyMatrix4(basis.toDisplay);
  const hasClub=source.some(t=>['Clubhead','Grip'].includes(t.item));
  const cache=new Map();
  let layered=false,clocks=null;
  const hasTarget=key=>source.some(t=>t.item===key && t.valid.some(Boolean));
  const canMixPose=Boolean(basis && ['LE','RE'].every(hasTarget) && ['LW','RW'].some(hasTarget));
const draw=layers.map(([name,[color,specular,shine],verts,faces,bones])=>{
  const g=new THREE.BufferGeometry(), pos=new THREE.Float32BufferAttribute(verts.flat(),3);
  g.setAttribute('position',pos);g.setIndex(faces.flat());g.computeVertexNormals();
  const mesh=new THREE.Mesh(g,new THREE.MeshPhongMaterial({color:new THREE.Color(...color),shininess:128*shine,specular:new THREE.Color().setScalar(specular*.45),side:THREE.DoubleSide}));
  mesh.castShadow=true;mesh.matrixAutoUpdate=false;mesh.frustumCulled=false;figure.add(mesh);mesh.name=name;
  const parts=bones.map(([body,p,q,ids,w])=>{
    const local=placement({pos:p,quat:q.map(x=>x/Math.hypot(...q))});
    return {body,local:ids?local.invert():local,ids,w};
  });
  // Shared shirt and skin meshes span both layers. Partition triangles by
  // dominant bone influence, retaining every original skin weight.
  const side=new Int8Array(verts.length), strength=new Float32Array(verts.length);
  for(const {body,ids,w} of parts){
    const limb=body.split('/').at(-1);
    const s=/^(LUpperArm|LLowerForearm|Spherical Solid$|Clubface Vector)/.test(limb)?1:
      /^(RUpperArm|RLowerForearm|Spherical Solid1|RHandStandoff)/.test(limb)?-1:0;
    ids?.forEach((id,i)=>{if(w[i]>strength[id]){strength[id]=w[i];side[id]=s;}});
  }
  const accessory=/_shaft|_grip|_10_head|_hand|_cuff/.test(name);
  const arms=[],bodyFaces=[];
  for(const face of faces)(accessory||face.filter(i=>side[i]).length>=2?arms:bodyFaces).push(...face);
  const caps=shoulderCaps(arms,bodyFaces,side,mesh,figure);
  g.setIndex([...bodyFaces,...arms]);
  const original=mesh.material.color.clone();
  const colors=new THREE.Float32BufferAttribute(new Float32Array(verts.length*3),3);
  g.setAttribute('color',colors);
  mesh.material.vertexColors=true;
  painters.push((mode)=>{
    const c=new THREE.Color();
    for(let i=0;i<side.length;i++){
      const sign=side[i]||(/_lead_hand|_cuff_l|_l$/.test(name)?1:/_trail_hand|_cuff_r|_r$/.test(name)?-1:0);
      c.setHex(mode==='sides'&&sign?(sign>0?0x6084a0:0xb67860):0xffffff);
      colors.setXYZ(i,c.r,c.g,c.b);
    }
    colors.needsUpdate=true;
    mesh.material.color.copy(mode?new THREE.Color(0xffffff):original);
    if(reference)mesh.material.color.lerp(new THREE.Color(0xff528d),.72);
  });
  const hand=name.match(/_(lead|trail)_hand$/)?.[1];
  return (world,club,part,settings)=>{

    g.setDrawRange(part==='arms'?bodyFaces.length:0,part==='arms'?arms.length:part==='body'?bodyFaces.length:Infinity);
    mesh.visible=club||!/_shaft|_grip|_10_head/.test(name);
    if(parts[0].ids) pos.array.fill(0);
    for(const {body,local,ids,w} of parts){
      const mat=(hand?gripRig.handMatrix(world,hand,settings):new M().fromArray(world.bodies[body])).multiply(local);
      if(!ids){mesh.matrix.copy(mat);mesh.matrixWorldNeedsUpdate=true;return;}
      const v=new V();
      ids.forEach((id,i)=>{
        v.fromArray(verts[id]).applyMatrix4(mat).multiplyScalar(w[i]);
        pos.array[3*id]+=v.x;pos.array[3*id+1]+=v.y;pos.array[3*id+2]+=v.z;
      });
    }
    caps(part,pos);pos.needsUpdate=true;g.computeVertexNormals();
  };
});
  const paint=mode=>painters.forEach(fn=>fn(mode));
  paint(null);

  const nativeGrip=defaultGrip();
  let cachedSettings;
  function solve(points,i,settings){
    if(cachedSettings!==settings){cache.clear();cachedSettings=settings;}
    const frame=fitTargets(points,i);
    const key=points===source?i:JSON.stringify([frame,frame.surfaceMarkers]);
    let fit=cache.get(key);
    if(!fit){
      const prior=typeof key==='number'&&cache.get(i-1);
      fit=fitGripFrame(frame,basis.normalize,prior?.neutralPose||seed,prior?4:24,hasClub,settings);
      if(cache.size>=2048)cache.delete(cache.keys().next().value);
      cache.set(key,fit);
    }
    return {fit,world:gripRig.evaluate(fit.pose,settings)};
  }
  // Leave room above a raised driver for the provenance banner.
  const high=hasClub && basis && source.some(t=>t.item==='Clubhead' &&
    t.valid.some((ok,i)=>ok && basis.normalize(trackPoint(t,i))[2]>1.6));
  const framing=(distance,height)=>basis && {distance:distance/basis.normalize.scale,
    target:new V(.2,0,height).applyMatrix4(basis.toDisplay).toArray()};
  const home=framing(3.7,.96),wide=high?framing(5.1,1.4):home;
  const guides=reference?[]:['L','R'].map((side,i)=>{
    const geometry=new THREE.BufferGeometry();
    const material=new THREE.LineBasicMaterial({color:i?0xffbd76:0x70deff,depthTest:false,depthWrite:false,transparent:true});
    const line=new THREE.Line(geometry,material);
    line.visible=false;
    line.renderOrder=10;
    figure.add(line);
    return {line,side};
  });
  let drawn=null;
  return {object,figure,canMixPose,
    get home(){return layered?wide:home;},
    finishCenter:basis && new V(.2,0,1.02).applyMatrix4(basis.toDisplay),
    finishDistance:basis && 3.9/basis.normalize.scale,
    get mixed(){return Boolean(clocks && (clocks.body!==clocks.arms || $('isolate').value!=='both'));},
    setClocks(body,arms){
      if(!canMixPose || ![body,arms].every(i=>Number.isInteger(i) && i>=0 && i<tracks[0].frames))
        throw new RangeError('Invalid fitted pose clocks');
      clocks={body,arms};
    },
    faceAt(i,settings=gripSettings){
      if(!basis||!hasClub||!Number.isInteger(i))return null;
      const {world}=solve(source,i,settings);
      const normal=w=>vec(faceAxis).transformDirection(new M().fromArray(w.frames.Clubhead)).toArray();
      const target=vec(swing.axes?.target||[1,0,0]).transformDirection(basis.toDisplay.clone().invert()).toArray();

      return {angle:faceAngle(normal(world),target),
        roll:squareClub(normal(world),gripRig.shaftDirection(world),target)};
    },
    show(i){
      this.failedQualityCheck=false;
      figure.visible=Boolean(basis);
      if(!basis)return 'Markers only · stance unavailable';
      if(reference)for(const {material} of figure.children){
        material.transparent=!splitOn();
        material.opacity=splitOn()?1:.42;
        material.depthWrite=splitOn();
      }
      const settings=reference||!hasClub?nativeGrip:gripSettings;
      const part=layered?$('isolate').value:'both';
      const targets=tracks[0].targets;
      const bodyClock=clocks?.body??null,armsClock=clocks?.arms??null;
      if(drawn&&drawn.index===i&&drawn.part===part&&drawn.settings===settings&&drawn.targets===targets&&
        drawn.bodyClock===bodyClock&&drawn.armsClock===armsClock){
        this.failedQualityCheck=drawn.failedQualityCheck;
        this.chestYaw=drawn.chestYaw;this.armGuide=drawn.armGuide;this.armBounds=drawn.armBounds;
        return drawn.status;
      }
      const {fit,world}=solve(targets,bodyClock??i,settings);
      this.failedQualityCheck=fit.failedQualityCheck;
      let rendered=world;
      if(clocks && clocks.body!==clocks.arms){
        const armFit=solve(source,clocks.arms,settings).fit;
        this.failedQualityCheck ||= armFit.failedQualityCheck;
        const distal=armFit.pose;
        const pose=mixFittedPose(fit.pose,distal);
        rendered=gripRig.evaluate(pose,settings);
      }
      const at=k=>vec(rendered.frames[k].slice(12,15)).applyMatrix4(basis.toDisplay);
      const front=at('LS').sub(at('RS')).cross(at('Hub').sub(at('Hip')));
      this.chestYaw=Math.atan2(front.y,front.x);
      this.armGuide=!reference && !this.mixed && part==='both' && sparseRaisedWrist(
        fitTargets(targets,bodyClock??i),basis.normalize,hasClub);
      for(const {line,side} of guides){
        line.visible=this.armGuide;
        if(line.visible){
          line.geometry.setFromPoints(['S','E','W'].map(j=>vec(rendered.frames[side+j].slice(12,15))));
          line.geometry.computeBoundingSphere();
        }
      }
      this.armBounds=part==='arms'?new THREE.Box3().setFromPoints(
        ['LS','RS','LE','RE','LW','RW','Grip'].map(at)):null;
      draw.forEach(fn=>fn(rendered,fit.club,part,settings));
      const status=this.mixed?'Inferred 55-DOF Pose · Fitted clocks · Recorded markers hidden'+
          (part==='body'?' / Arms and club hidden':'')
        :'Inferred 55-DOF Pose · '+fit.label+(this.armGuide?' / Inferred arms (L blue, R amber)':'');
      drawn={index:i,part,settings,targets,bodyClock,armsClock,status,
        failedQualityCheck:this.failedQualityCheck,chestYaw:this.chestYaw,
        armGuide:this.armGuide,armBounds:this.armBounds};
      return status;
    },
    layers(enabled){layered=Boolean(enabled);clocks=null;},
    tint(enabled){paint(enabled?'sides':null);},
    setBackdrop({lighting,fairway}){
      lights.key.intensity=lighting.sunIntensity;
      lights.fill.intensity=lighting.hemisphereIntensity;
      lights.ground.visible=!fairway.visible;
    },
    dispose(){
      lights?.key.shadow.map?.dispose();
      object.traverse(child=>{child.geometry?.dispose();child.material?.dispose();});
    }
  };
}
