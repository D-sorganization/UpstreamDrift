// Keep digitized centres and face points in the same transforms as the
// measured tracks without adding synthetic channels to reports or exports.
function fitTracks(parsed){
  const frames=parsed.rows.map(row=>landmarks(parsed,row));
  const names=new Set(frames.flatMap(Object.keys));
  return Array.from(names,key=>{
    const valid=Uint8Array.from(frames,f=>Number(Boolean(f[key])));
    return {item:key,frames:frames.length,valid,
      status:valid.map(ok=>ok?FRAME_STATUS.TRACKED:FRAME_STATUS.DROPOUT),
      positions:Float32Array.from(frames.flatMap(f=>f[key]||[0,0,0]))};
  });
}
function fitTargets(points,i){
  return Object.fromEntries(points.filter(t=>isPlaced(t,i)).map(t=>[t.item,trackPoint(t,i)]));
}

function createStudio(THREE,tracks,bounds,floor,reference=false){
  const object=new THREE.Group(),figure=new THREE.Group(),painters=[];
  const lights=reference?null:studioLights(THREE,object,bounds,floor);
  object.add(figure);
  const source=tracks[0].targets;
  let basis;
  for(let i=0;i<tracks[0].frames;i++){
    const f=fitTargets(source,i);
    if(!f.talus_l||!f.talus_r||!f.Hip)continue;
    try {basis=normalizer([f]);break;} catch { /* Try the next stance. */ }
  }
  if(basis)figure.applyMatrix4(basis.toDisplay);
  const hasClub=source.some(t=>['Clubhead','Grip'].includes(t.item));
  const cache=new Map();
  let layered=false;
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
    pos.needsUpdate=true;g.computeVertexNormals();
  };
});
  const paint=mode=>painters.forEach(fn=>fn(mode));
  paint(null);

  const nativeGrip=defaultGrip();
  let cachedSettings;
  function solve(points,i,settings){
    if(cachedSettings!==settings){cache.clear();cachedSettings=settings;}
    const frame=fitTargets(points,i);
    const key=points===source?i:JSON.stringify(frame);
    let fit=cache.get(key);
    if(!fit){
      const prior=typeof key==='number'&&cache.get(i-1);
      fit=fitGripFrame(frame,basis.normalize,prior?.neutralPose||seed,prior?4:24,hasClub,settings);
      if(cache.size>=2048)cache.delete(cache.keys().next().value);
      cache.set(key,fit);
    }
    return {fit,world:gripRig.evaluate(fit.pose,settings)};
  }
  let drawn=null;
  return {object,figure,
    faceAt(i,settings=gripSettings){
      if(!basis||!hasClub||!Number.isInteger(i))return null;
      const {world}=solve(source,i,settings);
      const normal=w=>vec(faceAxis).transformDirection(new M().fromArray(w.frames.Clubhead)).toArray();
      const target=vec(swing.axes?.target||[1,0,0]).transformDirection(basis.toDisplay.clone().invert()).toArray();

      return {angle:faceAngle(normal(world),target),
        roll:squareClub(normal(world),gripRig.shaftDirection(world),target)};
    },
    show(i){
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
      if(drawn&&drawn.index===i&&drawn.part===part&&drawn.settings===settings&&drawn.targets===targets){
        return drawn.status;
      }
      const {fit,world}=solve(targets,i,settings);
      draw.forEach(fn=>fn(world,fit.club,part,settings));
      const status='Inferred 55-DOF Pose · '+fit.label;
      drawn={index:i,part,settings,targets,status};
      return status;
    },
    layers(distal){layered=Boolean(distal);},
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
