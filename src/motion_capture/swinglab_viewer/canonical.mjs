const host=document.querySelector('main'), renderer=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
host.append(renderer.domElement);
renderer.setPixelRatio(Math.min(devicePixelRatio,2));
scene.background=new THREE.Color(0xbdd3eb);
scene.add(new THREE.HemisphereLight(0xfffaff,0x9da7ae,.72));
const sun=new THREE.DirectionalLight(0xfff2df,.66);
sun.position.set(4,-3,6);scene.add(sun);
const floor=new THREE.Mesh(new THREE.PlaneGeometry(60,60),new THREE.MeshPhongMaterial({color:0x608358}));
// The stance datum is 85 mm above the model ground plane.
floor.position.z=0;scene.add(floor);
renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;
sun.castShadow=floor.receiveShadow=true;sun.shadow.mapSize.set(1024,1024);
Object.assign(sun.shadow.camera,{left:-2,right:2,top:2,bottom:-2,near:1,far:14});sun.shadow.camera.updateProjectionMatrix();
sun.shadow.bias=-.0004;
const grid=new THREE.GridHelper(20,40,0x729269,0x729269);
grid.rotation.x=Math.PI/2;grid.position.z=floor.position.z+.001;scene.add(grid);
const surfaces=new Map();
const draw=layers.map(([name,[color,specular,shine],verts,faces,bones])=>{
  const g=new THREE.BufferGeometry(), pos=new THREE.Float32BufferAttribute(verts.flat(),3);
  g.setAttribute('position',pos);g.setIndex(faces.flat());g.computeVertexNormals();
  const mesh=new THREE.Mesh(g,new THREE.MeshPhongMaterial({color:new THREE.Color(...color),shininess:128*shine,specular:new THREE.Color().setScalar(specular*.45),side:THREE.DoubleSide}));
  mesh.castShadow=true;mesh.matrixAutoUpdate=false;mesh.frustumCulled=false;scene.add(mesh);
  const parts=bones.map(([body,p,q,ids,w])=>{
    const local=placement({pos:p,quat:q.map(x=>x/Math.hypot(...q))});
    return {body,local:ids?local.invert():local,ids,w};
  });
  surfaces.set(name,{mesh,pos,faces,parts});
  return (world,club,implement)=>{
    mesh.visible=club||!/_shaft|_grip|_10_head/.test(name);
    if(parts[0].ids) pos.array.fill(0);
    for(const {body,local,ids,w} of parts){
      const mat=new M().fromArray(world[body]).multiply(local);
      if(implement&&name.includes('_shaft_link')){
        mat.fromArray(world[body]).scale(new V(1,implement.ratio,1)).multiply(local);
      }
      if(implement&&name.endsWith('_head')&&body===links.at(-1)){
        const tip=fitSites.Clubhead.pos;
        const shifted=local.clone().setPosition(vec(local.elements.slice(12,15)).addScaledVector(vec(tip),implement.ratio-1));
        mat.fromArray(world[body]).multiply(shifted);
      }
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
// Join each open forearm boundary to the rim of the hand mesh cap.
function cuffBridge(side,body){
  const arm=surfaces.get('body_skin_skin'),hand=surfaces.get('visual_vmesh_0_'+side+'_hand');
  const ids=new Set(arm.parts.find(p=>p.body===body).ids),edges=new Map();
  for(const f of arm.faces)f.forEach((a,i)=>{
    const b=f[(i+1)%3];
    if(ids.has(a)&&ids.has(b)&&!edges.delete(b+','+a))edges.set(a+','+b,[a,b]);
  });
  const ring=cuffLoop([...edges.values()]),cap=hand.pos.count-1;
  const rim=cuffLoop(hand.faces.filter(f=>f.includes(cap)).map(f=>{
    const i=f.indexOf(cap);return [f[(i+1)%3],f[(i+2)%3]];
  }));
  hand.mesh.geometry.setIndex(hand.faces.filter(f=>!f.includes(cap)).flat());
  const geometry=new THREE.BufferGeometry(),n=ring.length,m=rim.length;
  const position=new THREE.Float32BufferAttribute(new Float32Array(3*(n+m)),3);
  geometry.setAttribute('position',position);geometry.setIndex(bridgeFaces(n,m));
  const mesh=new THREE.Mesh(geometry,arm.mesh.material);
  mesh.frustumCulled=false;scene.add(mesh);
  function band(surface,loop,depth){
    const neighbors=new Map();
    for(const face of surface.faces)for(const id of face){
      if(!neighbors.has(id))neighbors.set(id,new Set());
      for(const j of face)if(j!==id&&j!==cap)neighbors.get(id).add(j);
    }
    const active=new Map(loop.map(id=>[id,0]));
    for(let k=0;k<depth;k++)for(const id of [...active.keys()]){
      for(const j of neighbors.get(id))if(!active.has(j))active.set(j,(k+1)/depth);
    }
    return [...active].map(([id,f])=>[id,[...neighbors.get(id)],f]);
  }
  const forearm=band(arm,ring,4),palm=band(hand,rim,5);
  // Both hand meshes are bound to the club body. Resolve penetration
  // once in the handle frame, before storing the undeformed cuff.
  const grip=surfaces.get('visual_vmesh_0_grip');
  const [handle]=grip.parts,[binding]=hand.parts;
  if(handle.body!==binding.body)throw Error('Incompatible hand and grip frames');
  const toGrip=handle.local.clone().invert().multiply(binding.local);
  const toHand=toGrip.clone().invert();
  const contact=gripContact(Array.from({length:grip.pos.count},(_,i)=>new V().fromBufferAttribute(grip.pos,i)));
  for(let i=0;i<hand.pos.count;i++){
    const p=new V().fromBufferAttribute(hand.pos,i).applyMatrix4(toGrip);
    contact(p).applyMatrix4(toHand);
    hand.pos.setXYZ(i,p.x,p.y,p.z);
  }
  const rest=hand.pos.clone();
  return ()=>{
    const a=ring.map(i=>new V().fromBufferAttribute(arm.pos,i));
    const b=rim.map(id=>new V().fromBufferAttribute(rest,id).applyMatrix4(hand.mesh.matrix));
    // Minimize total squared seam length over both windings and cyclic offsets.
    let best=Infinity,indices;
    for(const sign of [-1,1])for(let j=0;j<m;j++){
      const at=i=>b[(j+sign*i+m)%m];
      const cost=a.reduce((sum,v,i)=>sum+v.distanceToSquared(at(Math.round(i*m/n))),0);
      if(cost<best){
        best=cost;indices=rim.map((_,i)=>rim[(j+sign*i+m)%m]);
      }
    }
    const inverse=hand.mesh.matrix.clone().invert();
    // Smooth across the seam and its adjacent skin in a common world frame.
    const skin=arm.pos,transform=hand.mesh.matrix;
    const left=new Map(forearm.map(([id])=>[id,new V().fromBufferAttribute(skin,id)]));
    const right=new Map(palm.map(([id])=>[id,new V().fromBufferAttribute(rest,id).applyMatrix4(transform)]));
    const bands=[...new Set(forearm.map(row=>row[2]))].filter(f=>f>0&&f<1)
      .map(f=>forearm.filter(row=>row[2]===f).map(([i])=>i));
    const pairs=ring.map((id,i)=>[id,indices[Math.round(i*m/n)%m]]);
    for(let pass=0;pass<16;pass++){
      const relax=(band,points,get)=>band.map(([id,adj,f])=>{
        const sum=new V();
        for(const j of adj)sum.add(points.get(j)||get(j));
        return [id,relaxCuff(get(id),sum.divideScalar(adj.length),f)];
      });
      const l=relax(forearm,left,j=>new V().fromBufferAttribute(skin,j));
      const r=relax(palm,right,j=>new V().fromBufferAttribute(rest,j).applyMatrix4(transform));
      for(const [id,p] of l)left.get(id).copy(p);
      for(const [id,p] of r)right.get(id).copy(p);
      for(const [i,j] of pairs){
        const mid=left.get(i).clone().lerp(right.get(j),.5);
        left.get(i).lerp(mid,.5);right.get(j).lerp(mid,.5);
      }
      for(const ids of bands)if(ids.length>2)restoreRadius(ids.map(i=>left.get(i)),ids.map(i=>new V().fromBufferAttribute(skin,i)));
      if(pass<13){
        restoreRadius(ring.map(i=>left.get(i)),a);
        restoreRadius(rim.map(i=>right.get(i)),b);
      }
    }
    left.forEach((v,i)=>skin.setXYZ(i,v.x,v.y,v.z));
    right.forEach((v,i)=>{
      const p=v.clone().applyMatrix4(inverse);
      hand.pos.setXYZ(i,p.x,p.y,p.z);
    });
    hand.pos.needsUpdate=true;hand.mesh.geometry.computeVertexNormals();
    arm.mesh.geometry.computeVertexNormals();
    [...ring.map(i=>left.get(i)),...indices.map(i=>right.get(i))].forEach((v,i)=>position.setXYZ(i,v.x,v.y,v.z));
    position.needsUpdate=true;geometry.computeVertexNormals();
  };
}
function bridgeFaces(n,m){
  const faces=[];
  for(let i=0,j=0;i<n||j<m;){
    if((i+1)*m<=(j+1)*n)faces.push(i%n,n+j%m,++i%n);
    else faces.push(i%n,n+j%m,n+(++j%m));
  }
  return faces;
}
const bridges=[cuffBridge('lead',closure[1].body),cuffBridge('trail',closure[0].body)];
let yaw=.18, distance=4.85, sequence=[],rate=120,playing=false;
const el=id=>document.getElementById(id), seek=el('seek');
function render(){
  const w=host.clientWidth,h=host.clientHeight;
  if(renderer.domElement.clientWidth!==w||renderer.domElement.clientHeight!==h)renderer.setSize(w,h);camera.aspect=w/h;camera.updateProjectionMatrix();
  camera.up.set(0,0,1);
  const r=distance*Math.max(1,1.06/camera.aspect);
  camera.position.set(r*Math.cos(yaw),r*Math.sin(yaw),1.55);camera.lookAt(0,0,1);
  renderer.render(scene,camera);
}
function show(i){
  if(!sequence.length)return;
  const {pose,club,label,implement}=sequence[i],world=fk(pose,implement).bodies;
  draw.forEach(fn=>fn(world,club,implement));bridges.forEach(fn=>fn());seek.value=i;el('counter').textContent=(i+1)+' / '+sequence.length;
  el('status').textContent=label;render();
}
host.onpointerdown=e=>host.setPointerCapture(e.pointerId);
host.onpointermove=e=>{if(host.hasPointerCapture(e.pointerId)){yaw-=e.movementX*.01;render();}};
host.onwheel=e=>{distance=Math.max(2,Math.min(10,distance+e.deltaY*.004));render();};
new ResizeObserver(render).observe(host);
function stop(){playing=false;el('play').textContent='Play';}
seek.oninput=()=>{stop();show(+seek.value);};
el('play').onclick=()=>{
  if(playing||!sequence.length)return stop();
  playing=true;el('play').textContent='Pause';
  const start=performance.now(),first=+seek.value===sequence.length-1?0:+seek.value;
  function tick(t){
    if(!playing)return;
    const i=first+Math.floor((t-start)*rate/4000);
    show(Math.min(i,sequence.length-1));
    if(i>=sequence.length-1)stop();else requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
};
showAddress();
function showAddress(){
  const address=fitFrame({Hip:[0,0,.86],Head:[.26,0,1.5],LW:[.43,.045,.87],RW:[.46,-.04,.82],
    tibia_l:[.16,.19,.47],tibia_r:[.16,-.19,.47],talus_l:[.07,.24,.09],talus_r:[.07,-.24,.09],Clubhead:[1.12,0,.06]},p=>p,seed,24,true);
  sequence=[{...address,label:'Open RW3 or C3D · Drag to orbit · Scroll to zoom'}];show(0);
}
async function openSwing(file){
  stop();if(!file)return;
  el('file').disabled=true;
  try{
    if(file.size>64*1024*1024)throw Error('File too large');
    const {frames,data}=readCapture(await file.arrayBuffer()),normalize=normalizer(frames);
    const club=frames.some(f=>f.Clubhead||f.Grip);
    rate=data.playbackRate;sequence=[];
    for(let i=0;i<frames.length;i++){
      sequence.push(fitFrame(frames[i],normalize,sequence.at(-1)?.pose||seed,i?4:24,club));
      if(i%20===0){
        seek.max=i;if(!i)show(0);
        el('counter').textContent='Fitting '+Math.round(100*i/frames.length)+'%';
        await new Promise(resolve=>setTimeout(resolve,0));
      }
    }
    seek.max=sequence.length-1;show(+seek.value);
  }catch(e){el('status').textContent=e.message;}
  finally{el('file').disabled=false;}
}
host.ondragover=e=>e.preventDefault();
host.ondrop=e=>{e.preventDefault();if(!el('file').disabled)openSwing(e.dataTransfer.files[0]);};
el('file').onchange=e=>openSwing(e.target.files[0]);
