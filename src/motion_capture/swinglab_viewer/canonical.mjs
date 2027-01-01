const host=document.querySelector('main'), renderer=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
host.append(renderer.domElement);
renderer.setPixelRatio(Math.min(devicePixelRatio,2));
scene.background=new THREE.Color(0xbdd3eb);
scene.add(new THREE.HemisphereLight(0xfffaff,0x9da7ae,.72));
const sun=new THREE.DirectionalLight(0xfff2df,.66);
sun.position.set(4,-3,6);scene.add(sun);
const floor=new THREE.Mesh(new THREE.PlaneGeometry(60,60),new THREE.MeshPhongMaterial({color:0x608358}));
floor.position.z=-.065;scene.add(floor);
renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;
sun.castShadow=floor.receiveShadow=true;sun.shadow.mapSize.set(1024,1024);
Object.assign(sun.shadow.camera,{left:-2,right:2,top:2,bottom:-2});sun.shadow.camera.updateProjectionMatrix();
sun.shadow.bias=-.0004;
const grid=new THREE.GridHelper(20,40,0x729269,0x729269);
grid.rotation.x=Math.PI/2;grid.position.z=floor.position.z+.001;scene.add(grid);
const draw=layers.map(([name,[color,specular,shine],verts,faces,bones])=>{
  const g=new THREE.BufferGeometry(), pos=new THREE.Float32BufferAttribute(verts.flat(),3);
  g.setAttribute('position',pos);g.setIndex(faces.flat());g.computeVertexNormals();
  const mesh=new THREE.Mesh(g,new THREE.MeshPhongMaterial({color:new THREE.Color(...color),shininess:128*shine,specular:new THREE.Color().setScalar(specular*.45),side:THREE.DoubleSide}));
  mesh.castShadow=true;mesh.matrixAutoUpdate=false;mesh.frustumCulled=false;scene.add(mesh);
  const parts=bones.map(([body,p,q,ids,w])=>{
    const local=placement({pos:p,quat:q.map(x=>x/Math.hypot(...q))});
    return {body,local:ids?local.invert():local,ids,w};
  });
  return (world,club)=>{
    mesh.visible=club||!/_shaft|_grip|_10_head/.test(name);
    if(parts[0].ids) pos.array.fill(0);
    for(const {body,local,ids,w} of parts){
      const mat=new M().fromArray(world[body]).multiply(local);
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
  const {pose,club,label}=sequence[i],world=fk(pose).bodies;
  draw.forEach(fn=>fn(world,club));seek.value=i;el('counter').textContent=(i+1)+' / '+sequence.length;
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
