import { digitizedPoints, markerKey } from './capture.mjs';
import { FRAME_STATUS } from './traces.mjs';

// Synthetic sensor X points along the shaft. Offsets here apply only to generated samples.
function demoClubRW3(text) {
  const points = [[-95,0,0],[0,0,0],[-3,4,3],[3,4,3],[3,12,12],[-3,12,12]];
  const line = points.flatMap(p=>[0,0,0,...p]).join('\t');
  return text.replace('[Data]', '[Digitize Points]\n'+line+'\n[Data]');
}

/** Display-only RW3 landmarks. Keep them out of the sensor list and exports. */
export function digitizedClub(data) {
  const index = data.items.indexOf('Club'), m = data.itemMap.Club;
  const line = data.extraSections?.['Digitize Points']?.[index];
  if (!line || !m || !data.unitScaleMeters) return [];
  const offsets = line.trim().split(/\s+/).slice(0,36).map(Number);
  // Zero offsets can locate either shaft endpoint, but denote unset face slots.
  for (let i=15;i+2<offsets.length;i+=6) {
    if (offsets.slice(i,i+3).every(v=>v===0)) offsets[i] = NaN;
  }
  const frames = data.rows.length;
  const tracks = Array.from({length:Math.floor(offsets.length/6)}, () => ({
    item:'Club', frames, valid:new Uint8Array(frames), positions:new Float32Array(frames*3),
    status:new Uint8Array(frames).fill(FRAME_STATUS.DROPOUT),
  }));
  data.rows.forEach((row,i) => {
    const p = [row[m.X],row[m.Y],row[m.Z]].map(x=>x*data.unitScaleMeters);
    const at = key => ['x','y','z'].map(c=>row[m[key+c]]);
    digitizedPoints(p,at,data.unitScaleMeters,offsets)?.forEach((v,k) => {
      if (!v.every(Number.isFinite)) return;
      tracks[k].positions.set(v,i*3);
      tracks[k].valid[i] = 1;
      tracks[k].status[i] = FRAME_STATUS.TRACKED;
    });
  });
  return tracks;
}

// Test in metres after replay transforms. Ignore sub-micrometre deviations
// from a line caused by storing transformed points in Float32 tracks.
function clubFaceCorners(face) {
  const corners = face.filter(Boolean);
  if (corners.length < 3) return [];
  const delta = p => p.map((v,i)=>v-corners[0][i]);
  const vectors = corners.map(delta);
  const [x,y,z] = vectors.reduce((a,b)=>Math.hypot(...a)>Math.hypot(...b) ? a : b);
  const limit = 1e-6 * Math.hypot(x,y,z);
  return vectors.some(([u,v,w])=>Math.hypot(y*w-z*v,z*u-x*w,x*v-y*u)>limit) ? corners : [];
}

/** Only join named endpoints. An extrapolated fitting target is never a measured head. */
export function clubSegments(tracks, frame) {
  const byName = new Map();
  for (const t of tracks) {
    const key = markerKey(t.item);
    byName.set(key,byName.has(key) ? null : t);
  }
  const sensor = byName.get('club');
  const read = t => t?.valid[frame] ? Array.from(t.positions.slice(frame*3,frame*3+3)) : null;
  const find = (...names) => read(names.map(n=>byName.get(n)).find(Boolean));
  const points = sensor?.valid[frame] && sensor.club?.length ? sensor.club.map(read) : null;
  const face = points ? points.slice(2) : ['golf_club_heel','golf_club_toe_top','golf_club_toe_bottom'].map(n=>find(n));
  const grip = points ? points[0] : find('club_grip','clubgrip','club_butt','clubbutt','wep1','club1','grip');
  const end = points ? points[1] : find('hosel','golf_club_heel','clubhead','club_head','clubtip','wep3','club3');
  const shaftEnd = end || (!points && find('club_shaft','clubshaft'));
  const shaft = grip && shaftEnd && grip.some((v,i)=>v!==shaftEnd[i]) ? [grip,shaftEnd] : [];
  const corners = clubFaceCorners(face);
  if (corners.length < 3) return {shaft, face:[], hosel:[]};
  // Connect to an actual landmark in capture space, independent of camera angle.
  const distance = p => Math.hypot(...p.map((v,i)=>v-end[i]));
  const heel = shaft.length && end ? corners.reduce((a,b)=>distance(a)<=distance(b) ? a : b) : null;
  return {shaft, face:corners, hosel:heel && distance(heel)>0 ? [end,heel] : []};
}

/** Stroke widths are illustrative. All vertices come from the current capture. */
export function createClubView(tracks, overlay, tint) {
  const material = color => new THREE.MeshBasicMaterial({color, ...tint, side:THREE.DoubleSide});
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(.009,.012,1,12),material(overlay?0xffb2d9:0xc7faff));
  const hosel = new THREE.Mesh(new THREE.CylinderGeometry(.009,.009,1,12),material(overlay?0xffb2d9:0xc7faff));
  const vertices = new THREE.BufferAttribute(new Float32Array(36),3);
  const face = new THREE.Mesh(new THREE.BufferGeometry().setAttribute('position',vertices),material(overlay?0xff78bd:0xffbd51));
  face.frustumCulled = false;
  const axis = new THREE.Vector3(0,1,0), delta = new THREE.Vector3();
  function stroke(mesh, segment) {
    mesh.visible = segment.length === 2;
    if (!mesh.visible) return;
    const [a,b] = segment.map(p=>new THREE.Vector3(...p));
    delta.subVectors(b,a);
    mesh.scale.y = delta.length();
    // The face retains the comparison translation applied by placeGhost.
    mesh.position.lerpVectors(a,b,.5).add(face.position);
    mesh.quaternion.setFromUnitVectors(axis,delta.normalize());
  }
  return {
    objects:[shaft,face,hosel],
    show(frame) {
      const data = clubSegments(tracks,frame);
      stroke(shaft,data.shaft);
      stroke(hosel,data.hosel);
      // The four corners need not be in perimeter order. Cover their convex hull.
      let n = 0;
      for (let i=0;i<data.face.length;i++) for (let j=i+1;j<data.face.length;j++)
        for (let k=j+1;k<data.face.length;k++)
          for (const index of [i,j,k]) vertices.setXYZ(n++,...data.face[index]);
      face.geometry.setDrawRange(0,n);
      vertices.needsUpdate = true;
      return n ? shaft.visible ? 'Shaft + face' : 'Face markers' : shaft.visible ? 'Shaft only' : 'Markers only';
    },
  };
}
