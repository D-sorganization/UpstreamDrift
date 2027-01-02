/** User grip offsets in degrees; kinematic adjustments, never force estimates (#18533). */
import { assertVec } from './quaternion.mjs';

export function defaultGrip() { return {version:1,lead:0,trail:0,club:0}; }
export function validateGrip(value) {
  if (!value || Object.keys(value).sort().join(',') !== 'club,lead,trail,version' || value.version !== 1)
    throw new Error('Invalid grip settings version or fields');
  for (const key of ['lead','trail','club']) {
    const bound=key==='club'?180:30;
    if (!Number.isFinite(value[key]) || typeof value[key]!=='number' || Math.abs(value[key])>bound)
      throw new Error(`Invalid grip ${key}: expected degrees in [-${bound}, ${bound}]`);
  }
  return {...value};
}
const GRIP_STORAGE_KEY='swinglab-grip-v1';
export function saveGrip(storage, value) { storage.setItem(GRIP_STORAGE_KEY,JSON.stringify(validateGrip(value))); }
export function reloadGrip(storage) {
  const text=storage.getItem(GRIP_STORAGE_KEY);
  if (text===null) return defaultGrip();
  try { return validateGrip(JSON.parse(text)); } catch { throw new Error('Invalid saved grip settings'); }
}
/** Reset the live view; only Save may replace persisted settings. */
export function resetGrip() { return defaultGrip(); }

/** Signed face azimuth (Z up), or null when its horizontal projection is undefined. */
export function faceAngle(normal,target) {
  assertVec(normal); assertVec(target);
  if (Math.hypot(...normal.slice(0,2))<1e-9 || Math.hypot(...target.slice(0,2))<1e-9) return null;
  return Math.atan2(target[0]*normal[1]-target[1]*normal[0],target[0]*normal[0]+target[1]*normal[1])*180/Math.PI;
}

/** Smallest axial rotation that squares the horizontal face to target; null if unreachable. */
export function squareClub(normal,shaft,target) {
  assertVec(normal); assertVec(shaft); assertVec(target);
  const length=Math.hypot(...shaft);
  if(length<1e-9) throw new Error('Invalid grip shaft axis');
  const u=shaft.map(v=>v/length), dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
  const side=[-target[1],target[0],0], parallel=u.map(v=>v*dot(u,normal));
  const radial=normal.map((v,i)=>v-parallel[i]);
  const cross=[u[1]*normal[2]-u[2]*normal[1],u[2]*normal[0]-u[0]*normal[2],u[0]*normal[1]-u[1]*normal[0]];
  const a=dot(side,radial), b=dot(side,cross), c=dot(side,parallel), radius=Math.hypot(a,b);
  if(radius<1e-9 || Math.abs(c)>radius) return null;
  const phase=Math.atan2(b,a), turn=Math.acos(-c/radius);
  const candidates=[phase-turn,phase+turn].map(v=>Math.atan2(Math.sin(v),Math.cos(v)));
  return candidates.filter(t=>{
    const face=parallel.map((v,i)=>v+radial[i]*Math.cos(t)+cross[i]*Math.sin(t));
    const angle=faceAngle(face,target);
    return angle!==null && Math.abs(angle)<1e-6;
  }).sort((a,b)=>Math.abs(a)-Math.abs(b)).map(v=>v*180/Math.PI)[0]??null;
}

/** Preserve the native shaft line; regrip changes the constant wrist-to-club transform. */
export function createGripRig(T, manifest, nativeFK) {
  if (!manifest?.frames?.Grip || !manifest?.frames?.LW || !Array.isArray(manifest.bodies) || typeof nativeFK!=='function')
    throw new Error('Invalid canonical grip manifest or kinematic evaluator');
  const clubIndex=manifest.frames.Grip.body, clubBody=manifest.bodies[clubIndex-1].name;
  const shaft=manifest.bodies.find(b=>b.parent===clubIndex && b.joints.some(j=>j.name==='shaft_bend_x_0'));
  if (!shaft) throw new Error('Grip requires the canonical flexible club');
  const [w,x,y,z]=shaft.quat, orientation=new T.Quaternion(x,y,z,w);
  const axis=new T.Vector3(0,1,0).applyQuaternion(orientation), pivot=new T.Vector3(...shaft.pos);
  const spin=degrees=>{
    if(typeof degrees!=='number' || !Number.isFinite(degrees)) throw new Error('Invalid grip rotation');
    const result=new T.Matrix4().makeTranslation(...pivot.toArray());
    result.multiply(new T.Matrix4().makeRotationAxis(axis,degrees*Math.PI/180));
    const back=pivot.clone().negate();
    return result.multiply(new T.Matrix4().makeTranslation(...back.toArray()));
  };
  const lw=manifest.frames.LW, [a,b,c,d]=lw.quat;
  const wristSite=new T.Matrix4().makeRotationFromQuaternion(new T.Quaternion(b,c,d,a));
  wristSite.setPosition(...lw.pos);
  return {
    spin,
    evaluate(pose,settings) {
      validateGrip(settings);
      if(!settings.lead && !settings.trail && !settings.club)return nativeFK(pose);
      const offset=spin(settings.club+settings.lead);
      const result=nativeFK(pose,{[clubBody]:offset});
      const wrist=new T.Matrix4().fromArray(result.bodies[clubBody]);
      wrist.multiply(offset.clone().invert());
      result.frames.LW=wrist.multiply(wristSite).toArray();
      return result;
    },
    handMatrix(world,side,settings) {
      validateGrip(settings);
      if (!['lead','trail'].includes(side)) throw new Error('Invalid grip hand');
      return new T.Matrix4().fromArray(world.bodies[clubBody]).multiply(spin(-settings[side]-settings.club));
    },
    shaftDirection(world) {
      const direction=axis.clone();
      direction.transformDirection(new T.Matrix4().fromArray(world.bodies[clubBody]));
      return direction.toArray();
    },
  };
}

/** Keep the address winding for the entire capture, even beyond 90 degrees. */
export function planeDirection(a,b,c,sign){
  if(!a||!b||!c)return null;
  const u=b.map((v,i)=>v-a[i]),v=c.map((x,i)=>x-a[i]);
  const n=u.map((_,i)=>u[(i+1)%3]*v[(i+2)%3]-u[(i+2)%3]*v[(i+1)%3]);
  const length=Math.hypot(...n);
  return length>1e-9?n.map(x=>sign*x/length):null;
}
