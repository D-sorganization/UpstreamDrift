/** Thorax-only marker replay. All geometry is in display metres. No dynamics (#18141). */
import { deliveryBasis } from './delivery.mjs';
import { markerKey, isArmOrClub } from './capture.mjs';
import { clusterMean, kabsch, offLineDistance } from './rigid_fit.mjs';
import { quatRotate, quatMultiply, quatConjugate, quatLog, quatExp } from './quaternion.mjs';
import { FRAME_STATUS, gapsOf } from './traces.mjs';

export const LAYER_NOTICE = 'Kinematic replay - not a dynamic simulation';
export const LAYER_PRESETS = Object.freeze({
  arms: 'Chest Held, Arms and Club Move',
  pivot: 'Pivot Moves, Arms Held to Chest',
  full: 'Full Swing',
});
const THORAX_LIMIT_M = 0.010;
export const LAYER_GRIP_LIMIT_M = 0.005;
const chestMarker = /^(c7|t10|clav|strn|sternum|(?:thorax|chest)[1-4])$/;
const bodyMarker = /^(?:uprbody|head(?:front|top|side)?|tophead|pelvis|back(?:top|left|right)|waist(?:left|right|[lr]back)?|[lr](?:[fb]hd|[fb]wt|[ap]si|kne|kneeout|shin|ank|ankleout|foot|toe(?:in|out)?|hee|thi|tib)|(?:left|right)(?:hip|knee|ankle|toe))$/;
const layerToken = item => markerKey(item).replace(/[^a-z0-9]/g, '');
const trackPoint = (track, i) => Array.from(track.positions.subarray(i*3, i*3+3));

/** Use the RW3 basis if present. Otherwise register one fixed chest cluster over the entire recording. */
export function analyzeLayers({ parsed, tracks, rotation, rate, last }) {
  const fail = reason => ({reason, estimated:false, distal:new Set()});
  if (!Number.isFinite(rate) || rate <= 0 || last < 1) return fail('Need a recorded clock and two frames.');
  const tokens = tracks.map(t => layerToken(t.item));
  if (parsed.duplicateColumns || new Set(tokens).size !== tokens.length) return fail('Duplicate marker or channel names.');
  const distal = new Set(tracks.filter(t => isArmOrClub(t.item)).map(t => t.item));
  if (!distal.size) return fail('No identified arm, hand or club markers.');
  const sensor = tracks.find(t => t.item === 'UprBody' && ['Xx','Xy','Xz','Yx','Yy','Yz'].some(k => k in parsed.itemMap[t.item]));
  const cluster = tracks.filter(t => chestMarker.test(layerToken(t.item)));
  if (!sensor && cluster.length < 3) return {...fail('Need three thorax markers, e.g. C7, CLAV, STRN or T10.'),missingThorax:true};
  const unknown = tracks.filter(({item},i)=>!distal.has(item) && !chestMarker.test(tokens[i]) && !bodyMarker.test(tokens[i]));
  if (unknown.length) return fail('Unassigned markers: ' + unknown.map(t=>t.item).join(', '));
  const subjects = new Set(tracks.filter(t => cluster.includes(t) || distal.has(t.item))
    .map(t => t.item.slice(0, -markerKey(t.item).length)).filter(Boolean));
  if (!sensor && subjects.size > 1) return fail('Thorax and limb markers belong to different subjects.');
  const poses = [], axes = [[1,0,0],[0,1,0],[0,0,1]];
  const rotate = v => (rotation ?? axes).map(row => row.reduce((sum, x, k) => sum + x*v[k], 0));
  // A centred reference makes the interpolated origin follow the cluster, independent of lab origin.
  const origin = clusterMean(cluster,0);
  if (!sensor && !origin) return fail('Missing thorax marker at frame 0.');
  const reference = sensor ? [] : cluster.map(t => trackPoint(t,0).map((v,k) => v-origin[k]));
  let worst = 0;
  for (let f=0; f<=last; f++) {
    if (sensor) {
      const basis = deliveryBasis(parsed, f, sensor.item);
      if (!basis || !sensor.valid[f]) return fail('Missing or invalid thorax orientation at frame ' + f + '.');
      const {rotation: q} = kabsch(axes, basis.map(rotate));
      poses.push({rotation:q, translation:trackPoint(sensor,f)});
      continue;
    }
    if (cluster.some(t => !t.valid[f])) return fail('Missing thorax marker at frame ' + f + '.');
    for (const {item} of cluster) {
      const c = parsed.itemMap[item]?.Residual;
      if (c == null) continue;
      const residual = parsed.rows[f][c]*parsed.unitScaleMeters;
      if (!(residual >= 0 && residual <= THORAX_LIMIT_M)) return fail('Unreliable thorax residual at frame ' + f + '.');
    }
    const points = cluster.map(t => trackPoint(t,f));
    // Five times the residual limit keeps near-line noise from defining roll.
    if (offLineDistance(points) < 5*THORAX_LIMIT_M)
      return fail('Nearly collinear thorax markers at frame ' + f + ' (need 50 mm off axis).');
    let pose;
    try { pose = kabsch(reference, points); }
    catch (error) { return fail('Thorax frame ' + f + ': ' + error.message); }
    for (const [j,p] of reference.entries()) {
      const fit = quatRotate(pose.rotation,p);
      const error = Math.hypot(...fit.map((v,k) => v+pose.translation[k]-points[j][k]));
      worst = Math.max(worst,error);
      if (!(error <= THORAX_LIMIT_M)) return fail('Thorax cluster not rigid at frame ' + f + ' (' + (error*1000).toFixed(1) + ' mm > 10 mm).');
    }
    poses.push(pose);
  }
  const label = sensor ? 'RW3 thorax sensor' : 'Thorax estimate · max error ' + (worst*1000).toFixed(1) + ' mm';
  return {reason:null, poses, estimated:!sensor, label, distal, attachment:new Set(sensor ? [sensor.item] : cluster.map(t=>t.item))};
}

function requireSequence(source, count) {
  if (!Number.isFinite(source.rate) || source.rate <= 0 || source.last < 1) throw new RangeError('Missing source clock.');
  if (!Number.isInteger(count) || count < 1 || count > 200000 || count * source.tracks.length > 2000000)
    throw new RangeError('Choose a shorter replay (≤ 200,000 frames and 2 million points).');
}

const clocksDiffer = (a,b) => a.pivot_time_s !== b.pivot_time_s || a.arm_time_s !== b.arm_time_s;

/** The three Python preset_take paths at native FPS. Each whole take includes both endpoints. */
export function layerSequence(source, takes) {
  const {last, rate} = source, frames = [];
  requireSequence(source, takes.length * (last+1));
  for (const [take, {preset, freeze}] of takes.entries()) {
    if (!Object.hasOwn(LAYER_PRESETS,preset) || (preset !== 'full' && !(Number.isInteger(freeze) && freeze >= 0 && freeze <= last)))
      throw new RangeError('Choose a preset and a valid source frame.');
    for (let i=0; i<=last; i++) {
      const time = (i / last) * (last / rate);
      const frame = {take, pivot_time_s:preset === 'arms' ? freeze/rate : time,
        arm_time_s:preset === 'pivot' ? freeze/rate : time, sourceFrame:i, hard_cut:false};
      frame.hard_cut = i === 0 && take > 0 && clocksDiffer(frame, frames.at(-1));
      frames.push(frame);
    }
  }
  return frames;
}

/** A v1 joint archive supplies the clocks and fitted grip diagnostics, never marker positions. */
export function readLayerReplay(doc, source) {
  const {manifest:m, arrays:a, fps} = doc ?? {}, n = a?.take?.length;
  const check = condition => { if (!condition) throw new RangeError('Invalid motion-layers/v1 replay or incompatible source.'); };
  check(doc?.kinematic_replay === true && doc.notice === LAYER_NOTICE);
  check(m?.schema === 'motion-layers/v1' && m.kinematic_replay === true && m.notice === LAYER_NOTICE);
  check(m.units?.time === 's' && m.units.length === 'm' && m.units.angle === 'rad' &&
    m.frame === 'right-handed world, Z up; joint coordinates of the source model');
  const names = list => Array.isArray(list) && list.length > 0 && new Set(list).size === list.length &&
    list.every(x => typeof x === 'string' && x.trim());
  const layers = m.layers;
  check(names(m.coordinate_order) && names(layers?.distal) && typeof layers.cut_body === 'string');
  // A named shoulder cut may also have the thorax as its parent. Body name alone is insufficient.
  if ('released_constraint' in layers || 'grip' in layers)
    throw new RangeError('Cannot replay a grip released by the fitted model in the marker viewer.');
  if ('thorax_hold' in layers)
    throw new RangeError('A thorax position hold needs the fitted model and its local origin.');
  if ('cut' in layers) {
    // build_golfer resolves the named cut from the rig. Its body identifier is model-specific.
    if (layers.cut !== 'thorax') throw new RangeError('The marker viewer supports only the thorax cut.');
    check(layers.cut_body.trim().length > 0);
  } else check(/^(?:thorax|UprBody|(?:.*\/)?COMRod)$/.test(layers.cut_body));
  check(Number.isFinite(fps) && fps > 0);
  requireSequence(source, n);
  check(['pivot_time_s','arm_time_s','take','hard_cut','q','grip_residual_m'].every(k => Array.isArray(a[k]) && a[k].length === n));
  const frames = [], starts = [], end = source.last / source.rate;
  const flagged = m.diagnostics?.grip_flagged_frames;
  check(Array.isArray(flagged) && m.diagnostics.grip_limit_m === LAYER_GRIP_LIMIT_M);
  let flags = 0, maxGrip = 0;
  const seconds = t => Number.isFinite(t) && t >= 0 && t <= end;
  for (let i=0; i<n; i++) {
    const p = a.pivot_time_s[i], d = a.arm_time_s[i], take = a.take[i], grip = a.grip_residual_m[i];
    check(seconds(p) && seconds(d) && Number.isFinite(grip) && grip >= 0);
    maxGrip = Math.max(grip,maxGrip);
    if (grip > LAYER_GRIP_LIMIT_M) check(flagged[flags++] === i);
    check(Array.isArray(a.q[i]) && a.q[i].length === m.coordinate_order.length && a.q[i].every(Number.isFinite));
    const frame = {take, pivot_time_s:p, arm_time_s:d, hard_cut:a.hard_cut[i], grip_residual_m:grip};
    const prev = frames.at(-1), newTake = !prev || prev.take !== take;
    if (newTake) { check(take === starts.length); starts.push(i); }
    else check(p >= prev.pivot_time_s && d >= prev.arm_time_s);
    check(frame.hard_cut === (i > 0 && newTake && clocksDiffer(frame, prev)));
    frames.push(frame);
  }
  check(flags === flagged.length && maxGrip === m.diagnostics.grip_residual_max_m);
  for (const [take, start] of starts.entries()) {
    const stop = starts[take+1] ?? n;
    const key = frames[start].arm_time_s === frames[stop-1].arm_time_s ? 'pivot_time_s' : 'arm_time_s';
    for (let i=start; i<stop; i++) frames[i].sourceFrame = Math.round(frames[i][key] * source.rate);
  }
  return {frames, fps, starts};
}

const layerLerp = (a,b,t) => a.map((v,k) => v + (b[k]-v)*t);
function chestPose(poses, sample) {
  const lo = Math.floor(sample), t = sample-lo, a = poses[lo];
  if (!t) return a;
  const b = poses[lo+1], delta = quatLog(quatMultiply(quatConjugate(a.rotation), b.rotation));
  return {translation:layerLerp(a.translation,b.translation,t),
    rotation:quatMultiply(a.rotation,quatExp(delta.map(x => x*t)))};
}

function layerTransform(frame, source, gate) {
  const sample = time => {
    const index = Math.min(source.last, time * source.rate);
    return Math.abs(index-Math.round(index)) < 1e-8 ? Math.round(index) : index;
  };
  const p = sample(frame.pivot_time_s), d = sample(frame.arm_time_s);
  if (p === d) return {p,d};
  if (gate.reason) throw new RangeError(gate.reason);
  const pivot = chestPose(gate.poses,p), arms = chestPose(gate.poses,d);
  const rotation = quatMultiply(pivot.rotation,quatConjugate(arms.rotation));
  const offset = quatRotate(rotation,arms.translation);
  return {p,d,rotation,translation:pivot.translation.map((v,k) => v-offset[k])};
}

/** Recompose once, outside the renderer. Source arrays, pins and gap decisions remain untouched. */
export function recomposeLayers(source, gate, frames) {
  requireSequence(source, frames.length);
  const transforms = frames.map(frame => layerTransform(frame, source, gate));
  function compose(track, target=false) {
    const n = frames.length, positions = new Float32Array(3*n), valid = new Uint8Array(n), status = new Uint8Array(n);
    const distal = target ? /^([LR][EW]|Clubhead|Grip|corner)/.test(track.item) : gate.distal.has(track.item), segments = [], bridges = [];
    // Count missing samples once, even if many short takes resample the same long interval.
    const missing = n === 1 ? [] : new Uint32Array(track.frames+1);
    for (let i=0; i<missing.length-1; i++) missing[i+1] = missing[i] + Number(!track.valid[i]);
    let previous = 0;
    for (const [i, move] of transforms.entries()) {
      const sample = distal ? move.d : move.p, a = Math.floor(sample), b = Math.ceil(sample);
      status[i] = Math.max(track.status[a],track.status[b]);
      // Even a downsampled take must not draw across an unobserved source interval.
      const cut = frames[i].hard_cut || (a > previous+1 && missing[a] !== missing[previous+1]);
      previous = b;
      if (status[i] > FRAME_STATUS.INTERPOLATED) continue;
      const p = a === b ? trackPoint(track,a) : layerLerp(trackPoint(track,a),trackPoint(track,b),sample-a);
      positions.set(distal && move.rotation ? quatRotate(move.rotation,p).map((v,k) => v+move.translation[k]) : p, i*3);
      valid[i] = Number(status[i] === FRAME_STATUS.TRACKED);
      if (valid[i]) {
        if (!cut && segments.at(-1)?.end === i-1) segments.at(-1).end = i;
        else segments.push({start:i,end:i});
      }
      // Include measured endpoints in the amber span, matching fillTrack's bridge convention.
      if (i && !cut && status[i-1] <= FRAME_STATUS.INTERPOLATED && (!valid[i] || !valid[i-1])) {
        if (bridges.at(-1)?.end === i-1) bridges.at(-1).end = i;
        else bridges.push({start:i-1,end:i});
      }
    }
    const attachments=track.attachments && transforms.map(move=>track.attachments[Math.round(distal?move.d:move.p)]);
    return {item:track.item, ...(attachments?{attachments}:{}), frames:n, positions, valid, status, segments, bridges, gaps:gapsOf(status),
      ...(track.club ? {club:track.club.map(t=>compose(t))} : {}),
      ...(track.targets ? {targets:track.targets.map(t=>compose(t,true))} : {})};
  }
  return source.tracks.map(t=>compose(t));
}

/** Export labelled display positions, never invent joint coordinates or dynamics for a marker replay. */
export function exportLayerData({gate, tracks, frames, fps, hidden, isolation}) {
  return {kinematic_replay:true, isolation, notice:LAYER_NOTICE, registration:gate.label ?? gate.reason,
    frame:'SwingLab display, Z up', fps, units:{length:'m',time:'s'}, items:tracks.map(t => t.item),
    checks:'Ground, ball, body and marker grip: not checked',
    frames:frames.map((frame,i) => ({...frame, source_status:tracks.map(t => t.status[i]),
      positions_m:tracks.map(t => !hidden?.has(t.item) && t.status[i] <= FRAME_STATUS.INTERPOLATED ? trackPoint(t,i) : null)}))};
}
