/** SwingLab viewer page. File text reaches the page only through textContent. */
import { SKELETON_PAIRS, computeIntegrity, generateDemoRW3, parseRW3 } from '../rw3_viewer/core.mjs';
import { FRAME_STATUS, buildTrack, describeFrame, gapsOf, nextGap, pickSample, railColumns, worstStatus } from './traces.mjs';
import { fillTrack } from './gap_fill.mjs';
import { calibrateDelivery, deliveryAt } from './delivery.mjs';
import { createTraceView } from './trace_view.mjs';
import { loadBackdropMode, resolveBackdrop, saveBackdropMode } from './backdrop.mjs';

const $ = (id) => document.getElementById(id);
const TRACE_COLORS = Object.freeze({ Club: 0xffb454, LHand: 0x5fd08a, RHand: 0x58b7f0 });
const TRAIL_FRAMES = 160, HOVER_RADIUS_PX = 12, ANY_JOINT = 'Worst of all joints';
const renderer = new THREE.WebGLRenderer({ canvas: $('scene'), antialias: true });
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(40, 1, 0.01, 100);
const orbit = { yaw: 0.5, pitch: 0.15, distance: 4, target: new THREE.Vector3() };
const MEASURED = new THREE.Color(0xe6eef0), ESTIMATED = new THREE.Color(0xffb020);
const point = new THREE.Vector3(), matrix = new THREE.Matrix4();
let swing = null, timer = 0, generation = 0;
camera.up.set(0, 1, 0);
scene.background = new THREE.Color(0x0f1a21);
const backdropStorage = () => { try { return window.localStorage; } catch { return null; } };
let backdropMode = loadBackdropMode(backdropStorage()), backdropGroup = null, backdropParts = {}, floorGrid = null;
const sun = new THREE.DirectionalLight(0xffffff, 0.35), hemisphere = new THREE.HemisphereLight(0xcfe5ff, 0x3a4a3a, 0.55);
sun.position.set(3, 5, 2);

/** Procedural equirect sky (gradient + tree-line silhouette) and mowed fairway stripes; synthetic only. */
function backdropTexture(kind, stripes) {
  const canvas = document.createElement('canvas'); canvas.width = 512; canvas.height = 256;
  const ctx = canvas.getContext('2d');
  if (kind === 'sky') {
    // Canvas middle is the sphere equator (horizon); top/bottom are the poles.
    const gradient = ctx.createLinearGradient(0, 0, 0, 256);
    gradient.addColorStop(0, '#6fb1e3'); gradient.addColorStop(0.42, '#cfe6f7'); gradient.addColorStop(0.5, '#e8f3e2'); gradient.addColorStop(0.58, '#8fbc7d'); gradient.addColorStop(1, '#5d8a52');
    ctx.fillStyle = gradient; ctx.fillRect(0, 0, 512, 256);
    ctx.fillStyle = '#4d7a52';
    for (let x = 0; x < 512; x += 16) { ctx.beginPath(); ctx.moveTo(x, 136); ctx.lineTo(x + 6, 125 + ((x * 7) % 6)); ctx.lineTo(x + 13, 136); ctx.fill(); }
  } else {
    // Rows vary across the width (v), so stripes run downrange and converge at the horizon.
    for (let i = 0; i < stripes; i++) { ctx.fillStyle = i % 2 ? '#558f4c' : '#639e58'; ctx.fillRect(0, (i * 256) / stripes, 512, 256 / stripes); }
  }
  const texture = new THREE.CanvasTexture(canvas);
  if (kind === 'sky') { texture.wrapS = THREE.RepeatWrapping; texture.repeat.set(4, 1); }
  return texture;
}

/** Parkland meshes built once from the resolved spec in Three.js +Y up / +X target space. */
function buildBackdrop(spec) {
  const group = new THREE.Group(), parts = {};
  const dome = new THREE.Mesh(new THREE.SphereGeometry(60, 24, 12), new THREE.MeshBasicMaterial({ map: backdropTexture('sky'), side: THREE.BackSide, fog: false }));
  dome.name = 'skyDome'; // sphere poles are already Y (world up is +Y)
  dome.renderOrder = -2; parts.skyDome = dome; group.add(dome);
  const fairway = new THREE.Mesh(new THREE.PlaneGeometry(spec.fairway.lengthM, spec.fairway.widthM), new THREE.MeshLambertMaterial({ map: backdropTexture('fairway', spec.fairway.mowStripes) }));
  // A swung club may pass below the floor, so the ground is painted first and never hides measured data.
  fairway.material.depthWrite = false; fairway.renderOrder = -1;
  fairway.name = 'fairway'; fairway.rotation.x = -Math.PI / 2; parts.fairway = fairway; group.add(fairway);
  const greenGroup = new THREE.Group(); greenGroup.name = 'green';
  const green = new THREE.Mesh(new THREE.CircleGeometry(4, 24), new THREE.MeshLambertMaterial({ color: 0x8fd07a }));
  green.rotation.x = -Math.PI / 2; green.position.set(spec.green.distanceM, 0.01, 0); greenGroup.add(green);
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 2.2, 6), new THREE.MeshBasicMaterial({ color: 0xf2f2f2 }));
  pole.position.set(spec.green.distanceM, 1.1, 0); greenGroup.add(pole);
  const flag = new THREE.Mesh(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, 0, 0, 0.7, -0.22, 0, 0, -0.45, 0]), 3)), new THREE.MeshBasicMaterial({ color: 0xd93a2b, side: THREE.DoubleSide }));
  flag.position.set(spec.green.distanceM, 2.2, 0); greenGroup.add(flag);
  parts.green = greenGroup; group.add(greenGroup);
  return { group, parts };
}

/** Apply a validated mode: sky, fog, lighting, grid/fairway visibility and persistence move together. */
function applyBackdrop(mode) {
  const spec = resolveBackdrop(mode);
  backdropMode = spec.mode;
  saveBackdropMode(backdropStorage(), spec.mode);
  document.body.dataset.backdrop = spec.mode;
  $('backdrop').value = spec.mode;
  scene.background = new THREE.Color(spec.sky);
  scene.fog = spec.fog ? new THREE.Fog(spec.fog.color, spec.fog.nearM, spec.fog.farM) : null;
  sun.intensity = spec.lighting.sunIntensity; hemisphere.intensity = spec.lighting.hemisphereIntensity;
  if (floorGrid) floorGrid.visible = spec.grid.visible;
  if (backdropParts.skyDome) backdropParts.skyDome.visible = spec.skyDome.visible;
  if (backdropParts.fairway) backdropParts.fairway.visible = spec.fairway.visible;
  if (backdropParts.green) backdropParts.green.visible = spec.green.visible;
  if (swing) {
    // Only measured joints follow the backdrop. A material tint would also darken the amber of estimated ones.
    MEASURED.setHex(spec.mode === 'studio-dark' ? 0xe6eef0 : 0x24333c);
    swing.skeleton.show(swing.frame);
    swing.skeleton.objects[1].material.color.setHex(spec.mode === 'studio-dark' ? 0x8fa6b0 : 0x3c5563);
  }
  render();
}

const trailStart = () => Math.max(0, swing.frame - TRAIL_FRAMES);
const railTrack = () => swing.tracks.find((track) => track.item === $('joint').value);

function render() {
  const { yaw, pitch, distance, target } = orbit, flat = distance * Math.cos(pitch);
  camera.position.set(target.x + flat * Math.cos(yaw), target.y + distance * Math.sin(pitch), target.z - flat * Math.sin(yaw));
  camera.lookAt(target);
  renderer.render(scene, camera);
}

const isPlaced = (track, frame) => track.status[frame] <= FRAME_STATUS.INTERPOLATED;

/** Joints and bones; a joint without a position is hidden, with every bone that needs it. */
function createSkeleton(tracks) {
  const byItem = new Map(tracks.map((track) => [track.item, track]));
  const bones = SKELETON_PAIRS.map(([a, b]) => [byItem.get(a), byItem.get(b)]).filter(([a, b]) => a && b);
  const joints = new THREE.InstancedMesh(new THREE.SphereGeometry(0.018, 16, 12), new THREE.MeshBasicMaterial(), tracks.length);
  // Allocated before the first render: r128 compiles instance colors in only when they exist.
  joints.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(3 * tracks.length), 3);
  const position = new THREE.BufferAttribute(new Float32Array(6 * bones.length), 3);
  const lines = new THREE.LineSegments(new THREE.BufferGeometry().setAttribute('position', position), new THREE.LineBasicMaterial({ color: 0x8fa6b0 }));
  joints.frustumCulled = lines.frustumCulled = false;
  return {
    objects: [joints, lines],
    show(frame) {
      let vertex = 0, drawn = 0;
      for (const track of tracks) {
        if (!isPlaced(track, frame)) continue;
        joints.setColorAt(drawn, track.valid[frame] ? MEASURED : ESTIMATED);
        joints.setMatrixAt(drawn++, matrix.setPosition(point.fromArray(track.positions, 3 * frame)));
      }
      for (const bone of bones) {
        if (!isPlaced(bone[0], frame) || !isPlaced(bone[1], frame)) continue;
        for (const track of bone) position.setXYZ(vertex++, track.positions[3 * frame], track.positions[3 * frame + 1], track.positions[3 * frame + 2]);
      }
      joints.count = drawn; lines.geometry.setDrawRange(0, vertex);
      joints.instanceMatrix.needsUpdate = joints.instanceColor.needsUpdate = position.needsUpdate = true;
    },
  };
}

/** The joint the rail speaks for at `frame`: the chosen one, else the one in the worst state. */
const railTrackAt = (frame) => railTrack() ?? swing.tracks.reduce((worst, track) => (track.status[frame] > worst.status[frame] ? track : worst));

function showDelivery() {
  if (!$('delivery').open) return;
  const values = deliveryAt(swing.capture, swing.frame, swing.calibration);
  for (const [key, value] of Object.entries(values)) {
    const cell = $(key);
    const unit = key === 'left' || key === 'right' ? '°/s' : '°';
    const text = value === null ? '—' : (Math.abs(value) < 0.05 ? 0 : value).toFixed(1) + unit;
    const source = value === null ? 'Unavailable' : key === 'lag' ? 'Inferred' : 'Derived';
    cell.firstElementChild.textContent = text;
    cell.lastElementChild.textContent = source;
    cell.dataset.source = source;
  }
}

function clearDelivery() {
  swing.calibration = null;
  $('settings').hidden = false;
  $('editReference').hidden = true;
  $('reference').textContent = 'No reference selected';
  showDelivery();
}
$('delivery').ontoggle = showDelivery;
$('editReference').onclick = () => { clearDelivery(); $('deliveryTarget').focus(); };
for (const key of ['deliveryTarget', 'loftInput', 'lead']) $(key).oninput = clearDelivery;
$('calibrate').onclick = () => {
  stop();
  try {
    if (swing.up !== '+Z') throw new RangeError('Club delivery needs a +Z-up capture.');
    swing.calibration = calibrateDelivery(swing.capture, swing.frame, {
      target: $('deliveryTarget').value, loft: $('loftInput').valueAsNumber, lead: $('lead').value,
    });
    $('settings').hidden = true;
    $('editReference').hidden = false;
    $('reference').textContent = 'Frame ' + swing.frame + ' · ' + $('deliveryTarget').value + ' · ' + $('loftInput').value + '° · ' + $('lead').value + ' lead';
  } catch (error) {
    swing.calibration = null;
    $('reference').textContent = error.message;
  }
  showDelivery();
};

function show(frame) {
  swing.frame = frame;
  $('frame').value = frame;
  $('time').textContent = swing.rate ? `${(frame / swing.rate).toFixed(4)} s` : `Frame ${frame}`;
  $('status').textContent = describeFrame(railTrackAt(frame), frame, swing.rate);
  showDelivery();
  swing.skeleton.show(frame);
  for (const view of swing.traces) view.show(trailStart(), frame);
  render();
}
function stop() { cancelAnimationFrame(timer); timer = 0; $('play').textContent = 'Play'; }
function seek(frame) { stop(); if (swing) show(Math.min(swing.last, Math.max(0, Math.round(frame)))); }

function drawRail() {
  const canvas = $('rail'), ctx = canvas.getContext('2d');
  const w = canvas.width = Math.max(1, Math.round(canvas.clientWidth * devicePixelRatio)), h = canvas.height = Math.round(canvas.clientHeight * devicePixelRatio);
  const status = railTrack()?.status ?? worstStatus(swing.tracks), count = (kind, name) => { const { length } = swing.gaps.filter((gap) => gap.status === kind); return `${length} ${name}${length === 1 ? '' : 's'}`; };
  swing.gaps = gapsOf(status);
  railColumns(status, w).forEach((value, x) => {
    const stripes = value === FRAME_STATUS.INTERPOLATED;
    ctx.fillStyle = value === FRAME_STATUS.TRACKED ? '#3f8f7f' : stripes ? '#4a3510' : '#ff4d3d'; ctx.fillRect(x, 0, 1, h);
    ctx.fillStyle = '#ffb020';
    for (let y = 0; stripes && y < h; y++) if ((x + y) % 6 < 3) ctx.fillRect(x, y, 1, 1);
  });
  canvas.setAttribute('aria-label', `Frame status: ${count(FRAME_STATUS.INTERPOLATED, 'interpolated gap')}, ${count(FRAME_STATUS.DROPOUT, 'dropout')}`);
  $('gap').disabled = swing.gaps.length === 0;
}

function resize() {
  const { clientWidth: w, clientHeight: h } = $('stage');
  renderer.setPixelRatio(devicePixelRatio); renderer.setSize(w, h, false);
  camera.aspect = Math.max(1, w) / Math.max(1, h); camera.updateProjectionMatrix();
  if (swing) drawRail();
  render();
}

/** Bounds of every measured sample; empty when nothing was measured. */
function measuredBox(tracks) {
  const box = new THREE.Box3();
  for (const track of tracks) for (let f = 0; f < track.frames; f++) if (track.valid[f]) box.expandByPoint(point.fromArray(track.positions, 3 * f));
  return box;
}
function frameCamera(tracks) {
  const box = measuredBox(tracks);
  if (box.isEmpty()) return;
  box.getCenter(orbit.target);
  orbit.distance = Math.max(1, box.getSize(point).length() * 1.1 / Math.min(1, camera.aspect));
}

/* frame-start */
const frameTable = /* frame-table */;
const axes = ['+X','-X','+Y','-Y','+Z','-Z'];
const nonCranialRe = /driver|iron|wood|wedge|putter|club|shaft|hosel|grip|ball|femoral|humeral|humerus|metatarsal|radial|fibula/i;
const cleanMarkerToken = (item) => String(item).split(':').pop().trim().toLowerCase().replace(/[^a-z0-9]+/g, '');
function resolveFrame(tracks, meta, override) {
  const median = (vals) => {
    vals.sort((a, b) => a - b);
    const mid = vals.length >> 1;
    return vals.length % 2 ? vals[mid] : 0.5 * (vals[mid - 1] + vals[mid]);
  };
  const xyz = [0,1,2];
  const trackCenter = ({frames, valid, positions}) => {
    for (const limit of [Math.max(1, Math.min(30, Math.floor(frames / 10))), frames]) {
      const pts = [];
      for (let i=0; i<limit; i++) if (valid[i]) {
        const pt = positions.subarray ? positions.subarray(3*i,3*i+3) : positions.slice(3*i,3*i+3);
        if (pt.every(Number.isFinite)) pts.push(pt);
      }
      if (pts.length) return xyz.map(j => median(pts.map(p=>p[j])));
    }
  };
  const mean = pts => xyz.map(j => pts.reduce((sum,p)=>sum+p[j],0)/pts.length);
  const center = match => mean(tracks.filter(t=>match(cleanMarkerToken(t.item))).map(trackCenter).filter(Boolean));
  const delta = (a,b) => {
    const l = center(a), r = center(b);
    return xyz.map(i => l[i]-r[i]);
  };
  function direction(vec,exclude) {
    const i = xyz.filter(j=>'XYZ'[j]!==exclude).sort((a,b)=>Math.abs(vec[b])-Math.abs(vec[a]))[0];
    return Math.abs(vec[i])>1e-6 ? (vec[i]>0?'+':'-')+'XYZ'[i] : '';
  }
  const isHead = (tok) => (/^(head(top|front|side|l|r)?|[lr][fb]hd|skull|vertex)$/.test(tok) || tok.includes('head')) && !nonCranialRe.test(tok);
  const isLeftAnkle = (tok) => /^(lank|lhee|ltoe|lfoot|lmt1|lmt5)/.test(tok) || (tok.includes('left') && /(ankle|heel|foot|toe)/.test(tok));
  const isRightAnkle = (tok) => /^(rank|rhee|rtoe|rfoot|rmt1|rmt5)/.test(tok) || (tok.includes('right') && /(ankle|heel|foot|toe)/.test(tok));
  const params = Object.fromEntries(Object.entries(meta).map(([k,v])=>[k.toUpperCase(),v]));
  const hand = params.GOLFER_HANDEDNESS ?? 'right';
  if (!['left','right'].includes(hand)) throw new RangeError('Invalid golfer_handedness');
  const segments = [delta(t=>/^(lsho|leftsho|lacr|luprarm)/.test(t), t=>/^(rsho|rightsho|racr|ruprarm)/.test(t)),
    delta(isLeftAnkle,isRightAnkle)].filter(v=>v.every(Number.isFinite));
  const screen = key => {
    const raw = params[key];
    if (raw == null) return '';
    if (typeof raw !== 'string' || !/^[+-]?[xyz]$/i.test(raw.trim())) throw new RangeError(key);
    return raw.trim().toUpperCase().replace(/^[XYZ]$/, '+$&');
  };
  if (override != null && (!axes.includes(override.up) || !axes.includes(override.target) ||
      override.up[1]===override.target[1])) throw new RangeError('Invalid Up/Target pair');
  const declared = screen('Y_SCREEN'), horizontal = screen('X_SCREEN');
  const inferred = direction(delta(isHead,t=>isLeftAnkle(t)||isRightAnkle(t)));
  const up = override?.up || inferred || declared || '+Z';
  const aim = inferred && direction(mean(segments).map(x=>hand==='left'?-x:x),up[1]);
  const target = override?.target || aim || ((declared||inferred) && horizontal[1]!==up[1] && horizontal)
    || (up[1]==='X'?'+Z':'+X');
  const state = frameTable[declared+":"+up+target];
  return {...state,up,target,warnings:!declared && inferred && !override?.confirmed ? frameTable[up] : state.warnings};
}
function applyFrameRotation(tracks, matrix) {
  return tracks.map(track => {
    const sourcePositions = track.sourcePositions ?? track.positions;
    const positions = new Float32Array(sourcePositions.length);
    for (let i=0; i<positions.length; i+=3) {
      for (let j=0; j<3; j++) {
        const [x,y,z] = matrix[j];
        positions[i+j] = x*sourcePositions[i]+y*sourcePositions[i+1]+z*sourcePositions[i+2];
      }
    }
    return {...track, sourcePositions, positions};
  });
}
/* frame-end */

/** Replace the scene only after the whole capture has been read. */
function load(parsed, source, override) {
  // Gaps are filled in source axes, then rotated: hover text keeps source coordinates for estimates too.
  const raw = parsed.items.filter((item) => ['X', 'Y', 'Z'].every((axis) => axis in parsed.itemMap[item])).map((item) => fillTrack(buildTrack(parsed, item), parsed.sampleRate));
  if (raw.length === 0) throw new Error('No item has X, Y, Z channels.');
  const state = resolveFrame(raw,parsed.meta,override);
  const tracks = applyFrameRotation(raw, state.matrix);
  for (const key of ['up','target']) {
    const choices = axes.filter(a => key==='up' || a[1]!==state.up[1]);
    $(key).replaceChildren(...choices.map(a => new Option(a,a)));
    $(key).value=state[key];
    $(key).onchange=()=>{
      const up=$('up').value, target=$('target').value;
      load(parsed,source,{up,target:up[1]===target[1] ? (up[1]==='X'?'+Z':'+X') : target});
    };
  }
  $('confirm').onclick=()=>load(parsed,source,{...state,confirmed:true});
  $('badge').textContent=override?.confirmed ? state.badge : override ? 'Unconfirmed' : 'Auto-Inferred';
  $('warnings').textContent=state.warnings.join(' ');
  stop();
  for (const child of [...scene.children]) scene.remove(child);
  scene.add(backdropGroup, sun, hemisphere);
  swing?.traces.forEach((view) => view.dispose());
  swing?.skeleton.objects.forEach(({ geometry, material }) => { geometry.dispose(); material.dispose(); });
  const traces = tracks.filter(({ item }) => item in TRACE_COLORS).map((track) => createTraceView(THREE, track, TRACE_COLORS[track.item]));
  swing = { tracks, traces, skeleton: createSkeleton(tracks), gaps: [], frame: 0, last: tracks[0].frames - 1, rate: parsed.sampleRate, playbackRate: parsed.playbackRate };
  swing.capture = parsed;
  swing.up = state.up;
  $('deliveryTarget').value = $('loftInput').value = '';
  $('lead').value = 'L';
  clearDelivery();
  scene.add(...swing.skeleton.objects, ...traces.map((view) => view.object));
  frameCamera(tracks);
  const grid = new THREE.GridHelper(4, 16, 0x36505d, 0x22343e);
  // The floor sits under the body; a swung club may pass below its lowest sensor.
  const floor = measuredBox(tracks.filter(({ item }) => item !== 'Club')).min.y;
  const floorY = Number.isFinite(floor) ? floor : 0;
  grid.position.copy(orbit.target).setY(floorY);
  floorGrid = grid; scene.add(grid);
  backdropGroup.position.copy(orbit.target).setY(floorY);
  applyBackdrop(backdropMode);
  $('joint').replaceChildren(...[ANY_JOINT, ...tracks.map(({ item }) => item)].map((name) => new Option(name, name)));
  $('frame').max = swing.last; $('error').textContent = '';
  $('summary').textContent = `${source} · ${swing.last + 1} frames · ${computeIntegrity(parsed).malformedRows} incomplete rows`;
  resize(); show(0);
}

/** The demo loses the club briefly and the lead hand for longer. */
function demoCapture() {
  const parsed = parseRW3(generateDemoRW3(), 'demo.rw3');
  for (const [item, start, end] of [['Club', 126, 129], ['Club', 150, 162], ['LHand', 60, 62]]) {
    for (const axis of ['X', 'Y', 'Z']) for (let f = start; f <= end; f++) parsed.rows[f][parsed.itemMap[item][axis]] = Number.NaN;
  }
  return parsed;
}
async function openFile(file) {
  if (!file) return;
  const request = ++generation;
  try {
    const parsed = parseRW3(await file.text(), file.name);
    if (request === generation) load(parsed, 'Local file');
  } catch (error) { if (request === generation) $('error').textContent = `Cannot open this file: ${error.message}`; }
}

function projectToStage(x, y, z, out) {
  point.set(x, y, z).project(camera);
  out.x = (point.x + 1) * 0.5 * $('stage').clientWidth; out.y = (1 - point.y) * 0.5 * $('stage').clientHeight;
  return Math.abs(point.z) < 1;
}
function hoverAt(track, frame, x, y) {
  const box = $('hover'); box.hidden = !track;
  if (!track) return;
  box.textContent = describeFrame(track, frame, swing.rate);
  box.style.left = `${Math.min(x + 14, Math.max(0, $('stage').clientWidth - box.offsetWidth))}px`;
  box.style.top = `${Math.min(y + 14, $('stage').clientHeight - box.offsetHeight)}px`;
}
const railFrame = (e) => Math.min(swing.last, Math.max(0, Math.floor((e.offsetX / $('rail').clientWidth) * (swing.last + 1))));

$('scene').onpointerdown = (e) => $('scene').setPointerCapture(e.pointerId);
$('scene').onpointermove = (e) => {
  if (e.buttons) {
    orbit.yaw -= e.movementX / 150; orbit.pitch = Math.max(-1.5, Math.min(1.5, orbit.pitch + e.movementY / 150));
    hoverAt(null); render(); return;
  }
  const hit = pickSample(swing.traces.map((view) => view.track), projectToStage, { x: e.offsetX, y: e.offsetY, radius: HOVER_RADIUS_PX, from: trailStart(), to: swing.frame });
  hoverAt(hit?.track, hit?.frame, e.offsetX, e.offsetY);
};
$('scene').onpointerleave = $('rail').onpointerleave = () => hoverAt(null);
$('scene').onwheel = (e) => { e.preventDefault(); orbit.distance = Math.max(0.3, Math.min(30, orbit.distance * (e.deltaY > 0 ? 1.1 : 1 / 1.1))); render(); };
$('rail').onpointermove = (e) => {
  const frame = railFrame(e);
  hoverAt(railTrackAt(frame), frame, e.offsetX, $('stage').clientHeight);
};
$('rail').onclick = (e) => seek(railFrame(e));
$('frame').oninput = (e) => seek(Number(e.target.value));
$('gap').onclick = () => { const gap = nextGap(swing.gaps, swing.frame); if (gap) seek(gap.start); };
$('joint').onchange = () => { drawRail(); show(swing.frame); };
$('play').onclick = () => {
  if (timer) return stop();
  let previous = performance.now(), cursor = swing.frame === swing.last ? 0 : swing.frame;
  const tick = (now) => {
    cursor += Math.max(0, now - previous) * swing.playbackRate / 1000; previous = now;
    if (cursor >= swing.last) return seek(swing.last);
    show(Math.floor(cursor)); timer = requestAnimationFrame(tick);
  };
  $('play').textContent = 'Pause'; timer = requestAnimationFrame(tick);
};
$('open').onclick = () => $('file').click();
$('file').onchange = (e) => { openFile(e.target.files[0]); e.target.value = ''; };
document.ondragover = (e) => e.preventDefault();
document.ondrop = (e) => { e.preventDefault(); openFile(e.dataTransfer.files[0]); };
$('demo').onclick = () => { generation++; load(demoCapture(), 'Synthetic demo'); };
new ResizeObserver(resize).observe($('stage'));
$('backdrop').onchange = (e) => applyBackdrop(e.target.value);
{ const built = buildBackdrop(resolveBackdrop('parkland')); backdropGroup = built.group; backdropParts = built.parts; }
applyBackdrop(backdropMode);
$('demo').click();
