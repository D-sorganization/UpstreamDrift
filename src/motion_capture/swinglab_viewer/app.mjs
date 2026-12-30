/** SwingLab viewer page. File text reaches the page only through textContent. */
import { SKELETON_PAIRS, computeIntegrity, generateDemoRW3, parseRW3 } from '../rw3_viewer/core.mjs';
import { FRAME_STATUS, buildTrack, describeFrame, gapsOf, nextGap, pickSample, railColumns, worstStatus } from './traces.mjs';
import { createTraceView } from './trace_view.mjs';
import { eventPins, ghostFrame } from './pins.mjs';

const $ = (id) => document.getElementById(id);
const TRACE_COLORS = Object.freeze({ Club: 0xffb454, LHand: 0x5fd08a, RHand: 0x58b7f0 });
const TRAIL_FRAMES = 160, HOVER_RADIUS_PX = 12, ANY_JOINT = 'Worst of all joints';
const renderer = new THREE.WebGLRenderer({ canvas: $('scene'), antialias: true });
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(40, 1, 0.01, 100);
const orbit = { yaw: 0.5, pitch: 0.15, distance: 4, target: new THREE.Vector3() };
const point = new THREE.Vector3(), matrix = new THREE.Matrix4();
let ghost = null, ghostGeneration = 0;
let swing = null, timer = 0, generation = 0;
camera.up.set(0, 0, 1);
scene.background = new THREE.Color(0x0f1a21);

const trailStart = () => Math.max(0, swing.frame - TRAIL_FRAMES);
const railTrack = () => swing.tracks.find((track) => track.item === $('joint').value);

function render() {
  const { yaw, pitch, distance, target } = orbit, flat = distance * Math.cos(pitch);
  camera.position.set(target.x + flat * Math.cos(yaw), target.y + flat * Math.sin(yaw), target.z + distance * Math.sin(pitch));
  camera.lookAt(target);
  renderer.render(scene, camera);
}

/** Joints and bones; an unmeasured end hides the joint and every bone that needs it. */
function createSkeleton(tracks, overlay = false) {
  const tint = overlay ? { color: 0xff93ca, transparent: true, opacity: 0.72, depthWrite: false } : {};
  const byItem = new Map(tracks.map((track) => [track.item, track]));
  const bones = SKELETON_PAIRS.map(([a, b]) => [byItem.get(a), byItem.get(b)]).filter(([a, b]) => a && b);
  const joints = new THREE.InstancedMesh(new THREE.SphereGeometry(0.018, 16, 12), new THREE.MeshBasicMaterial({ color: 0xe6eef0, ...tint }), tracks.length);
  const position = new THREE.BufferAttribute(new Float32Array(6 * bones.length), 3);
  const lines = new THREE.LineSegments(new THREE.BufferGeometry().setAttribute('position', position), new THREE.LineBasicMaterial({ color: 0x8fa6b0, ...tint }));
  joints.frustumCulled = lines.frustumCulled = false;
  return {
    objects: [joints, lines],
    show(frame) {
      let vertex = 0, drawn = 0;
      for (const track of tracks) if (track.valid[frame]) joints.setMatrixAt(drawn++, matrix.setPosition(point.fromArray(track.positions, 3 * frame)));
      for (const bone of bones) {
        if (!bone[0].valid[frame] || !bone[1].valid[frame]) continue;
        for (const track of bone) position.setXYZ(vertex++, track.positions[3 * frame], track.positions[3 * frame + 1], track.positions[3 * frame + 2]);
      }
      joints.count = drawn; lines.geometry.setDrawRange(0, vertex);
      joints.instanceMatrix.needsUpdate = position.needsUpdate = true;
    },
  };
}

/** The joint the rail speaks for at `frame`: the chosen one, else the one in the worst state. */
const railTrackAt = (frame) => railTrack() ?? swing.tracks.reduce((worst, track) => (track.status[frame] > worst.status[frame] ? track : worst));

function show(frame) {
  swing.frame = frame;
  $('frame').value = frame;
  $('time').textContent = swing.rate ? `${(frame / swing.rate).toFixed(4)} s` : `Frame ${frame}`;
  $('status').textContent = describeFrame(railTrackAt(frame), frame, swing.rate);
  swing.skeleton.show(frame);
  displayGhost(frame);
  for (const view of swing.traces) view.show(trailStart(), frame);
  render();
}
function stop() { cancelAnimationFrame(timer); timer = 0; $('play').textContent = 'Play'; }
function seek(frame) { stop(); if (swing) show(Math.min(swing.last, Math.max(0, Math.round(frame)))); }

function drawRail() {
  const canvas = $('rail'), ctx = canvas.getContext('2d');
  const w = canvas.width = Math.max(1, Math.round(canvas.clientWidth * devicePixelRatio)), h = canvas.height = Math.round(canvas.clientHeight * devicePixelRatio);
  const status = railTrack()?.status ?? worstStatus(swing.tracks), count = (kind) => swing.gaps.filter((gap) => gap.status === kind).length;
  swing.gaps = gapsOf(status);
  railColumns(status, w).forEach((value, x) => {
    const stripes = value === FRAME_STATUS.SHORT_GAP;
    ctx.fillStyle = ['#3f8f7f', '#4a3510', '#ff4d3d'][value]; ctx.fillRect(x, 0, 1, h);
    ctx.fillStyle = '#ffb020';
    for (let y = 0; stripes && y < h; y++) if ((x + y) % 6 < 3) ctx.fillRect(x, y, 1, 1);
  });
  canvas.setAttribute('aria-label', `Frame status: ${count(FRAME_STATUS.SHORT_GAP)} short gaps, ${count(FRAME_STATUS.DROPOUT)} dropouts`);
  $('gap').disabled = swing.gaps.length === 0;
}

function resize() {
  const { clientWidth: w, clientHeight: h } = $('stage');
  renderer.setPixelRatio(devicePixelRatio); renderer.setSize(w, h, false);
  camera.aspect = w / h; camera.updateProjectionMatrix();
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
  orbit.distance = Math.max(1, box.getSize(point).length() * 1.1);
}

function captureTracks(parsed) {
  const tracks = parsed.items.filter((item) => ['X', 'Y', 'Z'].every((axis) => axis in parsed.itemMap[item])).map((item) => buildTrack(parsed, item));
  if (tracks.length === 0) throw new Error('No item has X, Y, Z channels.');
  return tracks;
}

/** Replace the scene only after the whole capture has been read. */
function load(parsed, source) {
  const tracks = captureTracks(parsed);
  stop();
  removeGhost();
  for (const child of [...scene.children]) scene.remove(child);
  swing?.traces.forEach((view) => view.dispose());
  swing?.skeleton.objects.forEach(({ geometry, material }) => { geometry.dispose(); material.dispose(); });
  const traces = tracks.filter(({ item }) => item in TRACE_COLORS).map((track) => createTraceView(THREE, track, TRACE_COLORS[track.item]));
  swing = { tracks, traces, skeleton: createSkeleton(tracks), gaps: [], frame: 0, last: tracks[0].frames - 1, rate: parsed.sampleRate, playbackRate: parsed.playbackRate };
  swing.pins = parsed.rows.length >= 10 ? eventPins(parsed.rows.length) : null;
  updatePins();
  scene.add(...swing.skeleton.objects, ...traces.map((view) => view.object));
  frameCamera(tracks);
  const grid = new THREE.GridHelper(4, 16, 0x36505d, 0x22343e);
  // The floor sits under the body; a swung club may pass below its lowest sensor.
  const floor = measuredBox(tracks.filter(({ item }) => item !== 'Club')).min.z;
  grid.rotation.x = Math.PI / 2; grid.position.copy(orbit.target).setZ(Number.isFinite(floor) ? floor : 0);
  scene.add(grid);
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

const pinNames = ['Address', 'Takeaway', 'Lead arm parallel', 'Top', 'Early downswing', 'Shaft parallel', 'Impact', 'Release', 'Follow-through', 'Finish'];
$('eventIndex').replaceChildren(...pinNames.map((name, i) => new Option(`P${i + 1} · ${name}`, String(i))));
$('eventIndex').value = '3';
const selectedPin = () => Number($('eventIndex').value);
const nativeStamp = (frame, rate) => rate ? `${frame} · ${(frame / rate).toFixed(4)} s` : `${frame} · no clock`;

function displayGhost(frame) {
  if (!ghost) return;
  const mapped = ghostFrame(swing.pins, ghost.pins, frame);
  for (const object of ghost.skeleton.objects) object.visible = mapped !== null;
  if (mapped !== null) ghost.skeleton.show(mapped);
  $('ghostTime').textContent = mapped === null ? 'Ghost outside P1–P10' : `Ghost · ${nativeStamp(mapped, ghost.rate)}`;
}

function updateSlider(id, capture) {
  const i = selectedPin(), pins = capture.pins, frame = pins.frames[i];
  const [min, max] = pins.bounds(i);
  const slider = $(id + 'Pin');
  slider.min = min; slider.max = max; slider.value = frame;
  const kind = pins.edited(i) ? 'Edited' : 'Guide';
  $(id + 'Label').textContent = `${id === 'ghost' ? 'Ghost' : 'Main'} · ${kind} · ${nativeStamp(frame, capture.rate)}`;
}

function updatePins() {
  $('events').hidden = !swing.pins;
  $('ghostRow').hidden = $('clearGhost').hidden = !ghost;
  $('addGhost').textContent = ghost ? 'Replace ghost' : 'Open ghost RW3';
  if (swing.pins) updateSlider('primary', swing);
  if (ghost) updateSlider('ghost', ghost);
}

function focusEvent() {
  updatePins();
  seek(swing.pins.frames[selectedPin()]);
}

function removeGhost() {
  ghostGeneration++;
  if ($('error').textContent.startsWith('Cannot open ghost:')) $('error').textContent = '';
  if (!ghost) return;
  for (const object of ghost.skeleton.objects) {
    scene.remove(object);
    object.dispose?.();
    object.geometry.dispose();
    object.material.dispose();
  }
  ghost = null;
  $('ghostTime').textContent = '';
}

async function openGhost(file) {
  if (!file || !swing.pins) return;
  const request = ++ghostGeneration;
  try {
    const text = await file.text();
    if (request !== ghostGeneration) return;
    const parsed = parseRW3(text, file.name);
    const pins = eventPins(parsed.rows.length), tracks = captureTracks(parsed);
    if (measuredBox(tracks).isEmpty()) throw new Error('No measured positions.');
    const skeleton = createSkeleton(tracks, true);
    removeGhost();
    ghost = { skeleton, pins, rate: parsed.sampleRate };
    scene.add(...skeleton.objects);
    frameCamera([...swing.tracks, ...tracks]);
    $('error').textContent = '';
    focusEvent();
  } catch (error) {
    if (request === ghostGeneration) $('error').textContent = `Cannot open ghost: ${error.message}`;
  }
}

$('events').ontoggle = resize;
$('eventIndex').onchange = focusEvent;
$('resetPins').onclick = () => { swing.pins.reset(); ghost?.pins.reset(); focusEvent(); };
$('primaryPin').oninput = (e) => { swing.pins.set(selectedPin(), Number(e.target.value)); focusEvent(); };
$('ghostPin').oninput = (e) => { ghost.pins.set(selectedPin(), Number(e.target.value)); focusEvent(); };
$('addGhost').onclick = () => $('ghostFile').click();
$('ghostFile').onchange = (e) => { openGhost(e.target.files[0]); e.target.value = ''; };
$('clearGhost').onclick = () => { removeGhost(); updatePins(); frameCamera(swing.tracks); render(); };
new ResizeObserver(resize).observe($('stage'));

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
window.onresize = resize;
$('demo').click();
