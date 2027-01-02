/** SwingLab viewer page. File text reaches the page only through textContent. */
import { SKELETON_PAIRS, computeIntegrity, generateDemoRW3, parseRW3 } from '../rw3_viewer/core.mjs';
import { C3D_MAX_BYTES, parseC3D } from './capture.mjs';
import { FRAME_STATUS, buildTrack, describeFrame, gapsOf, nextGap, pickSample, railColumns, worstStatus } from './traces.mjs';
import { captureMetrics } from './metrics.mjs';
import { createCenterOverlay } from './planes.mjs';
import { axialMetrics } from './axial.mjs';
import { fillTrack } from './gap_fill.mjs';
import { CAMERA_PRESETS, addressView, cameraPreset } from './camera_presets.mjs';
import { setupCohort } from './cohort_view.mjs';
import { TRACE_PRESETS, createSelection, groupItems, jointLabel, presetItems } from './trace_drawer.mjs';
import { calibrateDelivery, deliveryAt } from './delivery.mjs';
import { createTraceView } from './trace_view.mjs';
import { eventPins, ghostFrame } from './pins.mjs';
import { LANDMARK_NAMES, landmarkDeltas, renderViews, showDeltas, splitViewports, syntheticReferenceRW3 } from './compare.mjs';
import { analyzePlanes } from './planes.mjs';
import { REPORT_SNAPSHOT_EVENTS, buildReportHtml, hasEncodedFrames, planVideoExport, snapshotCaption } from './export.mjs';
import { loadBackdropMode, resolveBackdrop, saveBackdropMode } from './backdrop.mjs';
import { createCoach } from './coach_view.mjs';

import { confirmAxes, inspectCapture, rotateAxes, sensorTriad, signedAxes, signedMotion, triadWarnings } from './inspector.mjs';
import { createPlaybackStep } from './playback.mjs';

const $ = (id) => document.getElementById(id);
const TRAIL_FRAMES = 160, HOVER_RADIUS_PX = 12, ANY_JOINT = 'Worst of all joints';
const renderer = new THREE.WebGLRenderer({ canvas: $('scene'), antialias: true, preserveDrawingBuffer: true });
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(40, 1, 0.01, 100);
const orbit = { yaw: 0.5, pitch: 0.15, distance: 4, target: new THREE.Vector3() };
const MEASURED = new THREE.Color(0xe6eef0), ESTIMATED = new THREE.Color(0xffb020), WARNING = new THREE.Color(0xff5129), GHOST = new THREE.Color(0xff93ca);
const point = new THREE.Vector3(), matrix = new THREE.Matrix4();
let ghost = null, ghostGeneration = 0;
let swing = null, timer = 0, generation = 0, deferRender = false;
// Export state (#17943): notes belong to the capture on screen; a take belongs to its recorder.
const coachNotes = [];
let videoTimer = 0, activeVideo = null;
const selection = createSelection();
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
camera.up.set(0, 0, 1);
scene.background = new THREE.Color(0x0f1a21);
const backdropStorage = () => { try { return window.localStorage; } catch { return null; } };
let backdropMode = loadBackdropMode(backdropStorage()), backdropGroup = null, backdropParts = {}, floorGrid = null;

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

/** Parkland meshes built once from the resolved spec; visibility is toggled by applyBackdrop. */
function buildBackdrop(spec) {
  const group = new THREE.Group(), parts = {};
  const dome = new THREE.Mesh(new THREE.SphereGeometry(60, 24, 12), new THREE.MeshBasicMaterial({ map: backdropTexture('sky'), side: THREE.BackSide, fog: false }));
  dome.name = 'skyDome'; dome.rotation.x = Math.PI / 2; // sphere poles are Y; world up here is Z
  dome.renderOrder = -2; parts.skyDome = dome; group.add(dome);
  const fairway = new THREE.Mesh(new THREE.PlaneGeometry(spec.fairway.lengthM, spec.fairway.widthM), new THREE.MeshLambertMaterial({ map: backdropTexture('fairway', spec.fairway.mowStripes) }));
  // A swung club may pass below the floor, so the ground is painted first and never hides measured data.
  fairway.material.depthWrite = false; fairway.renderOrder = -1;
  fairway.receiveShadow = true;
  fairway.name = 'fairway'; parts.fairway = fairway; group.add(fairway);
  const greenGroup = new THREE.Group(); greenGroup.name = 'green';
  const green = new THREE.Mesh(new THREE.CircleGeometry(4, 24), new THREE.MeshLambertMaterial({ color: 0x8fd07a }));
  green.position.set(spec.green.distanceM, 0, 0.01); greenGroup.add(green);
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 2.2, 6), new THREE.MeshBasicMaterial({ color: 0xf2f2f2 }));
  pole.rotation.x = Math.PI / 2; pole.position.set(spec.green.distanceM, 0, 1.1); greenGroup.add(pole);
  const flag = new THREE.Mesh(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, 0, 0, 0.7, 0, -0.22, 0, 0, -0.45]), 3)), new THREE.MeshBasicMaterial({ color: 0xd93a2b, side: THREE.DoubleSide }));
  flag.position.set(spec.green.distanceM, 0, 2.2); greenGroup.add(flag);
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
  if (floorGrid) floorGrid.visible = spec.grid.visible || Boolean(swing?.centers?.ground.visible);
  if (backdropParts.skyDome) backdropParts.skyDome.visible = spec.skyDome.visible;
  if (backdropParts.fairway) backdropParts.fairway.visible = spec.fairway.visible;
  if (backdropParts.green) backdropParts.green.visible = spec.green.visible;
  if (swing) {
    swing.studio.setBackdrop(spec);
    // Only measured joints follow the backdrop. A material tint would also darken the amber of estimated ones.
    MEASURED.setHex(spec.mode === 'studio-dark' ? 0xe6eef0 : 0x24333c);
    swing.skeleton.show(swing.frame);
    measuredOverlay(swing);
    swing.skeleton.objects[1].material.color.setHex(spec.mode === 'studio-dark' ? 0x8fa6b0 : 0x3c5563);
    showTraces();
  }
  render();
}

function trailStart() {
  const {frame,replay} = swing;
  const start = replay ? replay.starts[replay.frames[frame].take] : 0;
  return Math.max(start, frame - TRAIL_FRAMES);
}
const railTrack = () => swing.tracks.find((track) => track.item === $('joint').value);

// Mix compares a reference only against a whole pose on one shared source clock.
const soloMix = () => mixer.active
  && ($('layout').value==='solo' || $('isolate').value!=='both' || !$('linkClocks').checked);
const splitOn = () => !swing?.replay && Boolean(ghost) && !soloMix() && $('split').checked;
const viewNames = ['Player A', 'Reference'].map((name) => {
  const label = Object.assign(document.createElement('span'), { className: 'view-name', textContent: name, hidden: true });
  $('stage').append(label);
  return label;
});
const stageViews = () => splitViewports($('stage').clientWidth || 1, $('stage').clientHeight || 1);

/** One view, or Player A beside the reference, each framed on its own golfer. */
function render() {
  if (deferRender) return;
  const split = splitOn(), { clientWidth: w, clientHeight: h } = $('stage');
  const views = split ? stageViews() : [{ x: 0, y: 0, w, h }];
  viewNames.forEach((label, i) => {
    const subject = i ? ghost : swing;
    label.hidden = i ? !split : !(split || swing && mixer.active);
    if (!label.hidden) {
      const tag = subject?.skeleton.clubLabel ?? 'Markers only';
      const caption = (i ? 'Reference' : 'Player A')+' · '+tag
        + (!i && !split && ghost && !soloMix() ? ' · Reference Overlay' : '');
      if (label.textContent!==caption) label.textContent=caption;
    }
    if (!label.hidden) Object.assign(label.style, { left: `${views[i].x + 8}px`, top: `${views[i].y + views[i].h - 30}px` });
  });
  camera.aspect = Math.max(1, views[0].w) / Math.max(1, views[0].h); camera.updateProjectionMatrix();
  // Frame each viewport after layout changes without resetting the user's orbit or zoom.
  const { yaw, pitch } = orbit;
  const arms = swing?.studio?.armBounds;
  const target = arms ? arms.getCenter(new THREE.Vector3()) : orbit.target;
  const widthFactor = split ? 1 : .58;
  let distance = orbit.distance * Math.min(1.8, Math.max(1, widthFactor / camera.aspect));
  if (arms) {
    const size = arms.getSize(new THREE.Vector3());
    const span = Math.max(size.z, Math.hypot(size.x,size.y)/camera.aspect, .55);
    distance = (span + .33) * 1.65 * orbit.distance / swing.studio.home.distance;
  }
  const flat = distance * Math.cos(pitch);
  camera.position.set(target.x + flat * Math.cos(yaw), target.y + flat * Math.sin(yaw), target.z + distance * Math.sin(pitch));
  camera.lookAt(target);
  if (!split) return renderer.render(scene, camera);
  const home = camera.position.clone();
  views[0].hide = ghost.studio ? [...ghost.skeleton.objects,ghost.studio.object] : ghost.skeleton.objects;
  views[1].hide = [guides, swing.studio.figure, ...swing.skeleton.objects, ...swing.traces.map((view) => view.object)];
  if (swing.centers) views[1].hide.push(swing.centers.object);
  renderViews(renderer, h, views, (view) => {
    camera.position.copy(home);
    if (view === views[1]) camera.position.add(ghost.offset);
    renderer.render(scene, camera);
  });
  camera.position.copy(home);
}

const isPlaced = (track, frame) => track.status[frame] <= FRAME_STATUS.INTERPOLATED;

/** Joints and bones; a joint without a position is hidden, with every bone that needs it. A ghost is pink, drawn over the solid figure and has no triad warnings. */
function createSkeleton(tracks, { parsed = null, overlay = false }) {
  const warnings = new Map(parsed ? tracks.map((track) => [track, triadWarnings(parsed, track)]) : []);
  const tint = overlay ? { transparent: true, opacity: 0.72, depthTest: false, depthWrite: false } : {};
  const byItem = new Map(tracks.map((track) => [track.item, track]));
  const club = createClubView(tracks,overlay,tint);
  const bones = SKELETON_PAIRS.filter(([,b])=>b!=='Club').map(([a, b]) => [byItem.get(a), byItem.get(b)]).filter(([a, b]) => a && b);
  const joints = new THREE.InstancedMesh(new THREE.SphereGeometry(0.022, 16, 12), new THREE.MeshBasicMaterial({ ...tint, depthTest: false, depthWrite: false }), tracks.length);
  // Allocated before the first render: r128 compiles instance colors in only when they exist.
  joints.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(3 * tracks.length), 3);
  const position = new THREE.BufferAttribute(new Float32Array(6 * bones.length), 3);
  const lines = new THREE.LineSegments(new THREE.BufferGeometry().setAttribute('position', position), new THREE.LineBasicMaterial({ color: overlay ? 0xff93ca : 0x8fa6b0, ...tint }));
  // Transparent reference markers must render after the fitted reference skin.
  for (const object of [joints, lines, ...club.objects]) object.renderOrder = 2;
  joints.frustumCulled = lines.frustumCulled = false;
  return {
    objects: [joints, lines, ...club.objects],
    show(frame) {
      joints.visible = lines.visible = true;
      this.clubLabel = club.show(frame);
      let vertex = 0, drawn = 0;
      for (const track of tracks) {
        if (!isPlaced(track, frame)) continue;
        joints.setColorAt(drawn, warnings.get(track)?.[frame] ? WARNING : !track.valid[frame] ? ESTIMATED : overlay ? GHOST : MEASURED);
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

const targetArrow = new THREE.ArrowHelper(new THREE.Vector3(1,0,0), new THREE.Vector3(), 0.8, 0x27b7e8);
const reading = (n, unit, digits = 1) => Number.isFinite(n) ? n.toFixed(digits) + unit : 'Unavailable';

function captureSummary(parsed, tracks) {
  const q = inspectCapture(parsed, tracks);
  const rate = parsed.sampleRate ? parsed.sampleRate + ' Hz' : 'Rate unavailable';
  $('quality').textContent = `${rate} · ${parsed.units} · ${q.missing}/${q.total} missing positions (${(100*q.missing/q.total).toFixed(2)}%) · ${q.nonfinite} nonfinite cells`;
  $('lengths').textContent = `Max link drift ${reading(q.driftMm, ' mm')} · Peak residual ${reading(q.residualMm, ' mm')}`;
}

function showInspector(frame) {
  const track = railTrackAt(frame), raw = sensorTriad(swing.parsed, track, frame);
  $('triad').dataset.bad = String(raw?.valid === false);
  const edges = raw ? `X ${reading(raw.xMm, ' mm', 2)} · Y ${reading(raw.yMm, ' mm', 2)} · ${reading(raw.angle, '°', 2)} · ${raw.valid ? 'within tolerance' : 'outside tolerance'}` : 'Unavailable';
  $('triad').textContent = `${track.item} triad · ${edges}`;
  const motion = signedMotion(swing.tracks, frame, swing.axes);
  $('signed').textContent = motion ? `Path ${reading(motion.pathDeg, '°')} · Sway ${reading(motion.swayMm, ' mm')} · Blue arrow points toward target`
    : swing.parsed.duplicateColumns ? 'Unavailable · Duplicate channel names.'
    : $('confirmAxes').disabled ? 'Unavailable · Choose perpendicular axes.' : 'Unavailable · Confirm both axes to see path, sway and target.';
}

function clearAxes() {
  swing.axes = null;
  refreshGrip();
  targetArrow.visible = false;
  $('confirmAxes').disabled = $('upAxis').value[1] === $('targetAxis').value[1] || swing.parsed.duplicateColumns;
  $('confirmAxes').textContent = 'Confirm Axes';
}
for (const id of ['upAxis', 'targetAxis']) {
  $(id).replaceChildren(...signedAxes.map(axis => new Option(axis, axis)));
  $(id).onchange = () => { clearAxes(); show(swing.frame); };
}
$('confirmAxes').onclick = () => {
  swing.axes = rotateAxes(confirmAxes($('upAxis').value, $('targetAxis').value), swing.rotation);
  refreshGrip();
  targetArrow.position.copy(orbit.target);
  targetArrow.setDirection(point.fromArray(swing.axes.target));
  targetArrow.visible = true;
  $('confirmAxes').textContent = 'Axes Confirmed';
  show(swing.frame);
};
$('inspector').ontoggle = () => { if (swing) show(swing.frame); };
const metricNames = {
  tilt: 'Pelvic Tilt', obliquity: 'Pelvic Obliquity', xFactor: 'X-Factor',
  leftArm: 'Left Arm', rightArm: 'Right Arm', bend: 'Shaft Bend', sequence: 'Peak Sequence',
};
function metricText(key, { tag, value, reason }) {
  if (tag === 'UNOBSERVABLE') return reason;
  if (key === 'sequence') return value.map(p => p.item + ' ' + p.timeMs.toFixed(1) + ' ms').join(' · ');
  if (key === 'bend') return value.toFixed(1) + ' mm';
  return [value].flat().map(angle => angle.toFixed(1) + '°').join(' / ');
}

const metricCells = Object.entries(metricNames).map(([key, name]) => {
  const cell = document.createElement('div'), label = document.createElement('strong');
  const tag = document.createElement('small'), result = document.createElement('span');
  label.textContent = name;
  cell.append(label, tag, result);
  $('measurements').append(cell);
  return values => {
    const metric = values[key];
    tag.textContent = tag.dataset.tag = metric.tag;
    result.textContent = metricText(key, metric);
  };
});

function showDelivery() {
  if (!$('delivery').open) return;
  const values = deliveryAt(swing.parsed, swing.frame, swing.calibration);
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
    swing.calibration = calibrateDelivery(swing.parsed, swing.frame, {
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

const guides = new THREE.Group();
const coach = createCoach(THREE, guides, seek, render);

const eventFields = ['address', 'top', 'impact'];
const angleText = (value) => (Number.isFinite(value) ? `${value.toFixed(1)}°` : 'Unavailable');

function showAngle() {
  $('angle').textContent = angleText(swing.axial?.separation[swing.frame]);
}

const centerPlanes = $('centerPlanes'), centerGround = $('centerGround');
function showCenters() {
  const view = swing.centers;
  if (view) {
    view.planes.visible = centerPlanes.getAttribute('aria-pressed') === 'true';
    view.ground.visible = centerGround.getAttribute('aria-pressed') === 'true';
    view.show(trailStart(), swing.frame);
  }
  floorGrid.visible = resolveBackdrop(backdropMode).grid.visible || Boolean(view?.ground.visible);
  render();
}
for (const button of [centerPlanes, centerGround]) {
  button.onclick = () => {
    button.setAttribute('aria-pressed', String(button.getAttribute('aria-pressed') !== 'true'));
    showCenters();
  };
}

function resetCenters() {
  if (swing.centers) {
    scene.remove(swing.centers.object);
    swing.centers.dispose();
  }
  swing.centers = createCenterOverlay(THREE, swing.tracks, {
    confirmed: swing.frameConfirmed, address: $('address').valueAsNumber, floor: floorGrid.position.z,
  });
  centerPlanes.disabled = centerGround.disabled = !swing.centers;
  if (swing.centers) scene.add(swing.centers.object);
  else for (const button of [centerPlanes, centerGround]) button.setAttribute('aria-pressed', 'false');
  $('centerStatus').textContent = !swing.frameConfirmed ? 'Unavailable · Confirm Up and Target in the frame controls.'
    : !swing.centers ? 'Unavailable · Set Address where both centers are measured.'
    : 'Teal pelvis · Pink chest · Gold gap · Blue target line · Estimated floor';
  showCenters();
}

function updateRotation() {
  const [address, top, impact] = eventFields.map((id) => $(id).valueAsNumber);
  const lead = $('axialLead').value;
  swing.axial = null;
  $('peaks').textContent = '';
  if (![address, top, impact].every(Number.isInteger) || !lead) {
    $('axial').textContent = 'Set all three event frames and select the lead arm.';
  } else if (address < 0 || address >= top || top >= impact || impact > swing.last) {
    $('axial').textContent = `Use 0 ≤ Address < Top < Impact ≤ ${swing.last}.`;
  } else {
    const data = axialMetrics(swing.parsed, { address, top, impact, lead });
    swing.axial = data;
    const at = data.stretchFrame === null ? '' : ` at frame ${data.stretchFrame}`;
    $('axial').textContent = `Top ${angleText(data.separation[top])} · Stretch ${angleText(data.stretch)}${at}`;
    $('peaks').textContent = data.peaks ? `Axial peaks by frame · ${data.peaks.map((p) => (
      p.frame === null ? `${p.segment} no axial peak` : `${p.segment} ${p.rate.toFixed(1)}°/s at ${p.frame}`
    )).join(' · ')}` : 'Axial peaks unavailable. Check the clock and sensor orientations.';
  }
  showAngle();
}

function show(frame) {
  if (!swing.replay) coach.show(frame);
  swing.frame = frame;
  $('frame').value = frame;
  $('time').textContent = swing.rate ? `${(frame / swing.rate).toFixed(4)} s` : `Frame ${frame}`;
  $('status').textContent = frameDescription(railTrackAt(frame), frame);
  if (swing.replay) layerControls.show(frame);
  else {
    showAngle();
    if ($('inspector').open || frame === 0) showInspector(frame);
    const values = swing.metrics(frame);
    for (const update of metricCells) update(values);
    showDelivery();
  }
  const visibleFrame = mixer.active ? mixer.draw(frame) : frame;
  swing.skeleton.show(visibleFrame);
  $('fitStatus').textContent = swing.studio.show(visibleFrame);
  measuredOverlay(swing);
  if (swing.centers?.ground.visible) swing.centers.show(trailStart(), frame);
  displayGhost(frame);
  $('fitQuality').hidden=!(swing.studio.failedQualityCheck ||
    (ghost?.studio?.object.visible && ghost.studio.failedQualityCheck));
  for (const view of swing.traces) if (view.object.visible) view.show(trailStart(), frame);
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
  if (swing) drawRail();
  render();
}

/** On a narrow window an open side panel takes its own space, so the swing stays in view below it. */
function fitStage() {
  const apart = window.innerWidth <= 720 && $('views').querySelector('details[open]') && !document.body.classList.contains('compact');
  const below = $('tools').offsetHeight ? $('tools') : mixer.active ? $('workspace') : $('bar');
  // A hidden panel measures zero, so this is the foot of the panels on screen.
  const top = Math.max(...[...$('views').children].map((panel) => panel.getBoundingClientRect().bottom));
  const end = window.innerHeight - below.getBoundingClientRect().top;
  // Side by side on a wide window, both views keep clear of the header, tools and open panels.
  let inset = apart ? `${Math.ceil(top)}px 0 ${Math.ceil(end)}px` : '';
  if (window.innerWidth > 720 && !document.body.classList.contains('compact'))
    inset = Math.ceil($('head').getBoundingClientRect().bottom)+'px 0 '+Math.ceil(end)+'px';
  if (swing?.replay) inset = `${Math.ceil($('layerBanner').getBoundingClientRect().bottom)}px 0 ${Math.ceil(end)}px`;
  if (window.innerWidth > 720 && splitOn() && !document.body.classList.contains('compact')) {
    const box = (element) => element.getBoundingClientRect(), panel = $('views').querySelector('details[open]');
    const sides = [box($('head')).bottom, window.innerWidth - box($('drawer')).left, window.innerHeight - box(below).top, panel ? box(panel).right + 8 : Math.max(...[...$('views').querySelectorAll('details')].map(el=>box(el).right))+8];
    inset = sides.map((px) => `${Math.ceil(px)}px`).join(' ');
  }
  if (!swing?.replay && document.body.classList.contains('compact')) inset='0 0 '+Math.ceil(end)+'px';
  $('stage').style.inset = inset;
}

/** Bounds of every measured sample; empty when nothing was measured. */
function measuredBox(tracks) {
  const box = new THREE.Box3();
  for (const track of tracks) for (let f = 0; f < track.frames; f++) if (track.valid[f]) box.expandByPoint(point.fromArray(track.positions, 3 * f));
  return box;
}
/** The grid and backdrop sit under the body; a swung club may pass below its lowest sensor. */
function placeFloor(tracks) {
  const center = measuredBox(tracks).getCenter(new THREE.Vector3()), floor = measuredBox(tracks.filter(({ item }) => item !== 'Club')).min.z;
  center.setZ(Number.isFinite(floor) ? floor : 0);
  floorGrid = new THREE.GridHelper(4, 16, 0x36505d, 0x22343e);
  floorGrid.rotation.x = Math.PI / 2;
  floorGrid.position.copy(center); backdropGroup.position.copy(center);
  scene.add(floorGrid);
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
    return {...track, sourcePositions, positions, ...(track.targets ? {targets:applyFrameRotation(track.targets,matrix)} : {}), ...(track.club ? {club:applyFrameRotation(track.club,matrix)} : {})};
  });
}
/* frame-end */

function captureTracks(parsed) {
  const tracks = parsed.items.filter((item) => ['X', 'Y', 'Z'].every((axis) => axis in parsed.itemMap[item])).map((item) => fillTrack(buildTrack(parsed, item), parsed.sampleRate));
  if (tracks.length === 0) throw new Error('No item has X, Y, Z channels.');
  tracks[0].targets = fitTracks(parsed);
  const club = tracks.find(t=>t.item==='Club');
  if (club) club.club = digitizedClub(parsed);
  return tracks;
}

/** Replace the scene only after the whole capture has been read. */
function load(parsed, source, override, anchors = []) {
  // Gaps are filled in source axes, then rotated: hover text keeps source coordinates for estimates too.
  const raw = captureTracks(parsed);
  const state = resolveFrame(raw,parsed.meta,override);
  // The frame table is Three.js +Y up; this scene is +Z up, so (x, y, z) becomes (x, -z, y).
  const [x, y, z] = state.matrix;
  const rotation = [x, z.map((v) => -v), y];
  const tracks = applyFrameRotation(raw, rotation);
  mixer.leave();
  layerControls.leave();
  layerControls.reset();
  // New axes for the same recording keep its pins and ghost; another recording clears them.
  const sameRecording = swing?.parsed === parsed;
  const kept = sameRecording ? { pins: swing.pins, ghost } : {};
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
  if (override?.confirmed) { // Same axes: no rebuild, only the badge, warnings and confirmation gate.
    swing.frameConfirmed = !parsed.duplicateColumns;
    resetCenters();
    return;
  }
  stop();
  removeGhost();
  if (!sameRecording) resetCaptureExport();
  for (const child of [...scene.children]) scene.remove(child);
  scene.add(backdropGroup, targetArrow);
  swing?.centers?.dispose();
  swing?.studio.dispose();
  floorGrid?.geometry.dispose(); floorGrid?.material.dispose();
  swing?.traces.forEach((view) => view.dispose());
  swing?.skeleton.objects.forEach(({ geometry, material }) => { geometry.dispose(); material.dispose(); });
  const traces = tracks.map((track) => createTraceView(THREE, track));
  const display = tracks.map(track => ({...track}));
  swing = { display, metrics: captureMetrics(parsed), parsed, tracks, traces, skeleton: createSkeleton(display, { parsed }), view: addressView(tracks), gaps: [], frame: 0, last: tracks[0].frames - 1, rate: parsed.sampleRate, playbackRate: parsed.playbackRate, up: state.up, rotation, filename: source === 'Local file' ? parsed.fileName : source };
  swing.frameConfirmed = false; // Only the Confirm control sets this.
  $('upAxis').value = state.up; $('targetAxis').value = state.target;
  clearAxes(); captureSummary(parsed, tracks);
  $('deliveryTarget').value = $('loftInput').value = '';
  $('lead').value = 'L';
  clearDelivery();
  swing.pins = kept.pins ?? (parsed.rows.length >= 10 ? eventPins(parsed.rows.length) : null);
  if (kept.ghost) placeGhost(kept.ghost);
  updatePins();
  scene.add(...swing.skeleton.objects, ...traces.map((view) => view.object));
  placeFloor(tracks);
  swing.studio = createStudio(THREE, display, measuredBox(tracks), floorGrid.position.z);
  swing.studio.tint($('sides').checked); scene.add(swing.studio.object);
  deferRender = true;
  try {
    resize(); aim('Home');
    scene.add(guides);
    coach.reset(swing, floorGrid.position.z, parsed.captureId && `${parsed.captureId}:${state.up}:${state.target}`);
    listJoints(); pickTraces(presetItems('Club+Hands', tracks));
    applyBackdrop(backdropMode);
    $('joint').replaceChildren(...[ANY_JOINT, ...tracks.map(({ item }) => item)].map((name) => new Option(name, name)));
    $('frame').max = swing.last; $('error').textContent = '';
    for (const button of $('cameras').children) button.title = swing.view.assumed ? 'Facing assumed: no shoulder sensors' : '';
    $('summary').textContent = `${source} · ${swing.last + 1} frames · ${computeIntegrity(parsed).malformedRows} incomplete rows`;
    eventFields.forEach((id, i) => {
      $(id).max = swing.last;
      if (!sameRecording) $(id).value = anchors[i] ?? '';
    });
    if (!sameRecording) $('axialLead').value = anchors[3] ?? '';
    updateRotation();
    resetCenters();
    drawRail();
  } finally {
    deferRender = false;
  }
  show(0);
}

/** Another capture is another player: drop the notes and player details, and cancel any take. */
function resetCaptureExport() {
  stopVideo(false);
  coachNotes.length = 0;
  $('reportPlayer').value = $('noteText').value = $('exportStatus').textContent = '';
}

/** Point the camera at a named preset. */
function aim(name) {
  const { target, ...angles } = cameraPreset(name, swing.view);
  const home = name==='Home' && swing.studio.home;
  if (home) Object.assign(angles,{distance:home.distance,pitch:.07});
  orbit.target.fromArray(home ? home.target : target);
  Object.assign(orbit, angles); render();
}

const button = (label, action) => { const element = document.createElement('button'); element.textContent = label; element.onclick = action; return element; };
/** One labelled checkbox per joint, by anatomical group. */
function listJoints() {
  $('joints').replaceChildren(...groupItems(swing.tracks.map(({ item }) => item)).map(({ name, items }) => {
    const group = document.createElement('fieldset'), legend = document.createElement('legend');
    legend.textContent = name;
    group.append(legend, ...items.map((item) => {
      const label = document.createElement('label'), box = document.createElement('input'), swatch = document.createElement('i');
      box.type = 'checkbox'; box.value = item; swatch.className = 'swatch';
      box.onchange = () => { selection.toggle(item, box.checked); showTraces(); };
      label.append(box, jointLabel(item), swatch);
      return label;
    }));
    return group;
  }));
}
function pickTraces(items) { selection.replace(items); showTraces(); }
/** Bring boxes, swatches and lines in step with the selection. */
function showTraces() {
  const colorOf = (item) => selection.color(item, backdropMode !== 'studio-dark');
  for (const box of $('joints').querySelectorAll('input')) {
    const color = colorOf(box.value), swatch = box.parentElement.lastChild;
    box.checked = color !== null;
    swatch.hidden = color === null;
    if (color !== null) swatch.style.background = `#${color.toString(16).padStart(6, '0')}`;
  }
  for (const view of swing.traces) {
    const color = colorOf(view.track.item);
    view.object.visible = color !== null;
    if (color !== null) { view.setColor(color); view.show(trailStart(), swing.frame); }
  }
  $('warning').textContent = selection.warning();
  render();
}
function setCompact(on) {
  document.body.classList.toggle('compact', on);
  $('toggle').textContent = on ? 'Controls' : 'Hide controls'; $('toggle').ariaExpanded = String(!on);
  if (swing) {fitStage();drawRail();}
}

/** The demo loses the club briefly and the lead hand for longer. */
function demoCapture() {
  const parsed = parseRW3(demoClubRW3(generateDemoRW3()), 'demo.rw3');
  for (const [item, start, end] of [['Club', 126, 129], ['Club', 150, 162], ['LHand', 60, 62]]) {
    for (const axis of ['X', 'Y', 'Z']) for (let f = start; f <= end; f++) parsed.rows[f][parsed.itemMap[item][axis]] = Number.NaN;
  }
  parsed.captureId = 'swinglab-demo-v1';
  return parsed;
}
async function openFile(file) {
  if (!file) return;
  const request = ++generation;
  const failed = error => {
    if (request === generation) $('error').textContent = `Cannot open this file: ${error.message}`;
  };
  try {
    if (file.name.toLowerCase().endsWith('.c3d') && file.size > C3D_MAX_BYTES)
      throw new RangeError('C3D exceeds 32 MiB.');
    const bytes = await file.arrayBuffer();
    if (request !== generation) return;
    const parsed = file.name.toLowerCase().endsWith('.c3d') ? parseC3D(bytes) : parseRW3(new TextDecoder().decode(bytes), file.name);
    if (globalThis.crypto?.subtle) {
      const digest = await crypto.subtle.digest('SHA-256', bytes);
      parsed.captureId = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('');
    }
    if (request === generation) {
      if (libraryUpload) libraryUpload(parsed,mixer.active);
      else load(parsed, 'Local file');
    }
  } catch (error) { failed(error); }
}

$('eventIndex').replaceChildren(...LANDMARK_NAMES.map((name, i) => new Option(`P${i + 1} · ${name}`, String(i))));
$('eventIndex').value = '3';
const selectedPin = () => Number($('eventIndex').value);
const nativeStamp = (frame, rate) => rate ? `${frame} · ${(frame / rate).toFixed(4)} s` : `${frame} · no clock`;

function measuredOverlay(subject) {
  if (subject.studio.figure.visible && (!$('markers').checked || subject.studio.mixed))
    for (const object of subject.skeleton.objects) object.visible = false;
}
$('markers').onchange = () => show(swing.frame);

function displayGhost(frame) {
  if (!ghost || swing.replay) return;
  const mapped = soloMix() ? null : mixer.active && ghost.sync
    ? ghostFrame(swing.sync,ghost.sync,frame) : ghostFrame(swing.pins,ghost.pins,frame);
  for (const object of ghost.skeleton.objects) object.visible = mapped !== null;
  if (ghost.studio) {
    ghost.studio.object.visible = mapped !== null;
    if (ghost.studio.object.visible) ghost.studio.show(mapped);
  }
  if (mapped !== null) { ghost.skeleton.show(mapped); measuredOverlay(ghost); }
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
  if (!swing.pins) $('events').open = false;
  $('ghostRow').hidden = $('clearGhost').hidden = !ghost;
  $('addGhost').textContent = ghost ? 'Replace ghost' : 'Open ghost RW3';
  if (swing.pins) updateSlider('primary', swing);
  if (ghost) updateSlider('ghost', ghost);
  $('splitRow').hidden = $('deltaRow').hidden = !ghost;
  updateDeltas();
}

/** Recomputed only while the table is open. */
function updateDeltas() {
  if (!ghost || !$('deltaOn').checked) return $('deltas').replaceChildren();
  const side = ({ parsed, tracks, pins }) => ({ parsed, tracks, pins: pins.frames });
  showDeltas($('deltas'), landmarkDeltas(side({ parsed: swing.parsed, tracks: swing.tracks, pins: swing.pins }), side(ghost)));
}

function focusEvent() {
  swing.sync=comparisonPins(swing); refreshGrip();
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
  if (ghost.studio) {
    scene.remove(ghost.studio.object);
    ghost.studio.dispose();
  }
  ghost = null;
  $('ghostTime').textContent = '';
}

/** Show a ghost in the main recording's display axes; both files must share their source axes. */
function placeGhost({ raw, pins, rate, parsed, aligned=false, tracks:prepared }) {
  const tracks = aligned ? prepared : applyFrameRotation(raw, swing.rotation), skeleton = createSkeleton(tracks, { overlay: true });
  removeGhost();
  const offset = new THREE.Vector3(...addressView(tracks).center).sub(point.fromArray(swing.view.center));
  ghost = { raw, skeleton, pins, rate, parsed, tracks, offset, aligned };
  if (aligned) {
    // Align display centres in overlay. Keep source coordinates and clocks intact.
    for (const object of skeleton.objects) object.position.copy(offset).negate();
    offset.set(0,0,0);
  }
  ghost.studio = createStudio(THREE,tracks,measuredBox(tracks),floorGrid.position.z,true);
  ghost.studio.object.position.copy(skeleton.objects[0].position);
  scene.add(ghost.studio.object);
  scene.add(...skeleton.objects);
}

async function openGhost(file) {
  if (!file || !swing.pins) return;
  const request = ++ghostGeneration;
  try {
    const bytes = await file.arrayBuffer();
    if (request !== ghostGeneration) return;
    const parsed = file.name.toLowerCase().endsWith('.c3d') ? parseC3D(bytes) : parseRW3(new TextDecoder().decode(bytes), file.name);
    const pins = eventPins(parsed.rows.length), raw = captureTracks(parsed);
    if (measuredBox(raw).isEmpty()) throw new Error('No measured positions.');
    placeGhost({ raw, pins, rate: parsed.sampleRate, parsed });
    libraryReference(parsed);
    $('error').textContent = '';
    focusEvent();
  } catch (error) {
    if (request === ghostGeneration) $('error').textContent = `Cannot open ghost: ${error.message}`;
  }
}

$('eventIndex').onchange = focusEvent;
$('resetPins').onclick = () => { swing.pins.reset(); ghost?.pins.reset(); focusEvent(); };
$('primaryPin').oninput = (e) => { swing.pins.set(selectedPin(), Number(e.target.value)); focusEvent(); };
$('ghostPin').oninput = (e) => { ghost.pins.set(selectedPin(), Number(e.target.value)); focusEvent(); };
$('addGhost').onclick = () => $('ghostFile').click();
$('ghostFile').onchange = (e) => { openGhost(e.target.files[0]); e.target.value = ''; };
$('clearGhost').onclick = () => { $('layout').value='solo'; removeGhost(); updatePins(); fitStage(); resize(); };
$('reference17937').onclick = () => openGhost(new File([syntheticReferenceRW3()], 'synthetic-reference.rw3'));
$('split').onchange = () => {
  $('layout').value=$('split').checked?'split':'overlay';
  deferRender = true;
  try { fitStage(); resize(); } finally { deferRender = false; }
  show(swing.frame);
};
$('deltaOn').onchange = updateDeltas;
function projectToStage(x, y, z, out) {
  point.set(x, y, z).project(camera);
  // Hover reads Player A's view only.
  const { w, h } = splitOn() ? stageViews()[0] : { w: $('stage').clientWidth, h: $('stage').clientHeight };
  out.x = (point.x + 1) * 0.5 * w; out.y = (1 - point.y) * 0.5 * h;
  return Math.abs(point.z) < 1;
}
function hoverAt(track, frame, x, y) {
  const box = $('hover'); box.hidden = !track;
  if (!track) return;
  box.textContent = frameDescription(track, frame);
  box.style.left = `${Math.min(x + 14, Math.max(0, window.innerWidth - box.offsetWidth))}px`;
  box.style.top = `${Math.min(y + 14, window.innerHeight - box.offsetHeight)}px`;
}
const railFrame = (e) => Math.min(swing.last, Math.max(0, Math.floor((e.offsetX / $('rail').clientWidth) * (swing.last + 1))));

$('scene').onpointerdown = (e) => $('scene').setPointerCapture(e.pointerId);
$('scene').onpointermove = (e) => {
  if (e.buttons) {
    orbit.yaw -= e.movementX / 150; orbit.pitch = Math.max(-1.5, Math.min(1.5, orbit.pitch + e.movementY / 150));
    hoverAt(null); render(); return;
  }
  const hit = pickSample(swing.traces.filter((view) => view.object.visible).map((view) => view.track), projectToStage, { x: e.offsetX, y: e.offsetY, radius: HOVER_RADIUS_PX, from: trailStart(), to: swing.frame });
  hoverAt(hit?.track, hit?.frame, e.clientX, e.clientY);
};
$('scene').onpointerleave = $('rail').onpointerleave = () => hoverAt(null);
$('scene').onwheel = (e) => { e.preventDefault(); orbit.distance = Math.max(0.3, Math.min(30, orbit.distance * (e.deltaY > 0 ? 1.1 : 1 / 1.1))); render(); };
$('rail').onpointermove = (e) => {
  const frame = railFrame(e), box = $('rail').getBoundingClientRect();
  hoverAt(railTrackAt(frame), frame, box.left + e.offsetX, box.top - 60);
};
$('rail').onclick = (e) => seek(railFrame(e));
$('frame').oninput = (e) => seek(Number(e.target.value));
$('gap').onclick = () => { const gap = nextGap(swing.gaps, swing.frame); if (gap) seek(gap.start); };
$('joint').onchange = () => { drawRail(); show(swing.frame); };
$('play').onclick = () => {
  if (timer) return stop();
  const step = createPlaybackStep({
    startTime: performance.now(),
    startFrame: swing.frame,
    lastFrame: swing.last,
    sampleRate: swing.playbackRate,
    speed: Number($('rate').value),
    onFrame: show,
    onEnd: () => seek(swing.last),
  });
  const tick = (now) => {
    if (step(now)) timer = requestAnimationFrame(tick);
  };
  $('play').textContent = 'Pause'; timer = requestAnimationFrame(tick);
};
$('sides').onchange = () => { swing.studio.tint($('sides').checked); render(); };
$('back').onclick = () => seek(swing.frame - 1);
$('forward').onclick = () => seek(swing.frame + 1);
$('toggle').onclick = () => setCompact(!document.body.classList.contains('compact'));
$('cameras').append(...CAMERA_PRESETS.map((name) => button(name, () => aim(name))), button('Reset (R)', () => aim('Home')));
$('presets').append(...TRACE_PRESETS.map((name) => button(name, () => {
  pickTraces(swing.replay && name === 'Club+Hands' ? swing.replay.traceNames : presetItems(name, swing.tracks));
})));
document.onkeydown = (e) => {
  if ($('cohort').open) return;
  if (e.ctrlKey || e.metaKey || e.altKey || e.target.matches('input, select')) return;
  const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  const action = { ArrowLeft: 'back', ArrowRight: 'forward', ' ': 'play', h: 'toggle' }[key];
  if (key === 'r') aim('Home');
  // Space already presses a focused button.
  else if (action && !(e.key === ' ' && e.target.matches('button, summary'))) { e.preventDefault(); $(action).click(); }
};
$('open').onclick = () => $('file').click();
$('file').onchange = (e) => { openFile(e.target.files[0]); e.target.value = ''; };
document.ondragover = (e) => e.preventDefault();
// A file dropped on the reference view replaces the reference.
document.ondrop = (e) => {
  e.preventDefault();
  const box = $('stage').getBoundingClientRect(), view = splitOn() && stageViews()[1];
  const onReference = view && e.clientX - box.left >= view.x && e.clientY - box.top >= view.y;
  (onReference ? openGhost : openFile)(e.dataTransfer.files[0]);
};
$('demo').onclick = () => { generation++; load(demoCapture(), 'Synthetic demo', undefined, [0, 131, 172, 'L']); };
$('address').addEventListener('input', resetCenters);
for (const id of [...eventFields, 'axialLead']) $(id).oninput = updateRotation;
new ResizeObserver(resize).observe($('stage'));
const panels = new ResizeObserver(fitStage);
for (const id of ['head', 'error', 'delivery', 'inspector', 'events', 'metrics', 'rotation', 'export', 'drawer', 'coach', 'side', 'tools', 'bar']) panels.observe($(id));
$('backdrop').onchange = (e) => applyBackdrop(e.target.value);
/* Export (#17943): PNG snapshot, browser video recording, player report. */
const exportStatus = (text) => { $('exportStatus').textContent = text; };
function downloadBlob(blob, filename) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob); link.download = filename; link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 4000);
}
const frameCaption = (frame, eventLabel = null) =>
  snapshotCaption({ filename: swing.filename, frame, rate: swing.rate, eventLabel });
/** Composite the WebGL frame plus a caption bar; called right after render() so the drawing buffer is valid. */
function snapshotCanvas(caption, maxWidth = null) {
  const sourceCanvas = renderer.domElement, canvas = document.createElement('canvas');
  const scale = maxWidth ? Math.min(1, maxWidth / sourceCanvas.width) : 1;
  canvas.width = Math.round(sourceCanvas.width * scale); canvas.height = Math.round(sourceCanvas.height * scale);
  const ctx = canvas.getContext('2d');
  ctx.drawImage(sourceCanvas, 0, 0, canvas.width, canvas.height);
  const bar = Math.max(28, Math.round(canvas.height * 0.055));
  ctx.fillStyle = 'rgba(10, 18, 23, 0.85)'; ctx.fillRect(0, canvas.height - bar, canvas.width, bar);
  ctx.fillStyle = '#e6eef0'; ctx.font = `${Math.round(bar * 0.45)}px system-ui, sans-serif`;
  ctx.fillText(caption, 10, canvas.height - bar * 0.3, canvas.width - 20);
  return canvas;
}
$('pngExport').onclick = () => {
  if (!swing) return exportStatus('Open a capture first.');
  // Encoding is asynchronous and playback may move on: name the frame that was drawn.
  const { frame } = swing;
  render();
  snapshotCanvas(frameCaption(frame)).toBlob((blob) => {
    if (!blob) return exportStatus('PNG export failed.');
    downloadBlob(blob, `swing-frame-${frame}.png`);
    exportStatus(`Saved frame ${frame} PNG.`);
  }, 'image/png');
};
/** Short captures hold their last frame this long, so the encoder receives frames. */
const MIN_RECORD_MS = 500;
/** Ask the recorder to stop. Its final data and stop events arrive later, in finishVideo. */
function stopVideo(save) {
  const recording = activeVideo;
  if (!recording || recording.save !== null) return;
  recording.save = save;
  cancelAnimationFrame(videoTimer); videoTimer = 0;
  $('videoCancel').hidden = true;
  recording.recorder.stop();
}
/** Runs on the stop event; no other take can start until this one is saved or dropped. */
async function finishVideo(recording) {
  cancelAnimationFrame(videoTimer); videoTimer = 0;
  $('videoCancel').hidden = true;
  recording.stream.getTracks().forEach((track) => track.stop());
  const { plan, chunks, save, error } = recording;
  try {
    if (error) throw error;
    if (save === null) throw new Error('the recorder stopped before the swing finished.');
    if (!save) return exportStatus('Video recording cancelled.');
    const blob = new Blob(chunks, { type: plan.mimeType });
    if (!hasEncodedFrames(new Uint8Array(await blob.arrayBuffer()), plan.mimeType)) throw new Error('no video frame was encoded.');
    downloadBlob(blob, `swing-video${plan.extension}`);
    exportStatus('Saved swing video.');
  } catch (failure) {
    exportStatus(`Video export failed: ${failure.message}`);
  } finally { activeVideo = null; $('videoExport').disabled = false; }
}
/** A recorder whose events only ever touch its own take. */
function startRecording(plan) {
  const stream = renderer.domElement.captureStream(30);
  const recording = { plan, stream, recorder: null, chunks: [], save: null, error: null };
  try {
    const recorder = new MediaRecorder(stream, { mimeType: plan.mimeType, videoBitsPerSecond: 8_000_000 });
    recorder.ondataavailable = (e) => { if (e.data.size) recording.chunks.push(e.data); };
    recorder.onerror = (e) => { recording.error = e.error ?? new Error('the recorder reported an error.'); };
    recorder.onstop = () => finishVideo(recording);
    recorder.start(250);
    recording.recorder = recorder;
  } catch (error) {
    stream.getTracks().forEach((track) => track.stop());
    throw error;
  }
  return recording;
}
$('videoCancel').onclick = () => stopVideo(false);
$('videoExport').onclick = () => {
  if (!swing || activeVideo) return;
  const plan = planVideoExport({
    speed: Number($('videoSpeed').value),
    supported: (mime) => typeof MediaRecorder !== 'undefined' && MediaRecorder.isTypeSupported(mime),
  });
  if (!plan.mimeType) return exportStatus(plan.reason);
  if (typeof renderer.domElement.captureStream !== 'function') return exportStatus('Video recording is not supported by this browser.');
  stop();
  try { activeVideo = startRecording(plan); } catch (error) { return exportStatus(`Video export failed: ${error.message}`); }
  $('videoCancel').hidden = false; $('videoExport').disabled = true;
  const started = performance.now();
  let previous = started, cursor = 0;
  show(0);
  const tick = (now) => {
    cursor = Math.min(swing.last, cursor + Math.max(0, now - previous) * swing.playbackRate * plan.speed / 1000); previous = now;
    show(Math.floor(cursor));
    if (cursor >= swing.last && now - started >= MIN_RECORD_MS) return stopVideo(true);
    exportStatus(`Recording… frame ${Math.floor(cursor)} of ${swing.last}`);
    videoTimer = requestAnimationFrame(tick);
  };
  videoTimer = requestAnimationFrame(tick);
};
$('addNote').onclick = () => {
  const text = $('noteText').value.trim();
  if (!swing || !text) return exportStatus('Write a note first.');
  coachNotes.push({ frame: swing.frame, text });
  $('noteText').value = '';
  exportStatus(`Note saved at frame ${swing.frame}.`);
};
const badgeOf = (tag) => tag === 'CONSTRAINED' ? 'Constrained' : tag === 'PRIOR_DRIVEN' ? 'Prior-driven' : 'Unavailable';
const metricRow = (label, metric, unit = '°') => metric.tag === 'UNOBSERVABLE'
  ? { label, value: null, unit, badge: 'Unavailable' }
  : { label, value: metric.value, unit, badge: badgeOf(metric.tag) };
/** Pins are operator choices or evenly spaced guides; neither is a detected event. */
const guideMark = (pin) => swing.pins.edited(pin) ? '' : ' (Unedited Guide)';
/** FSP needs both ends of its P4–P7 window and ISP needs impact, so guides withhold them. */
function planeSection(club) {
  const top = swing.pins.frames[3], impact = swing.pins.frames[6];
  const impactSet = swing.pins.edited(6), windowSet = impactSet && swing.pins.edited(3);
  let planes = null;
  try { if (impactSet) planes = analyzePlanes(club, { sampleRate: swing.rate, top, impact }); } catch { planes = null; }
  const rms = windowSet ? planes?.fsp.rmsM ?? null : null;
  return { title: `Swing Planes (FSP/ISP) · P4 Frame ${top}${guideMark(3)} to P7 Frame ${impact}${guideMark(6)}`, rows: [
    { label: `FSP perpendicular RMS${windowSet ? '' : ' (withheld until P4 and P7 are set)'}`, value: rms === null ? null : rms * 1000, unit: ' mm', badge: rms === null ? 'Unavailable' : 'Derived' },
    { label: `ISP determined at impact (1=yes)${impactSet ? '' : ' (withheld until P7 is set)'}`, value: planes ? Number(Boolean(planes.frames[impact]?.normal)) : null, badge: planes ? 'Derived' : 'Unavailable' },
  ] };
}
function reportSections(frame) {
  const values = swing.metrics(frame);
  const biomech = [
    metricRow('Pelvic tilt', values.tilt), metricRow('Pelvic obliquity', values.obliquity),
    metricRow('X-Factor (projected turn)', values.xFactor), metricRow('Shaft bend', values.bend, ' mm'),
    ...['leftArm', 'rightArm'].flatMap((key) => metricRow(`${key === 'leftArm' ? 'Left' : 'Right'} arm`, values[key]).value === null
      ? [metricRow(`${key === 'leftArm' ? 'Left' : 'Right'} arm`, values[key])]
      : values[key].value.map((v, i) => ({ label: `${key === 'leftArm' ? 'Left' : 'Right'} arm ${['plane', 'elevation', 'internal rotation'][i]}`, value: v, unit: '°', badge: 'Prior-driven' }))),
  ];
  const motion = signedMotion(swing.tracks, frame, swing.axes);
  const sportsBox = [{
    label: 'Pelvis sway (zeroed at frame 0)', unit: ' mm',
    value: motion?.swayMm ?? null, badge: motion?.swayMm == null ? 'Unavailable' : 'Derived',
  }];
  const delivery = deliveryAt(swing.parsed, frame, swing.calibration);
  const deliveryRows = Object.entries(delivery).map(([key, value]) => ({
    label: { face: 'Face angle', loft: 'Dynamic loft', path: 'Club path', lag: 'Lead arm lag', left: 'L wrist rate', right: 'R wrist rate' }[key],
    value, unit: key === 'left' || key === 'right' ? '°/s' : '°',
    badge: value === null ? 'Unavailable' : key === 'lag' ? 'Inferred' : 'Derived',
  }));
  const at = ` · Frame ${frame}${swing.pins && !swing.pins.edited(6) ? ' (P7 Unedited Guide)' : ''}`;
  const sections = [
    { title: `Biomechanics${at}`, rows: biomech },
    { title: `SportsBox Linear (Sway/Thrust/Lift/Gap)${at}`, rows: sportsBox },
    { title: `Club Delivery${at}`, rows: deliveryRows },
  ];
  const club = swing.tracks.find((track) => track.item === 'Club');
  if (swing.pins && club && swing.rate) sections.push(planeSection(club));
  return sections;
}
$('reportExport').onclick = () => {
  if (!swing) return exportStatus('Open a capture first.');
  stop();
  const original = swing.frame, pinIndexes = [0, 3, 5, 6];
  const snapshots = swing.pins ? pinIndexes.map((pin, i) => {
    const frame = swing.pins.frames[pin], label = `${REPORT_SNAPSHOT_EVENTS[i]}${guideMark(pin)}`;
    show(frame);
    return { label, frame, imageDataUrl: snapshotCanvas(frameCaption(frame, label), 640).toDataURL('image/png') };
  }) : [];
  const metricFrame = swing.pins ? swing.pins.frames[6] : original;
  const metricSource = !swing.pins ? 'the frame on screen, with no event pins'
    : swing.pins.edited(6) ? 'the P7 · Impact pin, set by the operator' : 'the P7 · Impact unedited guide, not a measured impact';
  const q = inspectCapture(swing.parsed, swing.tracks);
  const report = {
    player: $('reportPlayer').value.trim() || 'Unnamed player',
    filename: swing.filename,
    generatedAt: new Date().toISOString().slice(0, 10),
    validation: [
      `${swing.rate ? `${swing.rate} Hz` : 'Rate unavailable'} · ${swing.parsed.units} · ${q.missing}/${q.total} missing positions · ${q.nonfinite} nonfinite cells`,
      `Max link drift ${q.driftMm === null ? 'Unavailable' : `${q.driftMm.toFixed(2)} mm`} · Peak residual ${q.residualMm === null ? 'Unavailable' : `${q.residualMm.toFixed(2)} mm`}`,
      swing.axes ? 'Up-axis and target frame confirmed by the operator.' : 'Up-axis and target frame not confirmed; signed metrics are Unavailable.',
      `Metric tables are sampled at frame ${metricFrame}: ${metricSource}.`,
      'Event frames are pins set by the operator or unedited guides spaced evenly between them; none is detected from the data.',
    ],
    snapshots,
    sections: reportSections(metricFrame),
    notes: coachNotes,
  };
  show(original);
  try {
    downloadBlob(new Blob([buildReportHtml(report)], { type: 'text/html' }), 'player-swing-report.html');
    exportStatus('Saved player report HTML (print to PDF from the browser).');
  } catch (error) { exportStatus(`Report failed: ${error.message}`); }
};

{ const built = buildBackdrop(resolveBackdrop('parkland')); backdropGroup = built.group; backdropParts = built.parts; }
applyBackdrop(backdropMode);
$('drawer').open = false; setCompact(true);
let libraryUpload,libraryReference;
const mixer = setupMixer();
const layerControls = setupLayerControls();
panels.observe($('layerBanner'));
panels.observe($('workspace'));
setupGrip();
$('demo').click();
setupCohort($, stop);
setupLibrary();
fitStage(); resize();
requestAnimationFrame(()=>{
  // A submitted WebGL frame can still be pending on a cold GPU or software renderer.
  const gl=renderer.getContext();
  gl.readPixels(0,0,1,1,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array(4));
  requestAnimationFrame(()=>$('startup').remove());
});
