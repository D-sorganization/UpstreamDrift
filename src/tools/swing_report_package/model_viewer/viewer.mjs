/** Page program of the 3D model viewer (#18233). Lengths become centimetres, the unit of the RW3 camera. */
import { projectPoint3D } from '../../../motion_capture/rw3_viewer/core.mjs';
import { chest, facing, lathe, multiply, normals, rotation, skinner, sphere, turn } from './geometry.mjs';

const CM = 100, NEAR = 5, FAR = 4000, FOCAL = 1.15, HORIZON = 0.04, LONGEST_ARROW_M = 0.6;
const SKIN = [0.8, 0.62, 0.52], BONE = [0.93, 0.93, 0.9], SOLID = [0.6, 0.53, 0.94];
const LOAD_COLORS = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'];
const LAYERS = [['skin', 'Skin', 'skin_vertices_m'], ['skeleton', 'Skeleton', 'point_pos_m'], ['segments', 'Inertia Segments', 'segment_mass_kg'], ['force', 'Force Arrows', 'load_value'], ['moment', 'Moment Arrows', 'load_value'], ['names', 'Names', 'point_pos_m']];
const UNITS = { force: 'N', moment: 'N·m' };

const at = (id) => document.getElementById(id);
const unpack = (v) => {
  if (Array.isArray(v) || typeof v === 'string') return v;
  const bytes = Uint8Array.from(atob(v.data), (c) => c.charCodeAt(0));
  return v.type === 'u4' ? new Uint32Array(bytes.buffer) : new Float32Array(bytes.buffer);
};
const scene = Object.fromEntries(Object.entries(JSON.parse(at('scene').textContent)).map(([k, v]) => [k, unpack(v)]));
const times = scene.t, bodies = scene.body_names.length, points = scene.point_names.length;
const triple = (a, i) => [a[i * 3], a[i * 3 + 1], a[i * 3 + 2]];
const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);
const kindsOf = (kind) => (scene.load_kind ?? []).map((k, i) => (k === kind ? i : -1)).filter((i) => i >= 0);
const loadNames = [...new Set(scene.load_names ?? [])];
const loadColor = (i) => LOAD_COLORS[loadNames.indexOf(scene.load_names[i])] ?? '#c2c2c2';

// -------------------------------------------------------------------- Drawing
const gl = at('gl').getContext('webgl2', { antialias: true, preserveDrawingBuffer: true });
/** The vertex stage is `projectPoint3D` with the depth left in w. */
const VERTEX = `#version 300 es
layout(location=0) in vec3 p; layout(location=1) in vec3 n;
uniform mat3 turned; uniform vec3 size, origin, centre, cam; uniform vec2 focal;
out vec3 normal;
void main() {
  vec3 d = turned * (size * p) + origin - centre;
  float rx = d.x * cos(cam.x) - d.y * sin(cam.x), ry = d.x * sin(cam.x) + d.y * cos(cam.x);
  float depth = rx * cos(cam.y) - d.z * sin(cam.y) + cam.z;
  normal = turned * (n / size);
  gl_Position = vec4(-ry * focal.x, (rx * sin(cam.y) + d.z * cos(cam.y)) * focal.y - ${HORIZON} * depth,
    (depth * ${(FAR + NEAR).toFixed(1)} - ${(2 * FAR * NEAR).toFixed(1)}) / ${(FAR - NEAR).toFixed(1)}, depth);
}`;
const FRAGMENT = `#version 300 es
precision highp float; in vec3 normal; uniform vec4 color; uniform vec3 toEye; out vec4 result;
void main() {
  vec3 n = normalize(normal); n *= dot(n, toEye) < 0. ? -1. : 1.;
  float light = .38 + .5 * max(dot(n, normalize(toEye + vec3(0., 0., .9))), 0.) + .16 * max(n.z, 0.);
  result = vec4(color.rgb * light * color.a, color.a);
}`;
function program() {
  const made = gl.createProgram();
  for (const [kind, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
    const shader = gl.createShader(kind);
    gl.shaderSource(shader, source); gl.compileShader(shader); gl.attachShader(made, shader);
  }
  gl.linkProgram(made);
  if (!gl.getProgramParameter(made, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(made) || 'WebGL program failed');
  return made;
}
function mesh({ position, normal, index }, mode = gl.TRIANGLES) {
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const buffers = [position, normal].map((data, i) => {
    const buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 0, 0);
    return buffer;
  });
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(index), gl.STATIC_DRAW);
  return { vao, buffers, count: index.length, mode };
}
const IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1], ZERO = [0, 0, 0], ONE = [1, 1, 1];
let uniform, shapes, skin;
function setUp() {
  const made = program();
  gl.useProgram(made);
  uniform = Object.fromEntries(['turned', 'size', 'origin', 'centre', 'cam', 'focal', 'color', 'toEye'].map((n) => [n, gl.getUniformLocation(made, n)]));
  const grid = { position: [], normal: [], index: [] };
  for (let i = -8; i <= 8; i++) grid.position.push(i, -8, 0, i, 8, 0, -8, i, 0, 8, i, 0);
  for (let i = 0; i < grid.position.length / 3; i++) { grid.normal.push(0, 0, 1); grid.index.push(i); }
  shapes = {
    grid: mesh(grid, gl.LINES), ball: mesh(sphere()),
    rod: mesh(lathe([[0, 0], [1, 0], [1, 0], [1, 1], [1, 1], [0, 1]])),
    tip: mesh(lathe([[0, 0], [1, 0], [1, 0], [0, 1]])),
  };
  if (scene.skin_vertices_m) {
    const vertices = scene.skin_vertices_m, posed = new Float32Array(vertices.length);
    const pose = skinner({ vertices, body: scene.skin_body, weight: scene.skin_weight, bindPos: scene.skin_bind_pos_m, bindQuat: scene.skin_bind_quat_wxyz });
    skin = { posed, pose, shape: mesh({ position: vertices, normal: posed, index: scene.skin_faces }) };
  }
  gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
}
/** Draw a unit shape scaled, turned and moved; `size` and `origin` are in metres. */
function draw(shape, color, turned, size, origin, alpha = 1) {
  gl.bindVertexArray(shape.vao);
  gl.uniformMatrix3fv(uniform.turned, true, turned);
  gl.uniform3fv(uniform.size, size.map((v) => Math.max(v, 1e-4) * CM));
  gl.uniform3fv(uniform.origin, origin.map((v) => v * CM));
  gl.uniform4fv(uniform.color, [...color, alpha]);
  gl.drawElements(shape.mode, shape.count, gl.UNSIGNED_INT, 0);
}
function stick(a, b, radius, color) {
  const d = b.map((v, k) => v - a[k]), n = Math.hypot(...d);
  if (n > 1e-6) draw(shapes.rod, color, facing(d.map((v) => v / n)), [radius, radius, n], a);
}
/** One head for a force, two for a moment, so the kinds differ without colour. */
function arrow(from, value, perMetre, color, heads) {
  const size = Math.hypot(...value), n = size / perMetre;
  if (!(n > 0.004)) return null;
  const d = value.map((v) => v / size), turned = facing(d), head = Math.min(0.055, n / (heads + 1)), slim = heads > 1 ? 0.6 : 1;
  const along = (s) => from.map((v, k) => v + d[k] * s);
  draw(shapes.rod, color, turned, [0.009 * slim, 0.009 * slim, n - head], from);
  for (let i = 1; i <= heads; i++) draw(shapes.tip, color, turned, [0.024, 0.024, head], along(n - i * head));
  return along(n);
}

// --------------------------------------------------------------------- State
const target = scene.target_direction, front = chest(target, scene.handedness);
const yaw = ([x, y]) => Math.atan2(-y, x);
const CAMERAS = { 'Three-Quarter': [yaw([target[0] - front[0], target[1] - front[1]]), 0.3], 'Face-On': [yaw([-front[0], -front[1]]), 0.06], 'Down the Line': [yaw(target), 0.06], 'From Above': [yaw(front), 1.5] };
const low = [Infinity, Infinity, Infinity], high = low.map((v) => -v);
scene.point_pos_m.forEach((v, i) => { low[i % 3] = Math.min(low[i % 3], v); high[i % 3] = Math.max(high[i % 3], v); });
const bounds = { cx: (low[0] + high[0]) * CM / 2, cy: (low[1] + high[1]) * CM / 2, cz: (low[2] + high[2]) * CM / 2 };
const reach = Math.hypot(...high.map((v, k) => v - low[k])) * CM / 2;
const cam = { yaw: 0, pitch: 0, dist: 0, panX: 0, panY: 0, panZ: 0 };
const shown = Object.fromEntries(LAYERS.map(([id]) => [id, ['skin', 'force', 'moment'].includes(id)]));
/** One scale per kind for the whole swing and every case, so lengths compare. */
const scales = Object.fromEntries(['force', 'moment'].map((kind) => {
  let most = 0;
  const wanted = new Set(kindsOf(kind)), count = scene.load_names?.length ?? 1;
  for (let i = 0; i < (scene.load_value?.length ?? 0) / 3; i++) if (wanted.has(i % count)) most = Math.max(most, Math.hypot(...triple(scene.load_value, i)) || 0);
  return [kind, most / LONGEST_ARROW_M];
}));
const cases = [...new Set(scene.load_case ?? [])];
let frame = 0, clock = times[0], playing = false, last = 0, loadCase = cases[0], queued = false;

const visible = (kind) => (shown[kind] ? kindsOf(kind).filter((i) => scene.load_case[i] === loadCase) : []);
const pointAt = (i) => triple(scene.point_pos_m, frame * points + i);
const loadAt = (key, i) => triple(scene[key], frame * scene.load_names.length + i);

function drawSolids() {
  if (shown.skeleton) {
    for (let i = 0; i < scene.skeleton_links.length; i += 2) stick(pointAt(scene.skeleton_links[i]), pointAt(scene.skeleton_links[i + 1]), 0.009, BONE);
    for (let i = 0; i < points; i++) draw(shapes.ball, BONE, IDENTITY, [0.017, 0.017, 0.017], pointAt(i));
  }
  if (shown.segments && scene.segment_body) scene.segment_body.forEach((body, i) => {
    const o = frame * bodies + body, turned = rotation(scene.body_quat_wxyz, o * 4);
    const com = turn(turned, triple(scene.segment_com_m, i)), base = triple(scene.body_pos_m, o);
    draw(shapes.ball, SOLID, multiply(turned, scene.segment_axes.subarray(i * 9, i * 9 + 9)), triple(scene.segment_semi_axes_m, i), base.map((v, k) => v + com[k]));
  });
}
function drawSkin() {
  if (!skin || !shown.skin) return;
  skin.pose(scene.body_pos_m, scene.body_quat_wxyz, frame, skin.posed);
  [skin.posed, normals(skin.posed, scene.skin_faces)].forEach((data, i) => {
    gl.bindBuffer(gl.ARRAY_BUFFER, skin.shape.buffers[i]);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, data);
  });
  const alone = !shown.skeleton && !shown.segments;
  // Depth first, so a see-through skin shows its near side only.
  gl.colorMask(false, false, false, false);
  draw(skin.shape, SKIN, IDENTITY, ONE, ZERO);
  gl.colorMask(true, true, true, true); gl.depthFunc(gl.LEQUAL);
  draw(skin.shape, SKIN, IDENTITY, ONE, ZERO, alone ? 1 : 0.5);
  gl.depthFunc(gl.LESS);
}
function drawLoads() {
  const rows = [], ends = [];
  for (const [kind, heads] of [['force', 1], ['moment', 2]]) for (const i of visible(kind)) {
    const value = loadAt('load_value', i), known = value.every(Number.isFinite);
    const end = known && arrow(loadAt('load_at_m', i), value, scales[kind], rgb(loadColor(i)), heads);
    if (end) ends.push([scene.load_names[i], end]);
    rows.push([i, `${scene.load_names[i]}, ${kind}`, known ? `${Math.hypot(...value).toFixed(kind === 'force' ? 0 : 1)} ${UNITS[kind]}` : 'no value']);
  }
  at('loads').replaceChildren(...rows.map(([i, name, text]) => {
    const row = document.createElement('tr'), mark = document.createElement('span');
    mark.textContent = '● '; mark.style.color = loadColor(i);
    row.append(...[name, text].map((t) => Object.assign(document.createElement('td'), { textContent: t })));
    row.firstChild.prepend(mark);
    return row;
  }));
  (scene.closure_names ?? []).forEach((name, i) => {
    const rate = scene.closure_deg_s[frame * scene.closure_names.length + i], row = at('loads').insertRow();
    for (const text of [name, Number.isFinite(rate) ? `${rate.toFixed(0)} deg/s` : 'no value']) row.insertCell().textContent = text;
  });
  if (rows.length) Object.assign(at('loads').insertRow().insertCell(), { colSpan: 2 }).textContent = ['force', 'moment'].filter((k) => visible(k).length && scales[k]).map((k) => `10 cm of ${k} arrow = ${(scales[k] / 10).toPrecision(2)} ${UNITS[k]}`).join('; ');
  return ends;
}
function drawNames(width, height, ends) {
  const ctx = at('labels').getContext('2d');
  ctx.scale(devicePixelRatio, devicePixelRatio);
  if (!shown.names) return;
  ctx.font = '12px system-ui'; ctx.fillStyle = '#ffffff'; ctx.strokeStyle = '#171c22'; ctx.lineWidth = 3;
  const taken = [];
  for (const [name, p] of [...ends, ...scene.point_names.map((n, i) => [n, pointAt(i)])]) {
    const s = projectPoint3D(...p.map((v) => v * CM), bounds, cam, width, height);
    if (!s || taken.some((o) => Math.abs(o.sx - s.sx) < 90 && Math.abs(o.sy - s.sy) < 14)) continue;
    taken.push(s);
    ctx.strokeText(name, s.sx + 8, s.sy + 4); ctx.fillText(name, s.sx + 8, s.sy + 4);
  }
}
function render() {
  queued = false;
  const { clientWidth: width, clientHeight: height } = at('stage');
  if (!width || !height) return;
  for (const id of ['gl', 'labels']) { at(id).width = width * devicePixelRatio; at(id).height = height * devicePixelRatio; }
  gl.viewport(0, 0, at('gl').width, at('gl').height);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  const focal = 2 * FOCAL * Math.min(width, height), flat = Math.cos(cam.pitch);
  gl.uniform3f(uniform.centre, bounds.cx + cam.panX, bounds.cy + cam.panY, bounds.cz + cam.panZ);
  gl.uniform3f(uniform.cam, cam.yaw, cam.pitch, cam.dist);
  gl.uniform2f(uniform.focal, focal / width, focal / height);
  gl.uniform3f(uniform.toEye, -Math.cos(cam.yaw) * flat, Math.sin(cam.yaw) * flat, Math.sin(cam.pitch));
  draw(shapes.grid, [0.62, 0.7, 0.76], IDENTITY, [0.25, 0.25, 0.25], [bounds.cx / CM, bounds.cy / CM, low[2]], 0.3);
  drawSolids();
  drawSkin();
  gl.clear(gl.DEPTH_BUFFER_BIT); // the body never hides a load
  const ends = drawLoads();
  drawNames(width, height, ends);
  at('time').value = frame;
  at('clock').textContent = `${times[frame].toFixed(3)} s`;
}
const refresh = () => { if (!queued) { queued = true; requestAnimationFrame(render); } };

/** Show the sample nearest to `time`; tell an embedding page unless it asked. */
function go(time, tell = true) {
  clock = Math.min(Math.max(time, times[0]), times[times.length - 1]);
  let i = times.findIndex((t) => t >= clock);
  if (i > 0 && clock - times[i - 1] < times[i] - clock) i--;
  frame = i;
  if (tell && parent !== window) parent.postMessage({ type: 'swing-time', time: times[frame] }, '*');
  refresh();
}
function play(on) {
  playing = on;
  at('play').textContent = on ? 'Pause' : 'Play'; at('play').setAttribute('aria-pressed', String(on));
  if (!on) return;
  if (frame === times.length - 1) go(times[0]);
  last = performance.now(); requestAnimationFrame(tick);
}
function tick(now) {
  if (!playing) return;
  go(clock + ((now - last) / 1000) * Number(at('speed').value));
  last = now;
  if (clock >= times[times.length - 1]) play(false); else requestAnimationFrame(tick);
}

// ------------------------------------------------------------------ Controls
function button(home, text, action, props = {}) {
  const made = Object.assign(document.createElement('button'), { type: 'button', textContent: text, ...props });
  made.addEventListener('click', () => action(made));
  at(home).append(made);
  return made;
}
function look(name) {
  [cam.yaw, cam.pitch] = CAMERAS[name];
  Object.assign(cam, { dist: reach * 2, panX: 0, panY: 0, panZ: 0 });
  refresh();
}
function move(dx, dy) {
  const { scale } = projectPoint3D(bounds.cx + cam.panX, bounds.cy + cam.panY, bounds.cz + cam.panZ, bounds, cam, at('stage').clientWidth, at('stage').clientHeight);
  const [s, c, up, over] = [Math.sin(cam.yaw), Math.cos(cam.yaw), (dy / scale) * Math.cos(cam.pitch), (dy / scale) * Math.sin(cam.pitch)];
  cam.panX += (dx / scale) * s + over * c; cam.panY += (dx / scale) * c - over * s; cam.panZ += up;
}
const zoom = (factor) => { cam.dist = Math.min(Math.max(cam.dist * factor, reach * 0.4), reach * 12); refresh(); };
function pointer() {
  const down = new Map(), stage = at('gl');
  stage.addEventListener('pointerdown', (e) => { stage.setPointerCapture(e.pointerId); down.set(e.pointerId, [e.clientX, e.clientY]); });
  for (const name of ['pointerup', 'pointercancel']) stage.addEventListener(name, (e) => down.delete(e.pointerId));
  stage.addEventListener('pointermove', (e) => {
    const from = down.get(e.pointerId);
    if (!from) return;
    const dx = e.clientX - from[0], dy = e.clientY - from[1], other = [...down].find(([id]) => id !== e.pointerId)?.[1];
    if (other) {
      zoom(Math.hypot(from[0] - other[0], from[1] - other[1]) / Math.max(Math.hypot(e.clientX - other[0], e.clientY - other[1]), 1));
      move(dx / 2, dy / 2);
    } else if (e.shiftKey || e.buttons === 2) move(dx, dy);
    else { cam.yaw += dx * 0.008; cam.pitch = Math.min(Math.max(cam.pitch + dy * 0.008, -0.4), 1.55); }
    down.set(e.pointerId, [e.clientX, e.clientY]);
    refresh();
  });
  stage.addEventListener('contextmenu', (e) => e.preventDefault());
  stage.addEventListener('wheel', (e) => { e.preventDefault(); zoom(Math.exp(e.deltaY * 0.001)); }, { passive: false });
  stage.addEventListener('keydown', (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (step) go(times[Math.min(Math.max(frame + step, 0), times.length - 1)]);
    else if (e.key === ' ') play(!playing); else return;
    e.preventDefault();
  });
}
function start() {
  setUp();
  for (const [id, text, field] of LAYERS) {
    const has = field in scene && (field !== 'load_value' || kindsOf(id).length > 0);
    shown[id] &&= has;
    button('layers', text, (b) => { shown[id] = !shown[id]; b.setAttribute('aria-pressed', String(shown[id])); refresh(); }, { disabled: !has, title: has ? '' : 'This file does not hold this layer' }).setAttribute('aria-pressed', String(shown[id]));
  }
  if (cases.length > 1) {
    const select = Object.assign(document.createElement('select'), { ariaLabel: 'Load case', id: 'case' });
    select.append(...cases.map((c) => new Option(c, c)));
    select.addEventListener('change', () => { loadCase = select.value; refresh(); });
    at('layers').append(select);
  }
  scene.event_names.forEach((name, i) => button('events', name, () => { play(false); go(scene.event_time_s[i]); }));
  for (const name of Object.keys(CAMERAS)) button('views', name, () => look(name));
  button('views', '+', () => zoom(0.8), { ariaLabel: 'Zoom in' }); button('views', '−', () => zoom(1.25), { ariaLabel: 'Zoom out' });
  at('time').max = times.length - 1;
  at('time').addEventListener('input', (e) => { play(false); go(times[e.target.value]); });
  at('play').addEventListener('click', () => play(!playing));
  addEventListener('message', (e) => {
    if (e.source === parent && e.data?.type === 'swing-time' && Number.isFinite(e.data.time)) { play(false); go(e.data.time, false); }
  });
  new ResizeObserver(render).observe(at('stage')); // at once: a print does not wait for a frame
  pointer(); look('Three-Quarter');
}
if (gl) start();
else at('stage').textContent = 'This browser cannot draw 3D graphics (WebGL 2 is off).';
