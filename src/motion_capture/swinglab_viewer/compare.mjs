/** Two-player comparison (#17937): landmark deltas, a synthetic reference and the split view. */
import { computeSpeedSeries, generateDemoRW3 } from '../rw3_viewer/core.mjs';
import { captureMetrics } from './metrics.mjs';
import { wristAngle } from './delivery.mjs';
import { functionalPlane, localPlanes } from './planes.mjs';
import { CLUB_PRESETS, clubKinetics } from './kinetics.mjs';
import { measuredPoints, midHands } from './plane_view.mjs';
import { leadSide } from './trace_drawer.mjs';

export const LANDMARK_NAMES = Object.freeze(['Address', 'Takeaway', 'Lead arm parallel', 'Top', 'Early downswing', 'Shaft parallel', 'Impact', 'Release', 'Follow-through', 'Finish']);
const [TOP_PIN, IMPACT_PIN] = [3, 6];
const trackOf = (side, item) => side.tracks.find((track) => track.item === item);

function clubSpeed({ parsed, tracks }) {
  try {
    const speeds = computeSpeedSeries(parsed, 'Club');
    const club = tracks.find(track => track.item === 'Club');
    return (frame) => club?.valid[frame] ? speeds[frame] : null;
  } catch { return () => null; } // No Club channels, clock or units.
}
function xFactor({ parsed }) {
  const at = captureMetrics(parsed);
  return (frame) => at(frame).xFactor.value;
}
function wrist(which) {
  return ({ parsed, tracks }) => {
    const lead = leadSide(tracks) ?? 'L', hand = which === 'lead' ? lead : lead === 'L' ? 'R' : 'L';
    return (frame) => wristAngle(parsed, frame, hand);
  };
}
/** One plane per swing, fitted from Top to Impact, so it is shown at Impact only. */
function fspInclination(side) {
  let angle = null;
  const club = trackOf(side, 'Club'), top = side.pins[TOP_PIN], impact = side.pins[IMPACT_PIN];
  if (club && side.parsed.sampleRate && impact - top >= 2) {
    const { normal } = functionalPlane(measuredPoints(club), top, impact, side.parsed.sampleRate);
    if (normal) angle = Math.acos(Math.min(1, Math.abs(normal[2]))) * 180 / Math.PI;
  }
  return (frame) => (frame === impact ? angle : null);
}
const forceCache = new WeakMap();
/** One estimate per side and preset. Only measured five-frame windows have a force. */
function comparisonForces(side) {
  const preset = Object.hasOwn(CLUB_PRESETS, side.preset) && CLUB_PRESETS[side.preset];
  const track = trackOf(side, 'Club'), rate = side.parsed.sampleRate;
  if (!preset || !track || !rate) return [];
  const cached = forceCache.get(side.tracks);
  if (cached?.preset === preset && cached.rate === rate) return cached.rows;
  const grip = midHands(side.tracks);
  if (!grip) return [];
  const club = measuredPoints(track);
  const rows = clubKinetics(club, grip, localPlanes(club, rate), rate, preset);
  forceCache.set(side.tracks, { preset, rate, rows });
  return rows;
}

/** `read(side)` returns `frame => number|null`. Sides hold `parsed`, display `tracks` (+Z up) and `pins`. */
export const COMPARE_METRICS = Object.freeze([
  { key: 'speed', label: 'Club sensor speed', unit: 'm/s', read: clubSpeed },
  { key: 'xFactor', label: 'X-Factor (prior)', unit: '°', read: xFactor },
  { key: 'leadWrist', label: 'Lead wrist bend', unit: '°', read: wrist('lead') },
  { key: 'trailWrist', label: 'Trail wrist bend', unit: '°', read: wrist('trail') },
  { key: 'fsp', label: 'FSP inclination', unit: '°', read: fspInclination },
  ...['tangential', 'radial', 'normal'].map(axis => ({
    key: 'isp-' + axis, label: 'ISP ' + axis, unit: 'N',
    read: side => { const rows = comparisonForces(side); return frame => rows[frame]?.[axis]; },
  })),
]);

function checkSide(side) {
  if (!side?.parsed || !Array.isArray(side.tracks) || !Array.isArray(side.pins)) throw new TypeError('A side needs parsed, tracks and pins.');
  if (side.pins.length !== LANDMARK_NAMES.length || side.pins.some((f, i) =>
    !Number.isInteger(f) || f < 0 || f >= side.parsed.rows.length || (i && f <= side.pins[i-1]))) {
    throw new RangeError('A side needs ten ordered landmark frames within the capture.');
  }
}

/** Rows of `{ key, label, unit, cells }`; each cell is `{ a, b, delta }` with delta = A − B, null when unobserved. */
export function landmarkDeltas(a, b, metrics = COMPARE_METRICS) {
  checkSide(a); checkSide(b);
  const finite = (value) => (Number.isFinite(value) ? value : null);
  return metrics.map(({ key, label, unit, read }) => {
    const readA = read(a), readB = read(b);
    const cells = a.pins.map((frame, i) => {
      const left = finite(readA(frame)), right = finite(readB(b.pins[i]));
      return { a: left, b: right, delta: left === null || right === null ? null : left - right };
    });
    return { key, label, unit, cells };
  });
}

/** Draw the table, one group per landmark. Text only: capture content never becomes markup. */
export function showDeltas(table, rows) {
  const line = (tag, texts) => {
    const tr = document.createElement('tr');
    tr.append(...texts.map((text) => Object.assign(document.createElement(tag), { textContent: text })));
    return tr;
  };
  const text = (value, signed) => (value === null ? '—' : (signed ? (value < -0.05 ? '−' : '+') : '') + (signed ? Math.abs(value) : value).toFixed(1));
  table.replaceChildren(line('th', ['Metric', 'A', 'Ref', 'A − Ref']), ...LANDMARK_NAMES.map((name, i) => {
    const group = document.createElement('tbody');
    const heading = line('th', [`P${i + 1} · ${name}`]);
    heading.firstChild.colSpan = 4;
    group.append(heading, ...rows.map(({ label, unit, cells }) => line('td', [`${label} (${unit})`, text(cells[i].a), text(cells[i].b), text(cells[i].delta, true)])));
    return group;
  }));
}

/** A generated stand-in, not tour or player data: the demo resampled to another duration and clock. */
export function syntheticReferenceRW3() {
  const [head, data] = generateDemoRW3().split('[Data]\n');
  const [header, ...rows] = data.split('\n');
  const kept = rows.filter((_, i) => i % 2 === 0);
  const meta = head.replace('Synthetic Demo Fixture', 'Synthetic Reference').replace('240.00', '100.00').replace('[Samples]\n240', `[Samples]\n${kept.length}`);
  return `${meta}[Data]\n${[header, ...kept].join('\n')}`;
}

/** Two equal views in CSS pixels from the top left: beside each other when wide, stacked when tall. */
export function splitViewports(width, height) {
  if (!(width > 0 && height > 0)) throw new RangeError('The stage needs a positive size.');
  const beside = width >= height, w = beside ? width / 2 : width, h = beside ? height : height / 2;
  return [{ x: 0, y: 0, w, h }, { x: beside ? w : 0, y: beside ? 0 : h, w, h }];
}

/** Draw each view with one renderer (one GL context), hiding its `hide` objects for that pass only. */
export function renderViews(renderer, height, views, draw) {
  const width = Math.max(...views.map(({ x, w }) => x + w));
  renderer.setScissorTest(true);
  for (const view of views) {
    const hidden = view.hide.filter((object) => object.visible);
    for (const object of hidden) object.visible = false;
    for (const set of [renderer.setViewport, renderer.setScissor]) set.call(renderer, view.x, height - view.y - view.h, view.w, view.h);
    draw(view);
    for (const object of hidden) object.visible = true;
  }
  renderer.setScissorTest(false);
  renderer.setViewport(0, 0, width, height);
  renderer.setScissor(0, 0, width, height);
}
