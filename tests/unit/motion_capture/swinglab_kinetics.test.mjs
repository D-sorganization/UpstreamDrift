/** Execution-zone windows, plane angles and the live plane layer on synthetic paths (#17936). */
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import test from 'node:test';
import { eventPins } from '../../../src/motion_capture/swinglab_viewer/pins.mjs';
import { localPlanes } from '../../../src/motion_capture/swinglab_viewer/planes.mjs';
import { CLUB_PRESETS, clubKinetics, planeAngles, swingPlane, swingWindows } from '../../../src/motion_capture/swinglab_viewer/kinetics.mjs';
import { createPlaneLayer } from '../../../src/motion_capture/swinglab_viewer/plane_view.mjs';

const THREE = createRequire(import.meta.url)('../../../src/apps/putting_studio/vendor/three.min.js');
const TILT = 50 * Math.PI / 180, RATE = 240;
const close = (a, b, tolerance = 1e-6) => assert.ok(Math.abs(a - b) < tolerance, `${a} should be ${b}`);
/** Address to Top, a downswing through the lowest point and a follow-through. */
const angles = Array.from({ length: 200 }, (_, i) => i < 120
  ? -1.25 * (1 - Math.cos(Math.PI * i / 120)) : -2.5 + 2.5 * (1 - Math.cos(Math.PI * (i - 120) / 80)));
const arc = radius => angles.map(a => [radius * Math.sin(a), -radius * Math.cos(a) * Math.cos(TILT), -radius * Math.cos(a) * Math.sin(TILT)]);

test('the execution zone runs between shaft-horizontal frames and edited pins override it', () => {
  const club = arc(1.7), grip = arc(0.6), pins = eventPins(200);
  const { execution, downswing } = swingWindows(club, grip, RATE, pins);
  for (const f of execution.frames) close(Math.abs(angles[f]), Math.PI / 2, 0.1);
  assert.equal(downswing.frames[0], 120);
  close(angles[downswing.frames[1]], 0, 0.06);
  assert.equal(execution.source, 'Shaft horizontal');
  assert.equal(swingWindows(club, grip, null, null).execution, null);
  const gap = grip.with(160, null);
  assert.deepEqual(swingWindows(club, gap, RATE, null).execution, execution);
  pins.set(7, 180);
  const edited = swingWindows(club, grip, RATE, pins).execution;
  assert.deepEqual([edited.frames[1], edited.source], [180, 'Includes pins']);
  assert.equal(swingWindows(club, grip.map(() => null), RATE, null).execution, null);
});

test('the plane reports angles and coverage, and direction waits for a confirmed frame', () => {
  const club = arc(1.7), window = swingWindows(club, arc(0.6), RATE, null).execution.frames;
  const total = window[1] - window[0] + 1;
  club[window[0] + 4] = null;
  const fit = swingPlane(club, window, RATE);
  assert.equal(fit.samples, total - 1);
  close(fit.rmsM, 0);
  close(planeAngles(fit.normal, true).inclination, 50);
  close(planeAngles(fit.normal, true).direction, 0);
  assert.equal(planeAngles(fit.normal, false).direction, null);
  assert.equal(planeAngles([0, 0, 1], true).direction, null, 'a level plane has no direction');
  assert.equal(swingPlane(club.map((p, i) => i % 2 ? p : null), window, RATE).normal, null);
});

test('force parts rebuild the net force and vanish without a stable plane', () => {
  const club = arc(1.7), grip = arc(0.6), planes = localPlanes(club, RATE);
  const rows = clubKinetics(club, grip, planes, RATE, CLUB_PRESETS['7_iron']);
  const { force, tangential, radial, normal } = rows[160];
  close(Math.hypot(tangential, radial, normal), Math.hypot(...force));
  assert.ok(radial > 100, 'the golfer pulls the club toward the arc center');
  assert.equal(rows[0], null);
  planes[160].normal = null;
  assert.equal(clubKinetics(club, grip, planes, RATE, CLUB_PRESETS['7_iron'])[160].radial, null);
});

test('the moving disc follows the plane and playback constructs nothing', () => {
  let built = 0;
  const counted = new Proxy(THREE, { get: (target, key) => {
    const Type = target[key];
    return typeof Type === 'function' ? new Proxy(Type, { construct: (T, args) => { built++; return new T(...args); } }) : Type;
  } });
  const club = arc(1.7), planes = localPlanes(club, RATE), layer = createPlaneLayer(counted);
  const [functional, moving] = layer.object.children, atLoad = built;
  layer.setFunctional(swingPlane(club, [130, 180], RATE)); layer.setPlanes(planes); layer.toggle(true, true);
  const { elements } = moving.matrix;
  for (let f = 2; f < 198; f++) {
    layer.show(f);
    if (!moving.visible) continue;
    for (const k of [0, 1, 2]) { close(elements[8 + k], planes[f].normal[k]); close(elements[12 + k], club[f][k]); }
  }
  assert.ok(functional.visible);
  assert.equal(moving.matrix.elements, elements);
  assert.equal(built, atLoad);
  layer.show(0);
  assert.equal(moving.visible, false, 'no plane at the ends of the recording');
});
