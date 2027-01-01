/** Trace selection, palette and camera presets (#17964). */
import assert from 'node:assert/strict';
import test from 'node:test';

import * as cameras from '../../../src/motion_capture/swinglab_viewer/camera_presets.mjs';
import * as drawer from '../../../src/motion_capture/swinglab_viewer/trace_drawer.mjs';
import { buildTrack } from '../../../src/motion_capture/swinglab_viewer/traces.mjs';
import { generateDemoRW3, parseRW3 } from '../../../src/motion_capture/rw3_viewer/core.mjs';

/** Demo tracks, optionally mirrored into a left-handed golfer (y flips, so left and right swap). */
function demoTracks({ leftHanded = false, drop = [] } = {}) {
  const parsed = parseRW3(generateDemoRW3());
  const swap = (item) => (/^[LR][A-Z]/.test(item) ? (item[0] === 'L' ? 'R' : 'L') + item.slice(1) : item);
  return parsed.items.filter((item) => !drop.includes(item)).map((item) => {
    const track = buildTrack(parsed, item);
    if (!leftHanded) return track;
    for (let f = 0; f < track.frames; f++) track.positions[3 * f + 1] *= -1;
    return { ...track, item: swap(item) };
  });
}

/** Machado et al. (2009) full-severity simulations on linear RGB. */
const VISION = {
  normal: [1, 0, 0, 0, 1, 0, 0, 0, 1],
  protan: [0.152286, 1.052583, -0.204868, 0.114503, 0.786281, 0.099216, -0.003882, -0.048116, 1.051998],
  deutan: [0.367322, 0.860646, -0.227968, 0.280085, 0.672501, 0.047413, -0.01182, 0.04294, 0.968881],
  tritan: [1.255528, -0.076749, -0.178779, -0.078411, 0.930809, 0.147602, 0.004733, 0.691367, 0.3039],
};
const linear = (hex) => [16, 8, 0].map((s) => { const c = ((hex >> s) & 255) / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; });
const luminance = (hex) => { const [r, g, b] = linear(hex); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
function lab(m, hex) {
  const v = linear(hex), [r, g, b] = [0, 3, 6].map((i) => Math.min(1, Math.max(0, m[i] * v[0] + m[i + 1] * v[1] + m[i + 2] * v[2])));
  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const x = f((0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.9505), y = f(0.2126 * r + 0.7152 * g + 0.0722 * b), z = f((0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.089);
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
}

for (const [stage, palette, background] of [['dark', drawer.TRACE_PALETTE, 0x0f1a21], ['light', drawer.LIGHT_TRACE_PALETTE, 0xdfe8ea]]) test(`eight trace hues stay apart under simulated color vision deficiency on a ${stage} stage`, () => {
  assert.equal(new Set(palette).size, 8);
  for (const [name, matrix] of Object.entries(VISION)) {
    const points = palette.map((hex) => lab(matrix, hex));
    points.forEach((a, i) => points.slice(i + 1).forEach((b, j) => {
      const delta = Math.hypot(...a.map((v, k) => v - b[k]));
      assert.ok(delta > 25, `${name}: hues ${i} and ${i + 1 + j} differ by ${delta.toFixed(1)}`);
    }));
  }
  for (const hex of palette) {
    const [low, high] = [luminance(hex), luminance(background)].sort((a, b) => a - b);
    assert.ok((high + 0.05) / (low + 0.05) > 4.5, hex.toString(16));
  }
});

test('every joint is listed once, under its anatomical group', () => {
  const items = demoTracks().map(({ item }) => item), groups = drawer.groupItems([...items, 'Mystery']);
  assert.deepEqual(groups.map(({ name }) => name), ['Club and hands', 'Trunk and head', 'Arms', 'Legs', 'Other']);
  assert.deepEqual(groups.flatMap((group) => group.items).sort(), [...items, 'Mystery'].sort());
  assert.equal(drawer.jointLabel('LUprArm'), 'Left upper arm');
  assert.equal(drawer.jointLabel('Mystery'), 'Mystery');
});

test('presets follow the lead arm of the golfer', () => {
  const right = demoTracks(), left = demoTracks({ leftHanded: true });
  assert.deepEqual([drawer.leadSide(right), drawer.leadSide(left), drawer.leadSide(demoTracks({ drop: ['Club'] }))], ['L', 'R', null]);
  assert.deepEqual(drawer.presetItems('Club+Hands', right), ['Club', 'LHand', 'RHand']);
  assert.deepEqual(drawer.presetItems('Kinematic Sequence', right), ['Pelvis', 'UprBody', 'LUprArm', 'Club']);
  assert.deepEqual(drawer.presetItems('Kinematic Sequence', left), ['Pelvis', 'UprBody', 'RUprArm', 'Club']);
  assert.deepEqual(drawer.presetItems('Lower Body', right), ['Pelvis', 'LShin', 'LFoot', 'RShin', 'RFoot']);
  assert.deepEqual(drawer.presetItems('Clear', right), []);
  assert.deepEqual(drawer.presetItems('Club+Hands', demoTracks({ drop: ['RHand'] })), ['Club', 'LHand'], 'absent joints are skipped');
  assert.throws(() => drawer.presetItems('Nope', right), RangeError);
});

test('a joint keeps its color while active, and more than six traces only warn', () => {
  const picked = drawer.createSelection();
  picked.replace(['Club', 'LHand', 'RHand']);
  const hand = picked.color('RHand');
  picked.toggle('LHand', false); picked.toggle('Pelvis', true);
  assert.equal(picked.color('RHand'), hand);
  assert.equal(picked.color('Pelvis'), drawer.TRACE_PALETTE[1], 'the freed hue is reused');
  assert.equal(new Set(picked.items().map(picked.color)).size, 3);
  picked.replace(['a', 'b', 'c', 'd', 'e', 'f']);
  assert.equal(picked.warning(), '');
  picked.toggle('g', true);
  assert.match(picked.warning(), /^7 traces/);
  picked.replace(['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i']);
  assert.equal(picked.items().length, 9, 'the limit is soft');
  assert.equal(picked.color('zzz'), null);
  assert.equal(picked.color('b', true), drawer.LIGHT_TRACE_PALETTE[1], 'a joint keeps its place in the palette of a light stage');
});

test('presets look from the front, from behind the hands and from above, for either handedness', () => {
  for (const [leftHanded, trail] of [[false, [0, -1]], [true, [0, 1]]]) {
    const view = cameras.addressView(demoTracks({ leftHanded }));
    assert.equal(view.assumed, false);
    const eye = (name) => { const { yaw, pitch } = cameras.cameraPreset(name, view); return [Math.cos(yaw) * Math.cos(pitch), Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch)]; };
    assert.ok(eye('Face-On')[0] > 0.98, 'the demo golfer faces +X');
    assert.ok(eye('DTL')[0] < 0.05 && eye('DTL')[1] * trail[1] > 0.95, 'down the line is seen from the trail side');
    assert.ok(eye('Overhead')[2] > 0.99);
  }
});

test('the impact preset aims at the lowest club sample from close by', () => {
  const tracks = demoTracks(), view = cameras.addressView(tracks), club = tracks.find(({ item }) => item === 'Club');
  const { target, distance } = cameras.cameraPreset('Impact', view), lowest = Math.min(...Array.from({ length: club.frames }, (_, f) => club.positions[3 * f + 2]));
  assert.ok(Math.abs(target[2] - lowest) < 0.11);
  assert.ok(distance < 0.6 * cameras.cameraPreset('Face-On', view).distance);
  assert.throws(() => cameras.cameraPreset('Nope', view), RangeError);
});

test('without shoulders the facing is assumed and says so; an empty capture still frames', () => {
  assert.equal(cameras.addressView(demoTracks({ drop: ['LUprArm', 'RUprArm'] })).assumed, true);
  const empty = demoTracks().map((track) => ({ ...track, valid: new Uint8Array(track.frames) }));
  assert.ok(Object.values(cameras.cameraPreset('Face-On', cameras.addressView(empty))).flat().every(Number.isFinite));
});
