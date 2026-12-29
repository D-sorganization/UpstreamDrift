/** Backdrop modes for the SwingLab viewer (#17980): pure state, no DOM, synthetic assets only. */
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';

import {
  BACKDROP_MODES, BACKDROP_STORAGE_KEY, DEFAULT_BACKDROP_MODE,
  loadBackdropMode, normalizeBackdropMode, resolveBackdrop, saveBackdropMode,
} from '../../../src/motion_capture/swinglab_viewer/backdrop.mjs';

const spec = (mode) => resolveBackdrop(mode);
const fakeStorage = (initial = {}) => {
  const data = new Map(Object.entries(initial));
  return { getItem: (k) => data.get(k) ?? null, setItem: (k, v) => data.set(k, String(v)), data };
};

test('three modes resolve to distinct sky, ground and lighting specs', () => {
  assert.deepEqual([...BACKDROP_MODES], ['studio-dark', 'studio-light', 'parkland']);
  assert.equal(DEFAULT_BACKDROP_MODE, 'studio-dark');
  const [dark, light, park] = BACKDROP_MODES.map(spec);
  assert.equal(dark.sky, 0x0f1a21);
  assert.notEqual(light.sky, dark.sky);
  assert.equal(dark.fairway.visible, false);
  assert.equal(light.fairway.visible, false);
  assert.equal(park.fairway.visible, true);
  assert.equal(park.skyDome.visible, true);
  assert.equal(dark.skyDome.visible, false);
  assert.equal(park.grid.visible, false, 'fairway replaces the studio grid');
  assert.equal(dark.grid.visible, true);
  assert.ok(park.fairway.mowStripes >= 2 && park.green.visible && park.green.flagVisible, 'distant green/flag horizon cue');
  assert.ok(park.lighting.sunIntensity > dark.lighting.sunIntensity, 'parkland raises shadow contrast');
  for (const resolved of [dark, light, park]) {
    assert.equal(resolved.mode, BACKDROP_MODES.find((m) => spec(m) === resolved) ?? resolved.mode);
    assert.ok(Number.isFinite(resolved.lighting.sunIntensity));
  }
});

test('invalid modes are rejected, never silently coerced (Design by Contract)', () => {
  for (const bad of ['', 'Parkland', 'studio', null, undefined, 42, {}]) {
    assert.throws(() => normalizeBackdropMode(bad), /backdrop mode/, String(bad));
    assert.throws(() => resolveBackdrop(bad), /backdrop mode/);
  }
  assert.equal(normalizeBackdropMode(' parkland '), 'parkland');
});

test('specs are frozen snapshots, so a caller cannot mutate shared state', () => {
  const park = spec('parkland');
  assert.ok(Object.isFrozen(park) && Object.isFrozen(park.fairway));
  assert.throws(() => { park.fairway.visible = false; }, TypeError);
  assert.notEqual(spec('parkland'), park, 'each resolve returns its own snapshot');
  assert.deepEqual(spec('parkland'), park, 'same mode resolves deterministically');
});

test('mode persists deterministically and falls back to the default when unset or corrupt', () => {
  const storage = fakeStorage();
  assert.equal(loadBackdropMode(storage), DEFAULT_BACKDROP_MODE);
  saveBackdropMode(storage, 'parkland');
  assert.equal(storage.data.get(BACKDROP_STORAGE_KEY), 'parkland');
  assert.equal(loadBackdropMode(storage), 'parkland');
  assert.equal(loadBackdropMode(fakeStorage({ [BACKDROP_STORAGE_KEY]: 'bogus' })), DEFAULT_BACKDROP_MODE);
  assert.throws(() => saveBackdropMode(storage, 'bogus'), /backdrop mode/);
  assert.equal(loadBackdropMode(null), DEFAULT_BACKDROP_MODE, 'no storage keeps the default');
  assert.equal(loadBackdropMode({ getItem: () => { throw new Error('denied'); } }), DEFAULT_BACKDROP_MODE);
  saveBackdropMode(null, 'studio-light'); // must not throw without storage
});

test('the built page exposes the toggle, and the module passes node --check', () => {
  const html = fs.readFileSync(new URL('../../../src/motion_capture/swinglab_viewer/swinglab.html', import.meta.url), 'utf8');
  for (const mode of BACKDROP_MODES) assert.match(html, new RegExp(`value="${mode}"`));
  assert.match(html, /id="backdrop"/);
  const modulePath = path.join(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '../../../src/motion_capture/swinglab_viewer/backdrop.mjs');
  execFileSync(process.execPath, ['--check', modulePath]);
});
