import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

import * as core from '../../../src/motion_capture/rw3_viewer/core.mjs';
import * as tracesRail from '../../../src/motion_capture/rw3_viewer/traces_rail.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const VIEWER_DIR = path.join(REPO_ROOT, 'src', 'motion_capture', 'rw3_viewer');
const BUILD_SCRIPT = path.join(VIEWER_DIR, 'build.mjs');
const VIEWER_SCRIPT = path.join(VIEWER_DIR, 'viewer.mjs');

function makeEl(tag = 'div') {
  const texts = [];
  const noop = () => {};
  const ctx = { scale: noop, beginPath: noop, moveTo: noop, lineTo: noop, stroke: noop, arc: noop, fill: noop, clearRect: noop, fillText: (t) => texts.push(String(t)) };
  const el = {
    tagName: tag.toUpperCase(), textContent: '', value: '', min: '0', max: '0', checked: false,
    disabled: false, ariaPressed: 'false', selectedIndex: 0, clientWidth: 640, clientHeight: 320,
    width: 640, height: 320, children: [], rows: [], dataset: {}, style: { setProperty: noop }, texts,
    classList: { toggle: noop }, getContext: () => ctx, setPointerCapture: noop,
    replaceChildren(...kids) { el.children = kids; el.rows = []; },
    append(...kids) { el.children.push(...kids); },
    insertRow() { const tr = makeEl('tr'); el.rows.push(tr); return tr; },
    click() { if (typeof el.onclick === 'function') el.onclick({ target: el }); },
  };
  return el;
}

function mountViewer() {
  const nodes = new Map();
  const $ = (id) => {
    if (!nodes.has(id)) {
      const el = makeEl(id === 'data' ? 'table' : 'div');
      if (id === 'views') el.children = [0, 1, 2, 3].map(() => makeEl('button'));
      if (id === 'rate') el.value = '1';
      if (id === 'trail') el.checked = true;
      nodes.set(id, el);
    }
    return nodes.get(id);
  };
  let activeParse = core.parseRW3;
  const sandbox = {
    ...core, ...tracesRail, parseRW3: (...args) => activeParse(...args),
    document: { getElementById: $, createElement: makeEl }, window: {},
    Option: class { constructor(text, value = text) { this.text = text; this.value = value; } },
    devicePixelRatio: 1, performance: { now: () => 0 }, requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {}, URL: { createObjectURL: () => 'blob:mock', revokeObjectURL: () => {} },
    Blob, setTimeout: () => 0, console,
  };
  const src = `${fs.readFileSync(VIEWER_SCRIPT, 'utf8')}\n;globalThis.__api = { load, seek, show, pose, table, plot, timeAt, setCapture: (c) => { capture = c; }, getState: () => ({ capture, frame, last }) };`;
  vm.runInNewContext(src, sandbox, { filename: VIEWER_SCRIPT });
  return { api: sandbox.__api, $, setParse: (fn) => { activeParse = fn; } };
}

const emptyCapture = (overrides = {}) => ({
  fileName: 'empty.rw3', meta: Object.create(null), extraSections: Object.create(null),
  columns: ['Club|X', 'Club|Y', 'Club|Z'], items: ['Club'], itemMap: { Club: { X: 0, Y: 1, Z: 2 } },
  rows: [], sampleRate: 200, playbackRate: 200, sampleRateAssumed: false, units: 'cms',
  unitScaleMeters: 0.01, declaredSamples: 0, declaredItems: 1, declaredSubitems: 3,
  malformedRows: 0, duplicateColumns: false, ...overrides,
});

test('P0: 0-row capture load/seek/show/pose/table renders explicit empty state safely', () => {
  const { api, $, setParse } = mountViewer();
  setParse(() => emptyCapture());
  assert.doesNotThrow(() => api.load('[Data]\nClub|X\tClub|Y\tClub|Z\n', 'Empty file'));
  assert.match($('error').textContent, /no.*(frame|row)|empty/i);
  assert.equal($('frame').disabled, true);
  assert.equal($('play').disabled, true);
  assert.equal(api.getState().last, -1);

  for (const fn of [() => api.seek(0), () => api.show(0), () => api.pose(), () => api.table()]) {
    assert.doesNotThrow(fn);
  }
  assert.equal(api.getState().frame, -1);
  assert.match($('time').textContent, /no frame/i);
  assert.match($('page').textContent, /no frame/i);
  assert.ok($('pose').texts.some((t) => /no frame/i.test(t)));
});

test('P0: timeAt validates non-negative integer index and finite positive sampleRate', () => {
  const { api } = mountViewer();
  assert.equal(api.timeAt(0), '0.0000 s');
  assert.equal(api.timeAt(120), '0.5000 s');
  for (const idx of [-1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, undefined, '0']) {
    assert.equal(api.timeAt(idx), '—', `expected placeholder for index ${String(idx)}`);
  }
  for (const rate of [null, 0, -240, Number.NaN, Number.POSITIVE_INFINITY, '240']) {
    api.setCapture({ ...api.getState().capture, sampleRate: rate });
    assert.equal(api.timeAt(1), 'No clock', `expected No clock for sampleRate ${String(rate)}`);
  }
});

test('P1: build.mjs rejects path traversal, outside absolute path, and symlink escape', () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'rw3-build-path-'));
  try {
    const base = path.join(tmp, 'base'), outside = path.join(tmp, 'outside');
    fs.mkdirSync(base);
    fs.mkdirSync(outside);
    fs.symlinkSync(outside, path.join(base, 'escape-link'), process.platform === 'win32' ? 'junction' : 'dir');
    const bad = ['../outside/evil.html', path.join('sub', '..', '..', 'outside', 'e2.html'), path.join(outside, 'abs.html'), path.join('escape-link', 'via-link.html')];
    for (const target of bad) {
      const res = spawnSync(process.execPath, [BUILD_SCRIPT, target], { cwd: base, encoding: 'utf8' });
      assert.notEqual(res.status, 0, `expected build.mjs to reject ${target}`);
      assert.match(res.stderr, /traversal|outside|escape|base/i);
    }
    assert.deepEqual(fs.readdirSync(outside), []);
    const okOut = path.join(base, 'ok.html');
    execFileSync(process.execPath, [BUILD_SCRIPT, okOut], { cwd: base, encoding: 'utf8' });
    assert.ok(fs.readFileSync(okOut, 'utf8').includes('<script type="module">'));
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('P1: build.mjs emits context-rich errors for missing and non-UTF8 source files', () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'rw3-build-src-'));
  try {
    const copyFixture = (dir) => {
      fs.mkdirSync(dir, { recursive: true });
      for (const name of ['build.mjs', 'core.mjs', 'traces_rail.mjs', 'viewer.mjs', 'viewer.html']) {
        fs.copyFileSync(path.join(VIEWER_DIR, name), path.join(dir, name));
      }
    };
    const missingDir = path.join(tmp, 'missing');
    copyFixture(missingDir);
    fs.unlinkSync(path.join(missingDir, 'viewer.mjs'));
    const resMissing = spawnSync(process.execPath, [path.join(missingDir, 'build.mjs'), 'out.html'], { cwd: missingDir, encoding: 'utf8' });
    assert.notEqual(resMissing.status, 0);
    assert.match(resMissing.stderr, /missing required rw3 viewer source file/i);
    assert.match(resMissing.stderr, /viewer\.mjs/);

    const badUtf8Dir = path.join(tmp, 'badutf8');
    copyFixture(badUtf8Dir);
    fs.writeFileSync(path.join(badUtf8Dir, 'core.mjs'), Buffer.from([0xff, 0xfe, 0x80, 0x20]));
    const resUtf8 = spawnSync(process.execPath, [path.join(badUtf8Dir, 'build.mjs'), 'out.html'], { cwd: badUtf8Dir, encoding: 'utf8' });
    assert.notEqual(resUtf8.status, 0);
    assert.match(resUtf8.stderr, /utf-?8/i);
    assert.match(resUtf8.stderr, /core\.mjs/);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('P1: core.mjs targeted edge-case unit coverage', () => {
  assert.equal(core.DEFAULT_PLAYBACK_RATE_HZ, 240);
  assert.throws(() => core.parseRW3(null), TypeError);
  assert.throws(() => core.parseRW3('[Data]\n\t\t\n1\t2\n'), /no columns/i);

  const plain = core.parseRW3('[Units]\nm\n[Sample Rate]\n100\n[Data]\nAlpha\n5\n', 'dir\\clip.rw3');
  assert.deepEqual(plain.items, ['General']);
  assert.equal(core.computeChannelStats(plain)[0].std, 0);
  assert.deepEqual(core.computeBounds(plain), { cx: 0, cy: 0, cz: 0, minZ: -80, radius: 120 });

  const oneXyz = core.parseRW3('[Units]\nm\n[Sample Rate]\n100\n[Data]\nClub|X\tClub|Y\tClub|Z\n1\t2\t3\n');
  assert.deepEqual(Array.from(core.computeSpeedSeries(oneXyz, 'Club')), [0]);
  assert.throws(() => core.computeSpeedSeries(oneXyz, 'Missing'), /lacks X, Y, Z/);
  assert.throws(() => core.buildPlottedCsv(oneXyz, []), /At least one plotted series/);
  assert.equal(core.unitScaleToMeters(123), null);
  const b = core.computeBounds(oneXyz);
  assert.equal(core.projectPoint3D(b.cx, b.cy, b.cz, b, { yaw: 0, pitch: 0, dist: 1, panX: 0, panY: 0, panZ: 0 }, 800, 600), null);
  const meta = core.buildMetadataPayload(plain, { includeHeaderMeta: true });
  assert.equal(meta.file_name, 'clip.rw3');
  assert.equal(meta.header_metadata.Units, 'm');
});

test('P2: pose() skips cleanly when triad enabled and capture.itemMap[item] is missing', () => {
  const { api, $ } = mountViewer();
  $('trail').checked = false;
  $('triad').checked = true;
  const base = api.getState().capture;
  let clubLookups = 0;
  const flakyItemMap = Object.create(null);
  Object.defineProperty(flakyItemMap, 'Club', { enumerable: true, get() { return ++clubLookups <= 3 ? base.itemMap.Club : undefined; } });
  api.setCapture({ ...base, items: ['Club', 'Ghost'], itemMap: flakyItemMap });
  assert.doesNotThrow(() => api.pose());
  api.setCapture({ ...base, items: ['Club'], itemMap: Object.create(null) });
  assert.doesNotThrow(() => api.pose());
});
