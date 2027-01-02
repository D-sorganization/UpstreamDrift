import { openAnalysisControls, readyViewer, resolveSwingLabHtml } from './swinglab_browser_controls.mjs';
/** Drive the built export panel in Chromium; skipped where Playwright is absent (#17943). */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { pathToFileURL } from 'node:url';

import { buildSwingLabHtml } from '../../../src/motion_capture/swinglab_viewer/build.mjs';
import { generateDemoRW3 } from '../../../src/motion_capture/rw3_viewer/core.mjs';

const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'swinglab-export-'));
const html = resolveSwingLabHtml(buildSwingLabHtml, { outputPath: 'viewer.html', baseDir: directory });
let sharedBrowser;
test.after(async () => {
  await sharedBrowser?.close();
  fs.rmSync(directory, { recursive: true });
});

function playwright() {
  try { return createRequire(import.meta.url)('playwright'); } catch { return null; }
}
async function getBrowser() {
  sharedBrowser ??= await playwright().chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  return sharedBrowser;
}
const SKIP = { skip: playwright() ? false : 'Playwright is not installed' };

/** A recorder the test drives: nothing is delivered until the test says so. */
function fakeRecorder() {
  window.takes = [];
  window.MediaRecorder = class {
    static isTypeSupported(mime) { return mime.startsWith('video/webm'); }
    constructor() { this.state = 'inactive'; this.stops = 0; window.takes.push(this); }
    start() { this.state = 'recording'; }
    stop() { this.state = 'inactive'; this.stops += 1; }
    /** The only chunk, then stop, in the order a browser fires them after stop(). */
    finish(bytes) {
      this.ondataavailable({ data: new Blob(bytes.length ? [new Uint8Array(bytes)] : []) });
      this.onstop();
    }
  };
}

/** Animation frames the test can hold, so playback cannot reach its automatic stop first. */
function heldFrames() {
  const queue = new Map(), real = window.requestAnimationFrame.bind(window);
  let next = 1;
  window.holdFrames = false;
  window.requestAnimationFrame = (callback) => { queue.set(next, callback); return next++; };
  window.cancelAnimationFrame = (id) => queue.delete(id);
  const pump = (now) => {
    if (!window.holdFrames) {
      const due = [...queue.values()];
      queue.clear();
      for (const callback of due) callback(now);
    }
    real(pump);
  };
  real(pump);
}
const hold = (page, on) => page.evaluate((value) => { window.holdFrames = value; }, on);
const stops = (page, take) => page.evaluate((index) => window.takes[index].stops, take);

/** Record every string drawn on a 2D canvas: the captions burned into snapshots. */
function captionSpy() {
  window.captions = [];
  const fill = CanvasRenderingContext2D.prototype.fillText;
  CanvasRenderingContext2D.prototype.fillText = function fillText(text, ...rest) {
    window.captions.push(text);
    return fill.call(this, text, ...rest);
  };
}

/** Hold PNG encoding until the test releases it, as a slow encoder would. */
function heldEncoder() {
  window.encodes = [];
  const toBlob = HTMLCanvasElement.prototype.toBlob;
  HTMLCanvasElement.prototype.toBlob = function held(...args) { window.encodes.push(() => toBlob.apply(this, args)); };
}

/** EBML magic, a Cluster id and a payload that names the take. */
const webm = (take) => [0x1a, 0x45, 0xdf, 0xa3, 0x1f, 0x43, 0xb6, 0x75, ...Array(24).fill(take)];

async function withViewer(body, { init = [] } = {}) {
  const browser = await getBrowser();
  const context = await browser.newContext({ offline: true, viewport: { width: 1280, height: 800 } });
  try {
    const page = await context.newPage();
    page.setDefaultTimeout(15000);
    const problems = [], downloads = [];
    page.on('pageerror', (error) => problems.push(String(error)));
    page.on('download', (download) => downloads.push(download));
    for (const script of init) await page.addInitScript(script);
    await page.goto(pathToFileURL(html).href);
    await readyViewer(page);
    await openAnalysisControls(page);
    await page.locator('#export summary').click();
    await body(page, { browser: context, downloads });
    assert.deepEqual(problems, []);
  } finally { await context.close(); }
}

async function downloaded(page, selector) {
  const [download] = await Promise.all([page.waitForEvent('download'), page.locator(selector).click()]);
  return fs.readFileSync(await download.path(), 'utf8');
}

// heldFrames() freezes window.requestAnimationFrame; poll by timer so waits cannot deadlock.
const POLL = { polling: 50 };

async function openCapture(page, name, text) {
  await page.locator('#file').setInputFiles({ name, mimeType: 'text/plain', buffer: Buffer.from(text) });
  await page.waitForFunction(() => document.getElementById('summary').textContent.startsWith('Local file'), undefined, POLL);
}

const status = (page, pattern) => page.waitForFunction(
  (source) => new RegExp(source).test(document.getElementById('exportStatus').textContent), pattern.source, POLL);
const stopped = (page, take) => page.waitForFunction((index) => window.takes[index]?.stops === 1, take, POLL);

test('notes, draft and player stay with their capture and never reach the next report', SKIP, async () => {
  await withViewer(async (page) => {
    await page.locator('#reportPlayer').fill('Alpha Player');
    await page.locator('#noteText').fill('alpha-only note');
    await page.locator('#addNote').click();
    await page.locator('#noteText').fill('alpha draft');

    await page.locator('#up').selectOption('+Y');
    assert.equal(await page.locator('#reportPlayer').inputValue(), 'Alpha Player', 'new axes keep the player');
    assert.equal(await page.locator('#noteText').inputValue(), 'alpha draft', 'new axes keep the draft');
    const first = await downloaded(page, '#reportExport');
    assert.match(first, /Alpha Player/);
    assert.match(first, /alpha-only note/);

    await openCapture(page, 'B.rw3', generateDemoRW3());
    assert.equal(await page.locator('#reportPlayer').inputValue(), '', 'the next capture has no player yet');
    assert.equal(await page.locator('#noteText').inputValue(), '', 'the draft does not follow');
    await page.locator('#reportPlayer').fill('Bravo Player');
    await page.locator('#noteText').fill('bravo note');
    await page.locator('#addNote').click();
    const second = await downloaded(page, '#reportExport');
    assert.match(second, /Bravo Player/);
    assert.match(second, /B\.rw3/);
    assert.match(second, /bravo note/);
    assert.doesNotMatch(second, /Alpha Player|alpha-only note/);
  });
});

test('a chunk delivered only after stop is saved, and no restart happens before it', SKIP, async () => {
  await withViewer(async (page, { downloads }) => {
    await page.locator('#videoExport').click();
    await stopped(page, 0);
    assert.equal(await page.locator('#videoExport').isDisabled(), true, 'the take is still being written');
    assert.equal(downloads.length, 0);
    const [download] = await Promise.all([
      page.waitForEvent('download'),
      page.evaluate((bytes) => window.takes[0].finish(bytes), webm(7)),
    ]);
    assert.deepEqual([...fs.readFileSync(await download.path())], webm(7));
    await status(page, /Saved swing video/);
    assert.equal(await page.locator('#videoExport').isDisabled(), false);
  }, { init: [fakeRecorder] });
});

test('a cancelled take saves nothing and cannot leak into the next one', SKIP, async () => {
  await withViewer(async (page, { downloads }) => {
    await hold(page, true);
    await page.locator('#videoExport').click();
    assert.equal(await stops(page, 0), 0, 'the take is still running');
    await page.locator('#videoCancel').click();
    await stopped(page, 0);
    await hold(page, false);
    assert.equal(await page.locator('#videoExport').isDisabled(), true, 'no restart before the stop event');
    await page.evaluate((bytes) => window.takes[0].finish(bytes), webm(1));
    await status(page, /cancelled/);
    await page.locator('#videoExport').click();
    await stopped(page, 1);
    const [download] = await Promise.all([
      page.waitForEvent('download'),
      page.evaluate((bytes) => window.takes[1].finish(bytes), webm(2)),
    ]);
    assert.deepEqual([...fs.readFileSync(await download.path())], webm(2));
    assert.equal(downloads.length, 1);
  }, { init: [fakeRecorder, heldFrames] });
});

test('output without an encoded frame is an error, not a saved video', SKIP, async () => {
  await withViewer(async (page, { downloads }) => {
    for (const [take, bytes] of [[0, []], [1, [0x1a, 0x45, 0xdf, 0xa3, 0, 0, 0, 0]]]) {
      await page.locator('#videoExport').click();
      await stopped(page, take);
      await page.evaluate(([index, data]) => window.takes[index].finish(data), [take, bytes]);
      await status(page, /Video export failed: no video frame/);
      assert.equal(await page.locator('#videoExport').isDisabled(), false);
    }
    assert.equal(downloads.length, 0);
  }, { init: [fakeRecorder] });
});

test('opening another capture cancels the recording in progress', SKIP, async () => {
  await withViewer(async (page, { downloads }) => {
    await hold(page, true);
    await page.locator('#videoExport').click();
    assert.equal(await stops(page, 0), 0, 'the take is still running');
    await openCapture(page, 'B.rw3', generateDemoRW3());
    await stopped(page, 0);
    await hold(page, false);
    await page.evaluate((bytes) => window.takes[0].finish(bytes), webm(3));
    await status(page, /cancelled/);
    assert.equal(downloads.length, 0);
  }, { init: [fakeRecorder, heldFrames] });
});

test('a very short capture records a video that decodes', SKIP, async () => {
  const lines = generateDemoRW3().split('\n'), first = lines.findIndex((line) => line.trim() === '[Data]') + 2;
  await withViewer(async (page, { browser }) => {
    await openCapture(page, 'short.rw3', lines.slice(0, first + 12).join('\n'));
    assert.equal(await page.locator('#frame').getAttribute('max'), '11');
    const [download] = await Promise.all([page.waitForEvent('download'), page.locator('#videoExport').click()]);
    const data = fs.readFileSync(await download.path()).toString('base64');
    const player = await browser.newPage();
    const width = await player.evaluate((base64) => new Promise((resolve, reject) => {
      const video = document.createElement('video');
      video.onloadeddata = () => resolve(video.videoWidth);
      video.onerror = () => reject(new Error('the recording does not decode'));
      video.src = `data:video/webm;base64,${base64}`;
    }), data);
    assert.ok(width > 0, `decoded width ${width}`);
  });
});

/** Value and badge of the report row whose label starts with `label`. */
const reportRow = (report, label) => report.match(new RegExp(`<tr><td>${label}[^<]*</td><td>([^<]*)</td><td><span class="badge">([^<]*)</span>`)).slice(1);

async function setPin(page, index, frame) {
  await page.locator('#events summary').click();
  await page.locator('#eventIndex').selectOption(String(index));
  await page.locator('#primaryPin').fill(String(frame));
  await page.locator('#export summary').click();
}

const EVENT_NAMES = ['P1 · Address', 'P4 · Top', 'P6 · Shaft parallel', 'P7 · Impact'];
const SAMPLED = ['Biomechanics', 'SportsBox Linear (Sway/Thrust/Lift/Gap)', 'Club Delivery'];

/** Download the report and check that exactly the `edited` event names are free of the guide mark. */
async function reportWithCaptions(page, edited) {
  await page.evaluate(() => { window.captions.length = 0; });
  const report = await downloaded(page, '#reportExport');
  const burned = await page.evaluate(() => window.captions);
  for (const name of EVENT_NAMES) {
    const label = edited.includes(name) ? name : `${name} (Unedited Guide)`;
    assert.ok(report.includes(`<figcaption>${label} · frame `), `report caption: ${label}`);
    assert.ok(burned.some((text) => text.endsWith(label)), `image caption: ${label} in ${burned}`);
  }
  return report;
}

test('the report never presents an unedited guide pin as a measured event', SKIP, async () => {
  await withViewer(async (page) => {
    const untouched = await reportWithCaptions(page, []);
    assert.match(untouched, /Metric tables are sampled at frame 159: .*unedited guide, not a measured impact/);
    for (const title of SAMPLED) assert.ok(untouched.includes(`<h2>${title} · Frame 159 (P7 Unedited Guide)</h2>`), title);
    assert.deepEqual(reportRow(untouched, 'FSP perpendicular RMS'), ['Unavailable', 'Unavailable']);
    assert.deepEqual(reportRow(untouched, 'ISP determined at impact'), ['Unavailable', 'Unavailable']);
    assert.doesNotMatch(untouched, /address-zeroed/);

    // Impact alone: ISP at impact is known, but the FSP window still starts at a guide.
    await setPin(page, 6, 120);
    const impactOnly = await reportWithCaptions(page, ['P7 · Impact']);
    assert.match(impactOnly, /Metric tables are sampled at frame 120: .*set by the operator/);
    for (const title of SAMPLED) assert.ok(impactOnly.includes(`<h2>${title} · Frame 120</h2>`), title);
    assert.deepEqual(reportRow(impactOnly, 'FSP perpendicular RMS'), ['Unavailable', 'Unavailable']);
    assert.equal(reportRow(impactOnly, 'ISP determined at impact')[1], 'Derived');

    await setPin(page, 3, 70);
    const both = await reportWithCaptions(page, ['P4 · Top', 'P7 · Impact']);
    assert.equal(reportRow(both, 'FSP perpendicular RMS')[1], 'Derived');
  }, { init: [captionSpy] });
});

test('a PNG is named for the frame it shows, even when playback moves on while it encodes', SKIP, async () => {
  await withViewer(async (page) => {
    await page.locator('#frame').fill('10');
    await page.evaluate(() => { window.captions.length = 0; });
    await page.locator('#pngExport').click();
    assert.match((await page.evaluate(() => window.captions)).join(), /· frame 10 ·/);
    await page.locator('#frame').fill('100');
    const [download] = await Promise.all([
      page.waitForEvent('download'),
      page.evaluate(() => window.encodes.splice(0).forEach((encode) => encode())),
    ]);
    assert.equal(download.suggestedFilename(), 'swing-frame-10.png');
    await status(page, /Saved frame/);
    assert.equal(await page.locator('#exportStatus').textContent(), 'Saved frame 10 PNG.');
    assert.equal(await page.locator('#frame').inputValue(), '100', 'the export does not move the viewer');
  }, { init: [captionSpy, heldEncoder] });
});
