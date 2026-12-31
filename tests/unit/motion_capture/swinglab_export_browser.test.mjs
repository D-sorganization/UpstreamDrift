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
const html = buildSwingLabHtml({ outputPath: 'viewer.html', baseDir: directory });
test.after(() => fs.rmSync(directory, { recursive: true }));

function playwright() {
  try { return createRequire(import.meta.url)('playwright'); } catch { return null; }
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

/** EBML magic, a Cluster id and a payload that names the take. */
const webm = (take) => [0x1a, 0x45, 0xdf, 0xa3, 0x1f, 0x43, 0xb6, 0x75, ...Array(24).fill(take)];

async function withViewer(body, { init = null } = {}) {
  const browser = await playwright().chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  try {
    const page = await browser.newPage({ offline: true, viewport: { width: 1280, height: 800 } });
    page.setDefaultTimeout(15000);
    const problems = [], downloads = [];
    page.on('pageerror', (error) => problems.push(String(error)));
    page.on('download', (download) => downloads.push(download));
    if (init) await page.addInitScript(init);
    await page.goto(pathToFileURL(html).href);
    await page.locator('#export summary').click();
    await body(page, { browser, downloads });
    assert.deepEqual(problems, []);
  } finally { await browser.close(); }
}

async function downloaded(page, selector) {
  const [download] = await Promise.all([page.waitForEvent('download'), page.locator(selector).click()]);
  return fs.readFileSync(await download.path(), 'utf8');
}

async function openCapture(page, name, text) {
  await page.locator('#file').setInputFiles({ name, mimeType: 'text/plain', buffer: Buffer.from(text) });
  await page.waitForFunction(() => document.getElementById('summary').textContent.startsWith('Local file'));
}

const status = (page, pattern) => page.waitForFunction(
  (source) => new RegExp(source).test(document.getElementById('exportStatus').textContent), pattern.source);
const stopped = (page, take) => page.waitForFunction((index) => window.takes[index]?.stops === 1, take);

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
  }, { init: fakeRecorder });
});

test('a cancelled take saves nothing and cannot leak into the next one', SKIP, async () => {
  await withViewer(async (page, { downloads }) => {
    await page.locator('#videoExport').click();
    await page.locator('#videoCancel').click();
    await stopped(page, 0);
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
  }, { init: fakeRecorder });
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
  }, { init: fakeRecorder });
});

test('opening another capture cancels the recording in progress', SKIP, async () => {
  await withViewer(async (page, { downloads }) => {
    await page.locator('#videoExport').click();
    await openCapture(page, 'B.rw3', generateDemoRW3());
    await stopped(page, 0);
    await page.evaluate((bytes) => window.takes[0].finish(bytes), webm(3));
    await status(page, /cancelled/);
    assert.equal(downloads.length, 0);
  }, { init: fakeRecorder });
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
