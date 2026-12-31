/** Side-by-side compare page: deltas, two views and no leaked GPU buffers (#17937). */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { pathToFileURL } from 'node:url';

import { buildSwingLabHtml } from '../../../src/motion_capture/swinglab_viewer/build.mjs';

const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'swinglab-compare-'));
const html = buildSwingLabHtml({ outputPath: 'viewer.html', baseDir: directory });
test.after(() => fs.rmSync(directory, { recursive: true }));

function playwright() {
  try { return createRequire(import.meta.url)('playwright'); } catch { return null; }
}

/** Count live GL buffers and contexts from inside the page. */
function countGpu() {
  window.gpu = { buffers: 0, contexts: new Set() };
  for (const type of [WebGLRenderingContext, WebGL2RenderingContext]) {
    const { createBuffer, deleteBuffer } = type.prototype;
    type.prototype.createBuffer = function () { window.gpu.buffers++; window.gpu.contexts.add(this); return createBuffer.call(this); };
    type.prototype.deleteBuffer = function (buffer) { if (buffer) window.gpu.buffers--; return deleteBuffer.call(this, buffer); };
  }
}

test('load the reference, compare side by side and remove it without leaks', { skip: !playwright() }, async () => {
  const browser = await playwright().chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  try {
    const page = await browser.newPage({ offline: true, viewport: { width: 1280, height: 800 } });
    page.setDefaultTimeout(4000);
    await page.addInitScript(countGpu);
    await page.goto(pathToFileURL(html).href);
    await page.locator('#events summary').click();
    const cycle = async () => {
      await page.locator('#reference17937').click();
      await page.locator('#ghostPin').waitFor();
      await page.locator('#split').check();
      await page.locator('#deltaOn').check();
      assert.equal(await page.locator('#deltas tbody').count(), 10);
      assert.match(await page.locator('#deltas').textContent(), /P7 · Impact/);
      assert.match(await page.locator('#deltas').textContent(), /[+−]\d+\.\d/);
      assert.equal(await page.locator('.view-name:visible').count(), 2);
      await page.locator('#deltaOn').uncheck();
      await page.locator('#split').uncheck();
      await page.locator('#clearGhost').click();
      return page.evaluate(() => window.gpu.buffers);
    };
    const first = await cycle();
    assert.equal(await cycle(), first, 'a second reference leaves no buffers behind');
    assert.equal(await page.evaluate(() => window.gpu.contexts.size), 1, 'one WebGL context');
    assert.equal(await page.locator('.view-name:visible').count(), 0);
    await page.locator('#reference17937').click();
    await page.locator('#split').check();
    await page.click('#events summary');
    await page.click('#coach summary');
    await page.selectOption('#coachKind', 'plane');
    const halves = () => page.locator('#scene').evaluate(source => {
      document.getElementById('frame').dispatchEvent(new Event('input'));
      const copy = Object.assign(document.createElement('canvas'), { width: source.width / 2, height: source.height });
      const read = x => { copy.getContext('2d').drawImage(source, x, 0); return copy.toDataURL(); };
      return [read(0), read(-copy.width)];
    });
    const [player, reference] = await halves();
    await page.click('#addCoach');
    const [marked, other] = await halves();
    assert.ok(marked !== player && other === reference, 'the guide belongs to Player A alone');
    await page.click('#coach summary');
    await page.setViewportSize({ width: 390, height: 844 });
    assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
  } finally { await browser.close(); }
});

test('offline mixed comparison, drop replacement, phase scrubbing and rig disposal', async () => {
  const { c3dFixture } = await import('./swinglab_c3d_fixture.mjs');
  const browser = await playwright().chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  try {
    const page = await browser.newPage({ offline: true, viewport: { width: 1280, height: 800 } });
    page.setDefaultTimeout(5000);
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.addInitScript(countGpu);
    await page.goto(pathToFileURL(html).href);
    const capture = { name: 'test.C3D', mimeType: 'application/octet-stream', buffer: c3dFixture({ labels: ['Club', 'LHand', 'RHand', '<img>'] }) };
    await page.click('#events summary');
    await page.setInputFiles('#ghostFile', capture);
    await page.locator('#ghostPin').waitFor();
    await page.check('#split');
    await page.check('#deltaOn');
    await page.fill('#comparePhase', '600');
    assert.equal(await page.inputValue('#frame'), '159');
    assert.match(await page.textContent('#ghostTime'), /79 · 0.6583 s/);
    const drop = async bytes => page.locator('#stage').evaluate((node, data) => {
      const box = node.getBoundingClientRect(), files = new DataTransfer();
      files.items.add(new File([new Uint8Array(data)], 'other.c3d'));
      node.dispatchEvent(new DragEvent('drop', { bubbles: true, dataTransfer: files,
        clientX: box.x + box.width * 0.8, clientY: box.y + box.height * 0.8 }));
    }, [...bytes]);
    await drop(c3dFixture({ floating: true, rate: 250, frames: 250 }));
    await page.waitForFunction(() => document.querySelector('#ghostPin').value === '83');
    assert.equal(await page.inputValue('#primaryPin'), '80');
    await drop([1, 2, 3]);
    await page.locator('#error').filter({ hasText: 'Cannot open ghost' }).waitFor();
    assert.equal(await page.inputValue('#ghostPin'), '83');
    const cycle = async () => {
      await page.setInputFiles('#file', capture);
      await page.locator('#ghostPin').waitFor({ state: 'hidden' });
      await page.setInputFiles('#ghostFile', capture);
      await page.locator('#ghostPin').waitFor();
      assert.equal(await page.locator('#deltas tbody').count(), 10);
      assert.equal(await page.locator('img').count(), 0);
      return page.evaluate(() => window.gpu.buffers);
    };
    const initial = await cycle();
    assert.equal(await cycle(), initial);
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
});
