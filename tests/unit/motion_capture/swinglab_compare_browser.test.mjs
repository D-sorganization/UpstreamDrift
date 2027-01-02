import { openAnalysisControls, readyViewer, resolveSwingLabHtml } from './swinglab_browser_controls.mjs';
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
const html = resolveSwingLabHtml(buildSwingLabHtml, { outputPath: 'viewer.html', baseDir: directory });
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
    await page.addInitScript(countGpu);
    await page.goto(pathToFileURL(html).href);
    await readyViewer(page);
    page.setDefaultTimeout(4000);
    await openAnalysisControls(page);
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
    // V3 frames the fitted golfer; put the guide on a visible body landmark.
    await page.selectOption('#coachStart', 'Pelvis');
    const halves = () => page.locator('#scene').evaluate(async source => {
      // Panel content can change the split viewport through ResizeObserver.
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      document.getElementById('frame').dispatchEvent(new Event('input'));
      const copy = Object.assign(document.createElement('canvas'), { width: source.width / 2, height: source.height });
      const read = x => { copy.getContext('2d').drawImage(source, x, 0); return copy.toDataURL(); };
      return [read(0), read(-copy.width)];
    });
    const [player, reference] = await halves();
    await page.click('#addCoach');
    const [marked, other] = await halves();
    assert.ok(marked !== player && other === reference,
      `the guide belongs to Player A alone (player changed: ${marked !== player}, reference unchanged: ${other === reference})`);
    await page.click('#coach summary');
    await page.setViewportSize({ width: 390, height: 844 });
    assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
  } finally { await browser.close(); }
});
