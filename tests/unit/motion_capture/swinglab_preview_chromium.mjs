/** Run explicitly with Playwright and Chromium to measure the offline bundle's IK kernel. */
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import test from 'node:test';
import { buildSwingLabHtml } from '../../../src/motion_capture/swinglab_viewer/build.mjs';

test('Chromium solves the demo at 60 Hz and round-trips a preview offline', async t => {
  const baseDir = mkdtempSync(join(tmpdir(), 'swinglab-preview-'));
  t.after(() => rmSync(baseDir, { recursive: true }));
  const path = buildSwingLabHtml({ baseDir });
  const html = readFileSync(path, 'utf8');
  // Instrument only this temporary bundle, in the same module scope as the viewer.
  const end = html.lastIndexOf('</script>');
  const probe = `
    const runStep = compilePreview(await driverForViewer(), swing);
    const result = new Float64Array(52), samples = new Float64Array(swing.last + 1);
    for (let i = 0; i < 50; i++) runStep(i, result);
    for (let i = 0; i < samples.length; i++) {
      const start = performance.now();
      const rms = runStep(i, result);
      samples[i] = performance.now() - start;
      if (!Number.isFinite(rms)) throw new Error('Unsolved demo frame');
    }
    window.ikP95 = samples.sort()[Math.ceil(samples.length * 0.95) - 1];`;
  writeFileSync(path, html.slice(0, end) + probe + html.slice(end));
  const { chromium } = createRequire(import.meta.url)('playwright');
  const browser = await chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  t.after(() => browser.close());
  const page = await browser.newPage({ offline: true });
  await page.goto(pathToFileURL(path).href);
  await page.waitForFunction(() => Number.isFinite(window.ikP95));
  const ms = await page.evaluate(() => window.ikP95);
  t.diagnostic('Chromium DLS p95 ' + ms.toFixed(3) + ' ms');
  assert.ok(ms < 1000 / 60);
  await page.click('#fitting summary');
  await page.click('#previewIk');
  const fitted = () => page.waitForFunction(() => document.querySelector('#provenance').textContent === 'FITTED_PREVIEW');
  await fitted();
  const saved = page.waitForEvent('download');
  await page.click('#savePreview');
  const json = await (await saved).path();
  const data = JSON.parse(readFileSync(json, 'utf8'));
  assert.equal(data.q_rad.length, 240);
  assert.ok(data.unweighted_residuals_mm[0] < 200);
  await page.click('#clearFit');
  assert.equal(await page.textContent('#provenance'), 'MEASURED');
  await page.setInputFiles('#fitFile', json);
  await fitted();
});
