/** Drop a custom RW3 onto the second viewport without replacing Player A (#17937). */
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { pathToFileURL } from 'node:url';

import { generateDemoRW3 } from '../../../src/motion_capture/rw3_viewer/core.mjs';
import { buildSwingLabHtml } from '../../../src/motion_capture/swinglab_viewer/build.mjs';

test('dropping on the second viewport updates only the reference at P4', async (t) => {
  let chromium;
  try {
    ({ chromium } = createRequire(import.meta.url)('playwright'));
  } catch (error) {
    if (error.code !== 'MODULE_NOT_FOUND') throw error;
    return t.skip('Playwright is not installed');
  }
  const directory = mkdtempSync(join(tmpdir(), 'swinglab-drop-'));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const html = buildSwingLabHtml({ outputPath: 'drop.html', baseDir: directory });
  const browser = await chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  t.after(() => browser.close());
  for (const viewport of [{ width: 1280, height: 800 }, { width: 390, height: 844 }]) {
    const page = await browser.newPage({ offline: true, viewport });
    page.setDefaultTimeout(7000);
    await page.goto(pathToFileURL(html).href);
    if (viewport.width === 390) await page.locator('#toggle').click();
    await page.locator('#events summary').click();
    await page.locator('#reference17937').click();
    await page.locator('#split').check();
    await page.locator('#deltaOn').check();
    const primary = await page.locator('#primaryLabel').textContent();
    const ghost = page.locator('#ghostLabel');
    assert.match(await ghost.textContent(), /40 · 0.4000 s/);
    await page.locator('#toggle').click();
    const stage = page.locator('#stage');
    await stage.scrollIntoViewIfNeeded();
    const rect = await stage.boundingBox();
    assert.equal(rect.width >= rect.height, viewport.width === 1280);
    await stage.evaluate((element, rw3) => {
      const dataTransfer = new DataTransfer();
      dataTransfer.items.add(new File([rw3], 'second.rw3'));
      const { x, y, width, height } = element.getBoundingClientRect();
      element.dispatchEvent(new DragEvent('drop', {
        bubbles: true, cancelable: true, dataTransfer,
        clientX: x + width * (width >= height ? 0.75 : 0.5),
        clientY: y + height * (width >= height ? 0.5 : 0.75),
      }));
    }, generateDemoRW3());
    await ghost.filter({ hasText: '80 · 0.3333 s' }).waitFor({ state: 'attached' });
    assert.equal(await page.locator('#primaryLabel').textContent(), primary);
    assert.equal(await page.locator('#deltas tbody').count(), 10);
    assert.equal(await page.locator('#error').textContent(), '');
    await page.close();
  }
});
