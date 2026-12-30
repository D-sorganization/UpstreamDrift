/** Build the viewer and drive it offline in Chromium; skipped where Playwright is absent (#17960). */
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { pathToFileURL } from 'node:url';

import { buildSwingLabHtml, inlineModule } from '../../../src/motion_capture/swinglab_viewer/build.mjs';
import { contrastRatio } from './swinglab_contrast.mjs';

const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'swinglab-'));
const html = buildSwingLabHtml({ outputPath: 'viewer.html', baseDir: directory });
test.after(() => fs.rmSync(directory, { recursive: true }));

function playwright() {
  try { return createRequire(import.meta.url)('playwright'); } catch { return null; }
}

/** Contrast the browser really computes for each control, so a cascade mistake cannot hide. */
async function contrasts(page) {
  const colors = await page.evaluate(() => ['#backdrop', '#joint', '#demo', '#play', '#gap', '#open', '#hover', '#error'].map((target) => {
    const { color, backgroundColor } = getComputedStyle(document.querySelector(target));
    return [target, color, backgroundColor, getComputedStyle(document.body).backgroundColor];
  }));
  return colors.map(([target, ...rest]) => [target, contrastRatio(...rest)]);
}

test('the bundle is one valid script with no import left and no HTML sink', () => {
  const text = fs.readFileSync(html, 'utf8');
  const [, app] = text.match(/<script type="module">([^]*)<\/script>/);
  // Modules share one scope, so a name declared twice is a syntax error here.
  const script = path.join(directory, 'bundle.mjs');
  fs.writeFileSync(script, app);
  execFileSync(process.execPath, ['--check', script]);
  assert.doesNotMatch(app, /^\s*import\b|innerHTML|insertAdjacentHTML|https?:/m);
  const module = "import {\n  a,\n} from './a.mjs';\nexport const b = a;\n";
  assert.equal(inlineModule(module.replaceAll('\n', '\r\n'), 'b.mjs'), inlineModule(module, 'b.mjs'), 'a Windows checkout builds the same bundle');
  assert.throws(() => inlineModule("import fs from 'node:fs';\n", 'x.mjs'), /cannot be inlined/);
});

test('backdrop toggle switches modes, persists across reload, and renders at both viewports (#17980)', { skip: playwright() ? false : 'Playwright is not installed' }, async () => {
  const browser = await playwright().chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  try {
    const context = await browser.newContext({ offline: true, viewport: { width: 1280, height: 800 } });
    const page = await context.newPage();
    const problems = [];
    page.on('pageerror', (error) => problems.push(String(error)));
    await page.goto(pathToFileURL(html).href);
    const shots = {};
    for (const mode of ['studio-dark', 'studio-light', 'parkland']) {
      await page.locator('#backdrop').selectOption(mode);
      assert.equal(await page.locator('body').getAttribute('data-backdrop'), mode);
      assert.equal(await page.locator('#backdrop').inputValue(), mode);
      assert.equal(await page.evaluate(() => localStorage.getItem('swinglab.backdrop.v1')), mode);
      shots[mode] = await page.locator('#scene').screenshot();
      assert.ok(shots[mode].length > 1000, `${mode} renders a non-blank scene`);
      if (mode === 'studio-light') {
        for (const [target, ratio] of await contrasts(page)) assert.ok(ratio >= 4.5, `${mode} ${target} contrast ${ratio.toFixed(2)}:1`);
      }
    }
    assert.ok(!shots['studio-dark'].equals(shots['studio-light']) && !shots['studio-light'].equals(shots['parkland']), 'each mode renders differently');
    await page.reload();
    assert.equal(await page.locator('#backdrop').inputValue(), 'parkland', 'persisted mode is restored on reload');
    const phone = await (await browser.newContext({ offline: true, viewport: { width: 390, height: 844 } })).newPage();
    phone.on('pageerror', (error) => problems.push(String(error)));
    await phone.goto(pathToFileURL(html).href);
    await phone.locator('#backdrop').selectOption('parkland');
    assert.ok((await phone.locator('#scene').screenshot()).length > 1000, 'parkland renders at phone size');
    assert.deepEqual(problems, []);
  } finally { await browser.close(); }
});

test('scrub, jump to gaps and hover in an offline page', { skip: playwright() ? false : 'Playwright is not installed' }, async () => {
  const browser = await playwright().chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  try {
    const page = await (await browser.newContext({ offline: true, viewport: { width: 1280, height: 800 } })).newPage();
    const problems = [];
    page.on('pageerror', (error) => problems.push(String(error)));
    page.on('console', (message) => message.type() === 'error' && problems.push(message.text()));
    page.on('request', (request) => request.url() !== pathToFileURL(html).href && problems.push(request.url()));
    await page.goto(pathToFileURL(html).href);
    const frame = page.locator('#frame'), status = page.locator('#status');

    assert.equal(await page.locator('#rail').getAttribute('aria-label'), 'Frame status: 2 short gaps, 1 dropouts');
    for (const start of ['60', '126', '150', '60']) {
      await page.locator('#gap').click();
      assert.equal(await frame.inputValue(), start);
    }
    assert.match(await status.textContent(), /^LHand · frame 60 · .*short gap, no measurement · frames 60–62 \(3\)$/, 'the joint with the gap is named');
    await page.locator('#joint').selectOption('Club');
    await page.locator('#gap').click();
    assert.match(await status.textContent(), /^Club · frame 126 · .*short gap, no measurement · frames 126–129 \(4\)$/);

    const rail = await page.locator('#rail').boundingBox();
    await page.mouse.move(rail.x + rail.width * (155.5 / 240), rail.y + 5);
    assert.match(await page.locator('#hover').textContent(), /frame 155 .*dropout, no measurement · frames 150–162/);

    await page.locator('#file').setInputFiles({ name: '<img src=x>.rw3', mimeType: 'text/plain', buffer: Buffer.from('[Units]\ncms\n[Data]\n<b>A</b>|X\t<b>A</b>|Y\t<b>A</b>|Z\n1\t2\t3\n\t\t\n4\t5\t6\n') });
    await page.waitForFunction(() => document.getElementById('frame').max === '2');
    assert.match(await status.textContent(), /^<b>A<\/b> · frame 0 · no clock/);
    assert.equal(await page.locator('b, img').count(), 0);

    await page.locator('#file').setInputFiles({ name: 'bad.rw3', mimeType: 'text/plain', buffer: Buffer.from('nothing') });
    await page.waitForFunction(() => document.getElementById('error').textContent.startsWith('Cannot open'));
    assert.equal(await frame.getAttribute('max'), '2', 'a failed import keeps the previous capture');
    assert.deepEqual(problems, []);
  } finally { await browser.close(); }
});

test('validation follows selection and resets target confirmation on each import', { skip: !playwright() }, async () => {
  const browser = await playwright().chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  try {
    for (const width of [1280, 390]) {
      const page = await browser.newPage({ offline: true, viewport: { width, height: 844 } });
      await page.goto(pathToFileURL(html).href);
      assert.equal(await page.locator('#inspector').count(), 1);
      await page.locator('#inspector summary').click();
      assert.match(await page.innerText('#quality'), /240 Hz.*cms.*20\/2880/);
      await page.selectOption('#joint', 'Pelvis');
      assert.match(await page.innerText('#triad'), /Pelvis triad/);
      assert.match(await page.innerText('#signed'), /Unavailable/);
      await page.locator('#frame').press('ArrowRight');
      await page.locator('#confirmAxes').click();
      assert.match(await page.innerText('#signed'), /Path .*°.*Sway .*mm/);
      await page.selectOption('#targetAxis', '-Z');
      assert.equal(await page.isDisabled('#confirmAxes'), true);
      assert.match(await page.innerText('#signed'), /Unavailable/);
      await page.selectOption('#targetAxis', '+X');
      await page.click('#confirmAxes');
      const raw = '[Units]\nm\n[Data]\nClub|X\tClub|Y\tClub|Z\tClub|Xx\tClub|Xy\tClub|Xz\tClub|Yx\tClub|Yy\tClub|Yz\n0\t0\t0\t1.2\t0\t0\t0\t1\t0';
      await page.setInputFiles('#file', { name: 'test.rw3', mimeType: 'text/plain', buffer: Buffer.from(raw) });
      await page.locator('#frame[max="0"]').waitFor({ timeout: 3000 });
      assert.match(await page.innerText('#signed'), /Unavailable/);
      assert.match(await page.innerText('#triad'), /120\.00.*100\.00.*90\.00°.*outside/i);
      assert.match(await page.innerText('#quality'), /Rate unavailable/i);
      assert.equal(await page.evaluate(() => document.body.scrollWidth), width);
      await page.click('#demo');
      assert.match(await page.innerText('#signed'), /Unavailable/);
      await page.close();
    }
  } finally { await browser.close(); }
});
