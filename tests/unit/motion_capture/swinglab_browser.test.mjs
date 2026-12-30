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
  const colors = await page.evaluate(() => ['#backdrop', '#joint', '#demo', '#play', '#gap', '#open', '#hover', '#error', '#warning', '#cameras button', '#presets button', 'legend', '#joints label'].map((target) => {
    let surface = document.querySelector(target);
    const { color } = getComputedStyle(surface), background = () => getComputedStyle(surface).backgroundColor;
    while (background() === 'rgba(0, 0, 0, 0)') surface = surface.parentElement;
    return [target, color, background(), getComputedStyle(document.body).backgroundColor];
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
      const swatches = await page.locator('.swatch:visible').evaluateAll((all) => all.map((swatch) => swatch.style.background));
      assert.deepEqual(swatches, mode === 'studio-dark' ? ['rgb(128, 255, 128)', 'rgb(188, 217, 245)', 'rgb(210, 77, 255)'] : ['rgb(51, 0, 255)', 'rgb(204, 17, 0)', 'rgb(136, 51, 204)'], `${mode} trace colors`);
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
    await phone.locator('#toggle').click();
    await phone.locator('#backdrop').selectOption('parkland');
    assert.ok((await phone.locator('#scene').screenshot()).length > 1000, 'parkland renders at phone size');
    assert.deepEqual(problems, []);
  } finally { await browser.close(); }
});

/** The drawn canvas alone, read in the task that drew it: WebGL clears its buffer afterwards. */
const drawn = (page) => page.evaluate(() => {
  document.getElementById('frame').dispatchEvent(new Event('input'));
  return document.getElementById('scene').toDataURL();
});
const SKIP = { skip: playwright() ? false : 'Playwright is not installed' };

test('controls: step, speed, keys, cameras, traces and a clear stage', SKIP, async () => {
  const browser = await playwright().chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  try {
    for (const [width, height] of [[1280, 800], [390, 844]]) {
      const page = await (await browser.newContext({ offline: true, viewport: { width, height } })).newPage();
      const problems = [];
      page.on('pageerror', (error) => problems.push(String(error)));
      await page.goto(pathToFileURL(html).href);
      const frame = page.locator('#frame'), toggle = page.locator('#toggle');
      if (await toggle.textContent() === 'Hide controls') await toggle.click();
      const covered = await page.evaluate(() => [...document.querySelectorAll('#hud > *, #side > *')]
        .filter((e) => e.id !== 'side').reduce((sum, e) => { const b = e.getBoundingClientRect(); return sum + b.width * b.height; }, 0) / (innerWidth * innerHeight));
      assert.ok(covered > 0 && covered < 0.15, `collapsed controls cover ${(100 * covered).toFixed(1)}%`);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));

      await page.locator('#forward').click(); await page.locator('#forward').click(); await page.locator('#back').click();
      assert.equal(await frame.inputValue(), '1');
      await page.locator('#scene').click({ position: { x: 5, y: 200 } });
      await page.evaluate(() => document.activeElement.blur());
      await page.keyboard.press('ArrowRight');
      assert.equal(await frame.inputValue(), '2');
      await page.keyboard.press('h');
      assert.equal(await toggle.getAttribute('aria-expanded'), 'true');

      const views = [await drawn(page)];
      for (const name of ['Face-On', 'DTL', 'Overhead', 'Impact']) {
        await page.getByRole('button', { name, exact: true }).click();
        const image = await drawn(page);
        assert.ok(!views.includes(image), `${name} changes the view`);
        views.push(image);
      }
      await page.evaluate(() => document.activeElement.blur());
      await page.keyboard.press('r');
      assert.ok(views[0] === await drawn(page), 'R restores the first view');

      if (!await page.locator('#drawer').getAttribute('open').then((open) => open !== null)) await page.locator('summary').click();
      const active = () => page.locator('#joints input:checked').evaluateAll((boxes) => boxes.map((box) => box.value));
      assert.deepEqual(await active(), ['Club', 'LHand', 'RHand']);
      await page.getByRole('button', { name: 'Lower Body' }).click();
      assert.deepEqual(await active(), ['Pelvis', 'LShin', 'LFoot', 'RShin', 'RFoot']);
      await page.getByRole('checkbox', { name: 'Head', exact: true }).check();
      assert.equal(await page.locator('#warning').textContent(), '');
      await page.getByRole('checkbox', { name: 'Club', exact: true }).check();
      assert.match(await page.locator('#warning').textContent(), /^7 traces/);
      await page.getByRole('button', { name: 'Clear' }).click();
      assert.deepEqual(await active(), []);

      assert.deepEqual(await page.locator('#rate option').evaluateAll((o) => o.map((e) => e.value)), ['0.1', '0.25', '0.5', '1']);
      await page.locator('#rate').selectOption('0.1');
      await frame.evaluate((input) => { input.value = 0; input.dispatchEvent(new Event('input')); });
      await page.locator('#play').click(); await page.waitForTimeout(500); await page.locator('#play').click();
      const reached = Number(await frame.inputValue());
      assert.ok(reached >= 1 && reached <= 40, `0.1x reached frame ${reached} in about 0.5 s`);
      assert.deepEqual(problems, []);
      await page.close();
    }
  } finally { await browser.close(); }
});

test('scrub, jump to gaps and hover in an offline page', SKIP, async () => {
  const browser = await playwright().chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  try {
    const page = await (await browser.newContext({ offline: true, viewport: { width: 1280, height: 800 } })).newPage();
    const problems = [];
    page.on('pageerror', (error) => problems.push(String(error)));
    page.on('console', (message) => message.type() === 'error' && problems.push(message.text()));
    page.on('request', (request) => request.url() !== pathToFileURL(html).href && problems.push(request.url()));
    await page.goto(pathToFileURL(html).href);
    const frame = page.locator('#frame'), status = page.locator('#status');

    assert.equal(await page.locator('#rail').getAttribute('aria-label'), 'Frame status: 2 interpolated gaps, 1 dropout');
    for (const start of ['60', '126', '150', '60']) {
      await page.locator('#gap').click();
      assert.equal(await frame.inputValue(), start);
    }
    assert.match(await status.textContent(), /^LHand · frame 60 · .*interpolated, not measured · .* m · frames 60–62 \(3\) · confidence 0\.83$/, 'the joint with the gap is named');
    await page.locator('#joint').selectOption('Club');
    await page.locator('#gap').click();
    assert.match(await status.textContent(), /^Club · frame 126 · .*interpolated, not measured · .* m · frames 126–129 \(4\) · confidence 0\.83$/);

    const estimatedPixels = (at) => page.evaluate((value) => {
      const input = document.getElementById('frame'), source = document.getElementById('scene');
      input.value = value; input.dispatchEvent(new Event('input'));
      const copy = Object.assign(document.createElement('canvas'), { width: source.width, height: source.height }), ctx = copy.getContext('2d');
      ctx.drawImage(source, 0, 0);
      const { data } = ctx.getImageData(0, 0, copy.width, copy.height);
      let count = 0;
      for (let i = 0; i < data.length; i += 4) if (data[i] > 240 && Math.abs(data[i + 1] - 176) < 12 && data[i + 2] < 60) count++;
      return count;
    }, at);
    assert.equal(await estimatedPixels('120'), 0, 'measured joints are not amber');
    for (const mode of ['studio-light', 'parkland', 'studio-dark']) {
      await page.locator('#backdrop').selectOption(mode);
      assert.ok(await estimatedPixels('128') > 20, `the interpolated club joint is amber on ${mode}`);
    }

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
