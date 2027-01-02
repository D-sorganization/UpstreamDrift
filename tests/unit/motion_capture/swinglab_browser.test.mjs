import { openAnalysisControls, readyViewer, resolveSwingLabHtml, settleViewer } from './swinglab_browser_controls.mjs';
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
import { generateDemoRW3 } from '../../../src/motion_capture/rw3_viewer/core.mjs';
import { contrastRatio, contrasts } from './swinglab_contrast.mjs';

const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'swinglab-'));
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
async function openScopedBrowser() {
  const browser = await getBrowser();
  const opened = [];
  return {
    newContext: async (options) => { const c = await browser.newContext(options); opened.push(c); return c; },
    newPage: async (options) => { const c = await browser.newContext(options); opened.push(c); return c.newPage(); },
    close: async () => { await Promise.all(opened.map((c) => c.close())); },
  };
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

test('every element id is unique, so the frame and delivery targets stay separate (#18018, #17919)', () => {
  const ids = [...fs.readFileSync(html, 'utf8').replace(/<script[^]*?<\/script>/g, '').matchAll(/\sid="([^"]+)"/g)].map(([, id]) => id);
  assert.deepEqual(ids.filter((id, i) => ids.indexOf(id) !== i), []);
});

test('backdrop toggle switches modes, persists across reload, and renders at both viewports (#17980)', { skip: playwright() ? false : 'Playwright is not installed' }, async () => {
  const browser = await openScopedBrowser();
  try {
    const context = await browser.newContext({ offline: true, viewport: { width: 1280, height: 800 } });
    const page = await context.newPage();
    const problems = [];
    page.on('pageerror', (error) => problems.push(String(error)));
    await page.goto(pathToFileURL(html).href);
    await readyViewer(page);
    await openAnalysisControls(page);
    await page.locator('#metrics summary').click();
    const shots = {};
    for (const mode of ['studio-dark', 'studio-light', 'parkland']) {
      await page.locator('#backdrop').selectOption(mode);
      assert.equal(await page.locator('body').getAttribute('data-backdrop'), mode);
      assert.equal(await page.locator('#backdrop').inputValue(), mode);
      assert.equal(await page.evaluate(() => localStorage.getItem('swinglab.backdrop.v1')), mode);
      shots[mode] = await page.locator('#scene').screenshot();
      assert.ok(shots[mode].length > 1000, `${mode} renders a non-blank scene`);
      const labels = await page.locator('#measurements strong, #measurements small').evaluateAll(nodes =>
        nodes.map(node => [node.textContent, getComputedStyle(node).color, getComputedStyle(node.closest('details')).backgroundColor]));
      assert.equal(labels.length, 14);
      for (const [label, color, panel] of labels) {
        const ratio = contrastRatio(color, panel, panel);
        assert.ok(ratio >= 4.5, `${mode} ${label} contrast ${ratio.toFixed(2)}:1`);
      }
      const axialColors = await page.evaluate(() => {
        const panel = getComputedStyle(document.querySelector('#rotation')).backgroundColor;
        return ['#rotation label', '#rotation summary', '#readings strong', '#angle', '#axial', '#peaks', '#address', '#axialLead'].map((selector) => {
          const { color, backgroundColor } = getComputedStyle(document.querySelector(selector));
          return [selector, color, backgroundColor, panel];
        });
      });
      for (const [selector, ...colors] of axialColors) {
        const ratio = contrastRatio(...colors);
        assert.ok(ratio >= 4.5, `${mode} ${selector} contrast ${ratio.toFixed(2)}:1`);
      }
      const swatches = await page.locator('.swatch:visible').evaluateAll((all) => all.map((swatch) => swatch.style.background));
      assert.deepEqual(swatches, mode === 'studio-dark' ? ['rgb(128, 255, 128)', 'rgb(188, 217, 245)', 'rgb(210, 77, 255)'] : ['rgb(51, 0, 255)', 'rgb(204, 17, 0)', 'rgb(136, 51, 204)'], `${mode} trace colors`);
      if (mode === 'studio-light') {
        for (const [target, ratio] of await contrasts(page)) assert.ok(ratio >= 4.5, `${mode} ${target} contrast ${ratio.toFixed(2)}:1`);
      }
    }
    assert.ok(!shots['studio-dark'].equals(shots['studio-light']) && !shots['studio-light'].equals(shots['parkland']), 'each mode renders differently');
    await page.reload();
    await readyViewer(page);
    assert.equal(await page.locator('#backdrop').inputValue(), 'parkland', 'persisted mode is restored on reload');
    const phone = await (await browser.newContext({ offline: true, viewport: { width: 390, height: 844 } })).newPage();
    phone.on('pageerror', (error) => problems.push(String(error)));
    await phone.goto(pathToFileURL(html).href);
    await readyViewer(phone);
    await phone.locator('#toggle').click();
    await phone.locator('#sides').check();
    await phone.locator('#backdrop').selectOption('parkland');
    assert.ok(await phone.locator('#sides').isChecked(), 'switching scenes preserves tint');
    // The system font decides the text width, so also measure a wide one.
    for (const font of ['', '"DejaVu Sans", Verdana']) {
      const height = await phone.evaluate((family) => { document.body.style.fontFamily = family; return document.getElementById('head').offsetHeight; }, font);
      assert.ok(height < 130, `parkland controls occupy ${height}px in ${font || 'the system font'}`);
    }
    assert.ok((await phone.locator('#scene').screenshot()).length > 1000, 'parkland renders at phone size');
    assert.deepEqual(problems, []);
  } finally { await browser.close(); }
});

/** The drawn canvas alone, read in the task that drew it: WebGL clears its buffer afterwards. */
const cameraRaster = async (page) => {
  await settleViewer(page);
  const raster = await page.waitForFunction(() => {
    document.getElementById('frame').dispatchEvent(new Event('input'));
    const canvas = document.getElementById('scene');
    const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
    if (!gl || gl.isContextLost() || !canvas.width || !canvas.height) return false;
    // readPixels completes the submitted GPU draw before the buffer is cleared.
    // Hash the exact RGBA raster, retaining strict equality for camera and reset.
    const pixels = new Uint8Array(canvas.width * canvas.height * 4);
    gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    if (!pixels.some((value, i) => value !== pixels[i % 4]))
      return false; // A resized or recovering GPU buffer is not camera evidence.
    const dimensions = [canvas.width, canvas.height];
    return crypto.subtle.digest('SHA-256', pixels).then(hash =>
      [...dimensions, ...new Uint8Array(hash)].join(':'));
  });
  return raster.jsonValue();
};
/** PNG capture for image-decoding probes below. */
const drawn = async (page) => {
  await settleViewer(page);
  return page.evaluate(() => {
    document.getElementById('frame').dispatchEvent(new Event('input'));
    return document.getElementById('scene').toDataURL();
  });
};
const SKIP = { skip: playwright() ? false : 'Playwright is not installed' };

test('controls: step, speed, keys, cameras, traces and a clear stage', SKIP, async () => {
  const browser = await openScopedBrowser();
  try {
    for (const [width, height] of [[1280, 800], [390, 844]]) {
      const page = await (await browser.newContext({ offline: true, viewport: { width, height } })).newPage();
      const problems = [];
      page.on('pageerror', (error) => problems.push(String(error)));
      await page.goto(pathToFileURL(html).href);
      await readyViewer(page);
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
      await page.keyboard.press('H');
      assert.equal(await toggle.getAttribute('aria-expanded'), 'true', 'Caps Lock does not matter');
      const controlled = (await toggle.getAttribute('aria-controls')).split(' ');
      assert.deepEqual(await page.evaluate((ids) => ids.map((id) => document.getElementById(id)?.contains(document.getElementById('toggle'))), controlled), controlled.map(() => false), 'the switch controls panels, not itself');

      const views = [await cameraRaster(page)];
      for (const name of ['Face-On', 'DTL', 'Overhead', 'Impact']) {
        await page.getByRole('button', { name, exact: true }).click();
        const image = await cameraRaster(page);
        assert.ok(!views.includes(image), `${name} changes the view`);
        views.push(image);
      }
      await page.evaluate(() => document.activeElement.blur());
      await page.keyboard.press('r');
      assert.ok(views[0] === await cameraRaster(page), 'R restores the first view');

      if (!await page.locator('#drawer').getAttribute('open').then((open) => open !== null)) await page.locator('#drawer summary').click();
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
      // Measure the page clock up to the last animation frame; a contended stop-click or frame can arrive late.
      const playback = await page.evaluate(() => new Promise(resolve => {
        const orig = window.requestAnimationFrame.bind(window);
        const start = performance.now();
        let lastTick = start;
        window.requestAnimationFrame = (cb) => orig((now) => { lastTick = now; return cb(now); });
        document.getElementById('play').click();
        setTimeout(() => {
          document.getElementById('play').click();
          window.requestAnimationFrame = orig;
          resolve({ frame: Number(document.getElementById('frame').value), tickMs: lastTick - start });
        }, 500);
      }));
      const expected = Math.min(500, Math.max(0, playback.tickMs)) * 240 * 0.1 / 1000;
      const reached = playback.frame;
      assert.ok(reached >= Math.max(1, Math.floor(expected * 0.85)) && reached <= 40, `0.1x reached frame ${reached} in ${playback.tickMs.toFixed(0)} ms (expected ~${expected.toFixed(1)})`);
      assert.deepEqual(problems, []);
      await page.close();
    }
  } finally { await browser.close(); }
});

/** Lowest drawn pixel of `rgb` in the scene, as a fraction of its height. */
async function lowestPixel(page, rgb) {
  const shot = await drawn(page);
  return page.evaluate(async ([data, [r, g, b]]) => {
    const image = new Image(); image.src = data; await image.decode();
    const canvas = document.createElement('canvas'); canvas.width = image.width; canvas.height = image.height;
    const context = canvas.getContext('2d'); context.drawImage(image, 0, 0);
    const pixels = context.getImageData(0, 0, image.width, image.height).data;
    for (let i = pixels.length - 4; i >= 0; i -= 4) {
      if (Math.abs(pixels[i] - r) + Math.abs(pixels[i + 1] - g) + Math.abs(pixels[i + 2] - b) < 12) return Math.floor(i / 4 / image.width) / image.height;
    }
    return -1;
  }, [shot, rgb]);
}

test('parkland ground never hides a measured club below the lowest body sensor (#18114)', SKIP, async () => {
  const browser = await openScopedBrowser();
  try {
    const page = await (await browser.newContext({ offline: true, viewport: { width: 1280, height: 800 } })).newPage();
    await page.goto(pathToFileURL(html).href);
    await readyViewer(page);
    await page.locator('#toggle').click();
    // The demo starts with the club head below the feet; each mode has its own marker color.
    const dark = await lowestPixel(page, [0xe6, 0xee, 0xf0]);
    await page.locator('#backdrop').selectOption('parkland');
    const parkland = await lowestPixel(page, [0x24, 0x33, 0x3c]);
    assert.ok(dark > 0.8, `the club head is the lowest marker in studio-dark (${dark})`);
    assert.ok(Math.abs(parkland - dark) < 0.01, `lowest marker: parkland ${parkland}, studio-dark ${dark}`);
  } finally { await browser.close(); }
});

test('no floor hides an estimated club path below the lowest body sensor (#17963)', SKIP, async () => {
  const lines = generateDemoRW3().split('\n'), first = lines.findIndex((line) => line.trim() === '[Data]') + 2;
  // Club is the first item; without it five frames of the downswing, below the feet, are interpolated.
  for (let f = 45; f < 50; f++) lines[first + f] = lines[first + f].split('\t').map((cell, i) => (i < 3 ? '' : cell)).join('\t');
  const browser = await openScopedBrowser();
  try {
    const page = await (await browser.newContext({ offline: true, viewport: { width: 1280, height: 800 } })).newPage();
    await page.goto(pathToFileURL(html).href);
    await readyViewer(page);
    await page.locator('#file').setInputFiles({ name: 'gap.rw3', mimeType: 'text/plain', buffer: Buffer.from(lines.join('\n')) });
    await page.waitForFunction(() => document.getElementById('summary').textContent.startsWith('Local file'), null, { timeout: 2000 });
    if (await page.locator('#toggle').textContent() === 'Controls') await page.locator('#toggle').click();
    await page.locator('#frame').evaluate((input) => { input.value = 60; input.dispatchEvent(new Event('input')); });
    // Transparent objects are painted by distance, so the floor can come first only from some directions.
    await page.getByRole('button', { name: 'DTL' }).click();
    // 60% amber over the plain part of each studio.
    for (const [mode, bridge] of [['studio-dark', [159, 116, 32]], ['studio-light', [242, 198, 113]]]) {
      await page.locator('#backdrop').selectOption(mode);
      assert.ok(await lowestPixel(page, bridge) > 0.7, `${mode} shows the interpolated club path below the feet`);
    }
  } finally { await browser.close(); }
});

test('cohort labels stay literal and a failed import preserves the last plot', SKIP, async () => {
  const browser = await openScopedBrowser();
  try {
    const page = await browser.newPage({ offline: true, viewport: { width: 390, height: 844 } });
    await page.goto(pathToFileURL(html).href);
    await readyViewer(page);
    await page.locator('#toggle').click();
    await page.locator('#explore').click({ timeout: 4000 });
    assert.ok((await page.locator('#closeCohort').boundingBox()).width >= 44, 'phone close target');
    await page.keyboard.press('ArrowRight');
    assert.equal(await page.locator('#frame').inputValue(), '0', 'dialog keys must not scrub the swing');
    const label = '<img src=x onerror=alert(1)>';
    const captures = [1, 2, 3].map(x => ({ player: label, group: label, club: 'Iron', source: 'c3d', metrics: { x, y: 2*x } }));
    const upload = content => page.locator('#cohortFile').setInputFiles({ name: 'local.json', mimeType: 'application/json', buffer: Buffer.from(content) });
    await upload(JSON.stringify({ version: 1, captures }));
    await page.locator('#stats').getByText('3', { exact: true }).first().waitFor({ timeout: 3000 });
    await page.locator('#xMetric').selectOption('y');
    assert.equal(await page.locator('#yMetric').inputValue(), 'y');
    const [download] = await Promise.all([page.waitForEvent('download'), page.locator('#saveCohort').click()]);
    assert.deepEqual(JSON.parse(fs.readFileSync(await download.path(), 'utf8')).captures, captures);
    await upload('invalid');
    await page.locator('#cohortError').getByText(/invalid/i).waitFor({ timeout: 3000 });
    assert.match(await page.locator('#cohort[open]').textContent(), /<img src=x/);
    assert.equal(await page.locator('dialog img').count(), 0);
    assert.equal(await page.locator('#cohort[open]').evaluate(el => el.scrollWidth <= el.clientWidth), true);
    await page.keyboard.press('Escape');
    await page.keyboard.press('ArrowRight');
    assert.equal(await page.locator('#frame').inputValue(), '1');
  } finally { await browser.close(); }
});

test('scrub, jump to gaps and hover in an offline page', SKIP, async () => {
  const browser = await openScopedBrowser();
  try {
    const page = await (await browser.newContext({ offline: true, viewport: { width: 1280, height: 800 } })).newPage();
    const problems = [];
    page.on('pageerror', (error) => problems.push(String(error)));
    page.on('console', (message) => message.type() === 'error' && problems.push(message.text()));
    page.on('request', (request) => request.url() !== pathToFileURL(html).href && problems.push(request.url()));
    await page.goto(pathToFileURL(html).href);
    await readyViewer(page);
    await page.locator('#toggle').click();
    const frame = page.locator('#frame'), status = page.locator('#status');
    await page.getByLabel("Tint left and right").check({ timeout: 2500 });
    await page.setViewportSize({ width: 390, height: 844 });
    assert.ok(await page.locator("header").evaluate((el) => el.clientHeight < 130 && el.scrollWidth <= el.clientWidth));
    await page.setViewportSize({ width: 1280, height: 800 });
    assert.equal(await page.locator('#metrics [data-tag=PRIOR_DRIVEN]').count(), 3);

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

    const axial = page.locator('#axial');
    await page.locator('#rotation summary').click();
    assert.match(await axial.textContent(), /Top .*°.*Stretch .*°/);
    await page.locator('#top').fill('190');
    assert.match(await axial.textContent(), /Address < Top < Impact/);
    await page.locator('#top').fill('131');
    assert.match(await axial.textContent(), /Stretch .*°/);
    const derived = await axial.textContent();
    await page.locator('#up').selectOption('+Y');
    assert.equal(await page.locator('#top').inputValue(), '131', 'new axes keep the chosen events');
    assert.equal(await axial.textContent(), derived, 'spine-axis values do not depend on the display axes');
    await page.locator('#up').selectOption('+Z');
    await page.locator('#rotation summary').click();
    await estimatedPixels('128'); // Changing axes rewinds; return to the club gap.

    const rail = await page.locator('#rail').boundingBox();
    await page.mouse.move(rail.x + rail.width * (155.5 / 240), rail.y + 5);
    assert.match(await page.locator('#hover').textContent(), /frame 155 .*dropout, no measurement · frames 150–162/);

    await page.locator('#backdrop').selectOption('studio-light');
    await page.locator('#delivery summary').click({ timeout: 2000 });
    const face = page.locator('#face');
    await face.getByText('Unavailable').waitFor({ timeout: 2000 });
    await page.locator('#deliveryTarget').selectOption('+X');
    await page.locator('#loftInput').fill('12');
    await page.locator('#calibrate').click();
    assert.match(await page.locator('#reference').innerText(), /Club/, 'cannot calibrate in a gap');
    await frame.press('Home');
    await page.locator('#calibrate').click();
    assert.match(await face.innerText(), /^0\.0°\s*Derived$/);
    const readings = await page.evaluate(() => {
      const panel = getComputedStyle(document.querySelector('#delivery')).backgroundColor;
      return ['#face span', '#face small', '#left small', '#lag small', '#delivery dt', '#editReference'].map((selector) => {
        const { color, backgroundColor } = getComputedStyle(document.querySelector(selector));
        return [selector, color, backgroundColor, panel];
      });
    });
    for (const [selector, ...colors] of readings) {
      const ratio = contrastRatio(...colors);
      assert.ok(ratio >= 4.5, `${selector} contrast ${ratio.toFixed(2)}:1`);
    }
    await frame.press('PageUp');
    assert.match(await page.locator('#path').innerText(), /Derived/);
    await page.setViewportSize({ width: 390, height: 844 });
    // The viewer refits the stage after the resize, so wait for that before measuring.
    await page.waitForFunction(() => {
      const [panel, scene, bar] = ['delivery', 'scene', 'bar'].map((id) => document.getElementById(id).getBoundingClientRect());
      return panel.bottom <= scene.top && scene.bottom <= bar.top + 1;
    }, null, { timeout: 2000 });
    const panel = await page.locator('#delivery').boundingBox();
    const scene = await page.locator('#scene').boundingBox();
    assert.ok(panel.y + panel.height <= scene.y && scene.height >= 260, 'calibration must leave the swing visible');
    const bar = await page.locator('#bar').boundingBox();
    assert.ok(scene.y + scene.height <= bar.y + 1, 'the playback bar must not cover the swing either');
    assert.equal(await page.evaluate(() => document.body.scrollWidth), 390);
    const opened = () => page.locator('#views details[open]').evaluateAll((panels) => panels.map(({ id }) => id));
    assert.equal(await page.isVisible('#metrics'), false, 'the open panel takes the whole panel area');
    await page.locator('#delivery summary').click();
    await page.locator('#metrics summary').click();
    assert.deepEqual(await opened(), ['metrics'], 'a phone has room for one panel');
    await page.locator('#metrics summary').click();
    await page.locator('#delivery summary').click();
    await page.locator('#delivery summary').click();
    await page.waitForFunction(() => document.getElementById('stage').clientHeight === 844, null, { timeout: 2000 });
    await page.locator('#delivery summary').click();
    await page.locator('#editReference').click({ timeout: 2000 });
    const phone = page.viewportSize();
    await page.setViewportSize({ width: 1280, height: 800 });
    if (!(await page.locator('#up').isVisible())) await page.locator('#toggle').click();
    await page.locator('#up').selectOption('+Y');
    await page.locator('#deliveryTarget').selectOption('+X');
    await page.locator('#loftInput').fill('12');
    await page.locator('#calibrate').click();
    assert.match(await page.locator('#reference').innerText(), /\+Z/, 'delivery math needs a +Z-up capture');
    assert.match(await face.innerText(), /Unavailable/);
    await page.locator('#up').selectOption('+Z');
    await page.setViewportSize(phone);
    await page.locator('#deliveryTarget').selectOption('-Y');
    assert.match(await face.innerText(), /Unavailable/);
    await page.locator('#calibrate').click();
    await page.locator('#file').setInputFiles({ name: '<img src=x>.rw3', mimeType: 'text/plain', buffer: Buffer.from('[Units]\ncms\n[Data]\n<b>A</b>|X\t<b>A</b>|Y\t<b>A</b>|Z\n1\t2\t3\n\t\t\n4\t5\t6\n') });
    await page.waitForFunction(() => document.getElementById('frame').max === '2');
    assert.equal(await page.locator('#top').inputValue(), '');
    assert.match(await axial.textContent(), /Set .*frames/);
    assert.match(await face.innerText(), /Unavailable/);
    assert.equal(await page.locator('#deliveryTarget').inputValue(), '');
    assert.match(await status.textContent(), /^<b>A<\/b> · frame 0 · no clock/);
    assert.equal(await page.locator('b, img').count(), 0);
    assert.equal(await page.locator('#metrics [data-tag=UNOBSERVABLE]').count(), 7);
    assert.doesNotMatch(await page.locator('#metrics').textContent(), /PRIOR_DRIVEN|CONSTRAINED|°/);

    await page.locator('#file').setInputFiles({ name: 'bad.rw3', mimeType: 'text/plain', buffer: Buffer.from('nothing') });
    await page.waitForFunction(() => document.getElementById('error').textContent.startsWith('Cannot open'));
    assert.equal(await frame.getAttribute('max'), '2', 'a failed import keeps the previous capture');
    assert.deepEqual(problems, []);
  } finally { await browser.close(); }
});

test('offline comparison keeps labels readable and treats metric names as text', { skip: !playwright() }, async () => {
  const browser = await openScopedBrowser();
  try {
    const page = await browser.newPage({ offline: true });
    await page.goto(pathToFileURL(html).href);
    await readyViewer(page);
    await page.locator('#toggle').click();
    assert.equal(await page.locator('#profile').count(), 1);
    const metric = '<img src=x>', curve = { count: Array(91).fill(2), mean: Array(91).fill(1), sd: Array(91).fill(2), noise: 0 };
    const profile = { trials: 2, metrics: { [metric]: curve }, hotspots: [{ metric, pin: 1, sd: 2, range: 3, cv: null }] };
    for (const mode of ['studio-dark', 'studio-light', 'parkland']) {
      await page.locator('#backdrop').selectOption(mode);
      await page.locator('#profile').setInputFiles({ name: 'trial.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(profile)) });
      await page.locator('dialog[open]').waitFor();
      assert.match(await page.locator('#comparison[open]').textContent(), /<img src=x>/);
      assert.equal(await page.locator('dialog img').count(), 0);
      const colors = await page.locator('#comparison[open]').evaluate(dialog => {
        const background = getComputedStyle(dialog).backgroundColor;
        return ['h2', 'small', '#reading', '#estimate', 'li'].map(selector =>
          [selector, getComputedStyle(dialog.querySelector(selector)).color, background]);
      });
      for (const [selector, color, background] of colors) {
        const ratio = contrastRatio(color, background, background);
        assert.ok(ratio >= 4.5, `${mode} ${selector} contrast ${ratio.toFixed(2)}:1`);
      }
      await page.locator('#closeProfile').click();
    }
  } finally { await browser.close(); }
});

/** A narrow window gives the open inspector its own space, and gives it back on close. */
async function assertSwingClearOfInspector(page) {
  const [panel, scene, tools] = await Promise.all(['#inspector', '#scene', '#tools'].map((target) => page.locator(target).boundingBox()));
  assert.ok(panel.y + panel.height <= scene.y + 1 && scene.height >= 200, `the open inspector must leave the swing visible (${scene.height})`);
  assert.ok(scene.y + scene.height <= tools.y + 1, 'the controls must not cover the swing');
  const spacing = await page.evaluate(() => [
    getComputedStyle(document.querySelector('#inspector summary')).paddingTop,
    getComputedStyle(document.querySelector('#checks p')).marginTop,
  ]);
  assert.deepEqual(spacing, ['10px', '1px'], 'the narrow-window spacing rules must win the cascade');
  // The controls can change height while the panel area does not, when the header gives up the same amount.
  await page.evaluate(() => {
    for (const [id, delta] of [['head', -24], ['tools', 24]]) {
      const box = document.getElementById(id);
      box.style.height = `${box.getBoundingClientRect().height + delta}px`;
    }
  });
  await page.waitForFunction(() => document.getElementById('scene').getBoundingClientRect().bottom <= document.getElementById('tools').getBoundingClientRect().top + 1, null, { timeout: 2000 });
  await page.evaluate(() => { for (const id of ['head', 'tools']) document.getElementById(id).style.height = ''; });
  await page.locator('#inspector summary').click();
  await page.waitForFunction(() => document.getElementById('stage').clientHeight === 844, null, { timeout: 2000 });
}

test('validation follows selection and resets target confirmation on each import', { skip: !playwright() }, async () => {
  const browser = await openScopedBrowser();
  try {
    for (const width of [1280, 390]) {
      const page = await browser.newPage({ offline: true, viewport: { width, height: 844 } });
      const problems = [];
      page.on('pageerror', (error) => problems.push(String(error)));
      await page.goto(pathToFileURL(html).href);
      await readyViewer(page);
      // A narrow window starts with the controls hidden.
      if (await page.locator('#toggle').textContent() === 'Controls') await page.click('#toggle');
      assert.equal(await page.locator('#inspector').count(), 1);
      await page.locator('#inspector summary').click();
      assert.match(await page.innerText('#quality'), /240 Hz.*cms.*20\/2880/);
      await page.selectOption('#joint', 'Pelvis');
      assert.match(await page.innerText('#triad'), /Pelvis triad/);
      assert.match(await page.innerText('#signed'), /Unavailable/);
      await page.locator('#frame').press('ArrowRight');
      await page.locator('#confirmAxes').click();
      assert.match(await page.innerText('#signed'), /Path .*°.*Sway .*mm/);
      // The system font decides the text width, so also measure a wide one.
      for (const font of ['', '"DejaVu Sans", Verdana']) {
        await page.evaluate((family) => { document.body.style.fontFamily = family; }, font);
        const [box, line] = await Promise.all(['#inspector', '#signed'].map((target) => page.locator(target).boundingBox()));
        assert.ok(line.y + line.height <= box.y + box.height, `the signed readings must not be clipped at ${width}px in ${font || 'the system font'} (${line.y + line.height} > ${box.y + box.height})`);
        const targets = await page.locator('#checks :is(select, button)').evaluateAll((controls) => controls.map((control) => control.offsetHeight));
        assert.ok(targets.length === 3 && targets.every((height) => height >= 44), `the axis controls must stay easy to tap (${targets})`);
      }
      await page.evaluate(() => { document.body.style.fontFamily = ''; });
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
      if (width < 720) await assertSwingClearOfInspector(page);
      if (width === 390) {
        // The merged panels share the one-panel rule of a narrow window.
        for (const [id, other] of [['metrics', 'inspector'], ['inspector', 'metrics'], ['events', 'inspector'], ['inspector', 'events']]) {
          await page.evaluate((panel) => { document.getElementById(panel).open = true; }, id);
          await page.waitForFunction((panel) => !document.getElementById(panel).open, other, { timeout: 2000 });
        }
        for (const id of ['#metrics', '#events']) assert.equal(await page.isVisible(id), false, 'the inspector takes the panel area');
      }
      assert.deepEqual(problems, []);
      await page.close();
    }
  } finally { await browser.close(); }
});

/** Every closed panel title is whole, above the tools, and on top at its own centre, without scrolling. */
async function assertClosedPanelsTappable(page, font) {
  await page.evaluate((family) => { document.body.style.fontFamily = family; }, font);
  const panels = await page.locator('#views > details').evaluateAll((all) => all.map((panel) => {
    const title = panel.querySelector('summary');
    const box = title.getBoundingClientRect();
    return {
      id: panel.id, content: panel.scrollHeight, shown: panel.clientHeight, bottom: box.bottom,
      tools: document.getElementById('tools').getBoundingClientRect().top,
      onTop: title.contains(document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2)),
    };
  }));
  assert.equal(panels.length, 7);
  for (const { id, content, shown, bottom, tools, onTop } of panels) {
    const at = `closed #${id} in ${font || 'the system font'}`;
    assert.ok(onTop, `${at} is covered at its centre`);
    assert.ok(bottom <= tools, `${at} runs under the tools (${bottom} > ${tools})`);
    assert.ok(content <= shown, `${at} clips its title (${content} > ${shown})`);
  }
}

/** Text too wide for the column overflows the panel list, which then scrolls each title into reach. */
async function assertOversizedTitlesScrollIntoReach(page) {
  await page.evaluate(() => { document.body.style.letterSpacing = '6px'; });
  for (const title of await page.locator('#views > details > summary').all()) {
    await title.scrollIntoViewIfNeeded();
    const onTop = await title.evaluate((node) => {
      const box = node.getBoundingClientRect();
      return node.contains(document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2));
    });
    assert.ok(onTop, `oversized "${await title.textContent()}" cannot be scrolled into reach`);
  }
  assert.ok(await page.locator('#views').evaluate((list) => list.scrollHeight > list.clientHeight), 'the stress text must overflow the list');
  await page.evaluate(() => { document.body.style.letterSpacing = ''; document.getElementById('views').scrollTop = 0; });
}

test('a phone panel shows all of its readings above a visible swing (#17918)', SKIP, async () => {
  const browser = await openScopedBrowser();
  try {
    const page = await browser.newPage({ offline: true, viewport: { width: 390, height: 844 } });
    await page.goto(pathToFileURL(html).href);
    await readyViewer(page);
    // A narrow window starts with the controls hidden.
    if (await page.locator('#toggle').textContent() === 'Controls') await page.click('#toggle');
    // The system font decides the text width, so also measure a wide one.
    const fonts = ['', '"DejaVu Sans", Verdana'];
    for (const font of fonts) await assertClosedPanelsTappable(page, font);
    await assertOversizedTitlesScrollIntoReach(page);
    await page.evaluate(() => { document.body.style.fontFamily = ''; });
    for (const id of ['rotation', 'delivery', 'events']) {
      await page.locator(`#${id} summary`).click();
      if (id === 'delivery') {
        await page.locator('#deliveryTarget').selectOption('+X');
        await page.locator('#loftInput').fill('12');
        await page.locator('#calibrate').click();
      }
      for (const font of fonts) {
        await page.evaluate((family) => { document.body.style.fontFamily = family; }, font);
        await page.waitForFunction((panel) => document.getElementById(panel).getBoundingClientRect().bottom <= document.getElementById('scene').getBoundingClientRect().top + 1, id, { timeout: 2000 });
        const size = await page.locator(`#${id}`).evaluate((panel) => ({
          content: panel.scrollHeight, shown: panel.clientHeight, bottom: panel.getBoundingClientRect().bottom,
          peaks: document.getElementById('peaks').getBoundingClientRect().bottom,
          scene: document.getElementById('scene').getBoundingClientRect().height,
        }));
        const at = `#${id} in ${font || 'the system font'}`;
        assert.ok(size.content <= size.shown, `${at} is clipped (${size.content} > ${size.shown})`);
        if (id === 'rotation') assert.ok(size.peaks <= size.bottom, `${at} clips the peaks (${size.peaks} > ${size.bottom})`);
        assert.ok(size.scene >= 260, `${at} leaves ${size.scene}px for the swing`);
      }
      await page.locator(`#${id} summary`).click();
    }
  } finally { await browser.close(); }
});

test('the analytics bundle uses the 55-coordinate fit for main and reference', () => {
  const page = fs.readFileSync(html, 'utf8');
  assert.ok(page.includes('body_skin_shirt') && page.includes('fitFrame('));
  assert.ok(page.includes('id="fitStatus"') && page.includes('id="armClock"'));
  assert.ok(!page.includes('function headHeight('));
});

test('native grip reset leaves saved settings intact until Save', { skip: !playwright() }, async () => {
  const browser = await openScopedBrowser();
  try {
    const page = await browser.newPage({ offline: true, viewport: { width: 1280, height: 844 } });
    await page.goto(pathToFileURL(html).href);
    await readyViewer(page);
    await page.click('#mix');
    await page.click('#gripPanel summary');
    await page.selectOption('#leadGrip', '15');
    await page.click('#saveGrip');
    await page.click('#resetGrip');
    assert.equal(await page.inputValue('#leadGrip'), '0');
    await page.click('#reloadGrip');
    assert.equal(await page.inputValue('#leadGrip'), '15', 'resetting the view preserves the saved grip');
    await page.click('#resetGrip');
    await page.click('#saveGrip');
    await page.click('#reloadGrip');
    assert.equal(await page.inputValue('#leadGrip'), '0', 'Save explicitly replaces the saved grip');
    assert.match(await page.innerText('#fitStatus'), /Inferred|inferred/);
    assert.ok(await page.isVisible('#fitStatus'), 'fit provenance remains visible with Inspector closed');
  } finally { await browser.close(); }
});

test('computed fit provenance is clear of desktop navigation', { skip: !playwright() }, async () => {
  const browser = await openScopedBrowser();
  try {
    const page = await browser.newPage({ offline: true, viewport: { width: 1280, height: 844 } });
    await page.goto(pathToFileURL(html).href);
    await readyViewer(page);
    await openAnalysisControls(page);
    assert.ok(await page.locator('#poseLegend').evaluate(legend => {
      const box = legend.getBoundingClientRect();
      return legend.contains(document.elementFromPoint(box.left + 8, box.top + box.height / 2));
    }), 'navigation must not cover the computed fit labels or recorded-overlay control');
  } finally { await browser.close(); }
});
