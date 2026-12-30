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

test('every element id is unique, so the frame and delivery targets stay separate (#18018, #17919)', () => {
  const ids = [...fs.readFileSync(html, 'utf8').replace(/<script[^]*?<\/script>/g, '').matchAll(/\sid="([^"]+)"/g)].map(([, id]) => id);
  assert.deepEqual(ids.filter((id, i) => ids.indexOf(id) !== i), []);
});

test('backdrop toggle switches modes, persists across reload, and renders at both viewports (#17980)', { skip: playwright() ? false : 'Playwright is not installed' }, async () => {
  const browser = await playwright().chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  try {
    const context = await browser.newContext({ offline: true, viewport: { width: 1280, height: 800 } });
    const page = await context.newPage();
    const problems = [];
    page.on('pageerror', (error) => problems.push(String(error)));
    await page.goto(pathToFileURL(html).href);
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
      await page.keyboard.press('H');
      assert.equal(await toggle.getAttribute('aria-expanded'), 'true', 'Caps Lock does not matter');
      const controlled = (await toggle.getAttribute('aria-controls')).split(' ');
      assert.deepEqual(await page.evaluate((ids) => ids.map((id) => document.getElementById(id)?.contains(document.getElementById('toggle'))), controlled), controlled.map(() => false), 'the switch controls panels, not itself');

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
      await page.locator('#play').click(); await page.waitForTimeout(500); await page.locator('#play').click();
      const reached = Number(await frame.inputValue());
      assert.ok(reached >= 1 && reached <= 40, `0.1x reached frame ${reached} in about 0.5 s`);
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
  const browser = await playwright().chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  try {
    const page = await (await browser.newContext({ offline: true, viewport: { width: 1280, height: 800 } })).newPage();
    await page.goto(pathToFileURL(html).href);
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
  const browser = await playwright().chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  try {
    const page = await (await browser.newContext({ offline: true, viewport: { width: 1280, height: 800 } })).newPage();
    await page.goto(pathToFileURL(html).href);
    await page.locator('#file').setInputFiles({ name: 'gap.rw3', mimeType: 'text/plain', buffer: Buffer.from(lines.join('\n')) });
    await page.waitForFunction(() => document.getElementById('summary').textContent.startsWith('Local file'), null, { timeout: 2000 });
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
    const panel = await page.locator('#delivery').boundingBox();
    const scene = await page.locator('#scene').boundingBox();
    assert.ok(panel.y + panel.height <= scene.y && scene.height >= 260, 'calibration must leave the swing visible');
    const bar = await page.locator('#bar').boundingBox();
    assert.ok(scene.y + scene.height <= bar.y + 1, 'the playback bar must not cover the swing either');
    assert.equal(await page.evaluate(() => document.body.scrollWidth), 390);
    const opened = () => page.locator('#views details[open]').evaluateAll((panels) => panels.map(({ id }) => id));
    await page.locator('#metrics summary').click();
    await page.waitForFunction(() => !document.getElementById('delivery').open, null, { timeout: 2000 });
    await page.locator('#delivery summary').click();
    await page.waitForFunction(() => !document.getElementById('metrics').open, null, { timeout: 2000 });
    assert.deepEqual(await opened(), ['delivery'], 'a phone has room for one panel');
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

test('coaching pins, frame notes and untrusted session text stay local', { skip: !playwright(), timeout: 18000 }, async () => {
  const browser = await playwright().chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  try {
    const page = await browser.newPage({ offline: true });
    page.setDefaultTimeout(3000);
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.goto(pathToFileURL(html).href);
    await page.click('#coach summary');
    const label = '<img src=x onerror=alert(1)>';
    await page.fill('#coachText', label);
    await page.click('#addCoach');
    assert.equal(await page.locator('#coachList input[type=text]').inputValue(), label);
    await page.selectOption('#coachKind', 'note');
    await page.fill('#coachText', 'Keep the left wrist flat');
    await page.click('#addCoach');
    const cues = page.locator('#coachCues');
    assert.equal(await cues.innerText(), label + '\nKeep the left wrist flat');
    await page.locator('#coachList section').last().getByText('Frame only').click();
    await page.click('#gap');
    assert.equal(await cues.innerText(), 'Keep the left wrist flat');
    await page.locator('#coachList section').first().getByText('F0 · pin').click();
    assert.equal(await page.locator('#frame').inputValue(), '0');
    assert.equal(await page.locator('#readCoach').isVisible(), false);
    const pending = page.waitForEvent('download');
    await page.click('#saveCoach');
    const bundle = fs.readFileSync(await (await pending).path());
    await page.click('#clearCoach');
    assert.equal(await page.locator('#coachList input[type=text]').count(), 0);
    const upload = buffer => page.setInputFiles('#readCoach', { name: 'notes.json', mimeType: 'application/json', buffer });
    await upload(bundle);
    await page.locator('#coachList input[type=text]').nth(1).waitFor();
    await upload(Buffer.from('{'));
    await page.waitForFunction(() => document.getElementById('coachError').textContent);
    assert.equal(await page.locator('#coachList input[type=text]').first().inputValue(), label);
    assert.equal(await page.locator('img').count(), 0);
    await page.selectOption('#coachKind', 'plane');
    await page.selectOption('#coachStart', 'custom');
    await page.fill('#coachPoint', '1 0 0');
    await page.selectOption('#coachNormal', 'custom');
    await page.fill('#coachXYZ', '0 0 0');
    await page.click('#addCoach');
    assert.equal(await page.locator('#coachList section').count(), 2);
    await page.fill('#coachXYZ', '0 1 1');
    await page.click('#addCoach');
    assert.equal(await page.locator('#coachList section').count(), 3);
    await page.click('#demo');
    assert.equal(await page.locator('#coachList input[type=text]').count(), 0);
    const open = async (x, name = 'swing.rw3') => {
      const data = '[Units]\nm\n[Data]\nClub|X\tClub|Y\tClub|Z\n0\t0\t0\n' + x + '\t0\t0';
      await page.setInputFiles('#file', { name, mimeType: 'text/plain', buffer: Buffer.from(data) });
      await page.locator('#frame[max="1"]').waitFor();
      await page.locator('#coachList section').waitFor({ state: 'detached' });
    };
    await open(1);
    await page.selectOption('#coachKind', 'note');
    await page.fill('#coachText', 'First swing');
    await page.click('#addCoach');
    const saved = page.waitForEvent('download');
    await page.click('#saveCoach');
    const notes = fs.readFileSync(await (await saved).path());
    await open(2);
    await page.fill('#coachText', 'Second swing');
    await page.click('#addCoach');
    await upload(notes);
    await page.waitForFunction(() => document.getElementById('coachError').textContent || document.getElementById('coachCues').textContent === 'First swing');
    assert.equal(await cues.innerText(), 'Second swing', 'a different capture with the same name and frame count must keep its notes');
    await open(1, 'renamed.rw3');
    await upload(notes);
    await page.locator('#coachList section').waitFor();
    assert.equal(await cues.innerText(), 'First swing');
    await page.click('#confirm');
    assert.equal(await cues.innerText(), 'First swing', 'confirming unchanged axes must preserve coaching');
    await page.selectOption('#target', { index: (await page.locator('#target').evaluate(el => el.selectedIndex) + 1) % 4 });
    await upload(notes);
    await page.waitForFunction(() => document.getElementById('coachError').textContent || document.getElementById('coachCues').textContent);
    assert.equal(await cues.innerText(), '', 'cannot apply guides from other axes');
    await page.click('#delivery summary');
    await page.setViewportSize({ width: 390, height: 844 });
    await page.locator('#coach summary').waitFor();
    await page.waitForFunction(() => document.querySelector('#scene').getBoundingClientRect().top >= document.querySelector('#coach').getBoundingClientRect().bottom);
    assert.ok((await page.locator('#scene').boundingBox()).height >= 200);
    await page.click('#forward');
    assert.equal(await page.locator('#frame').inputValue(), '1');
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
});
