import { openAnalysisControls, readyViewer, resolveSwingLabHtml } from './swinglab_browser_controls.mjs';
/** Event pins and the ghost overlay in Chromium, apart so each suite fits its runner timeout (#17916). */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { pathToFileURL } from 'node:url';

import { buildSwingLabHtml } from '../../../src/motion_capture/swinglab_viewer/build.mjs';
import { generateDemoRW3 } from '../../../src/motion_capture/rw3_viewer/core.mjs';
import { contrasts } from './swinglab_contrast.mjs';

const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'swinglab-pins-'));
const html = resolveSwingLabHtml(buildSwingLabHtml, { outputPath: 'viewer.html', baseDir: directory });
test.after(() => fs.rmSync(directory, { recursive: true }));

function playwright() {
  try { return createRequire(import.meta.url)('playwright'); } catch { return null; }
}

/** Ghost-pink pixels and their bounds, read in the task that drew them: WebGL clears its buffer afterwards. */
const ghostPixels = (page) => page.evaluate(() => {
  document.getElementById('frame').dispatchEvent(new Event('input'));
  const source = document.getElementById('scene');
  const copy = Object.assign(document.createElement('canvas'), { width: source.width, height: source.height }), ctx = copy.getContext('2d');
  ctx.drawImage(source, 0, 0);
  const { data } = ctx.getImageData(0, 0, copy.width, copy.height);
  let count = 0, left = copy.width, right = 0, top = copy.height, bottom = 0;
  for (let i = 0; i < data.length; i += 4) {
    if (!(data[i] > 150 && data[i] - data[i + 1] > 40 && data[i + 2] - data[i + 1] > 20)) continue;
    const x = (i / 4) % copy.width, y = Math.floor(i / 4 / copy.width);
    count++; left = Math.min(left, x); right = Math.max(right, x); top = Math.min(top, y); bottom = Math.max(bottom, y);
  }
  // Compare the same pixel density as the original 1280x800 full-window canvas.
  // The canonical page deliberately reserves the header and transport around its stage.
  return { count, normalizedCount: count * 1280 * 800 / (copy.width * copy.height), bounds: [left, right, top, bottom] };
});

test('edit Top on both native clocks, reset and clear the ghost on reload', { skip: !playwright() }, async () => {
  const browser = await playwright().chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  try {
    const page = await browser.newPage({ offline: true, viewport: { width: 390, height: 844 } });
    page.setDefaultTimeout(4000);
    await page.goto(pathToFileURL(html).href);
    await readyViewer(page);
    await openAnalysisControls(page);
    await page.locator('#events summary').click();
    const rows = Array.from({ length: 101 }, (_, i) => i + '\t0\t1').join('\n');
    const text = '[Units]\ncm\n[Sample Rate]\n100\n[Data]\nClub|X\tClub|Y\tClub|Z\n' + rows;
    await page.locator('#ghostFile').setInputFiles({ name: '<img>.rw3', mimeType: 'text/plain', buffer: Buffer.from(text) });
    await page.locator('#ghostPin').waitFor();
    await page.locator('#primaryPin').fill('120');
    await page.locator('#ghostPin').fill('40');
    assert.equal(await page.locator('#frame').inputValue(), '120');
    assert.equal(await page.locator('#time').textContent(), '0.5000 s');
    assert.match(await page.locator('#ghostTime').textContent(), /40 · 0.4000 s/);
    assert.match(await page.locator('#primaryLabel').textContent(), /Edited/);
    const labels = ['#events summary', '#primaryLabel', '#ghostLabel', '#ghostTime'];
    for (const mode of ['studio-light', 'parkland', 'studio-dark']) {
      await page.locator('#backdrop').selectOption(mode);
      assert.match(await page.locator('#ghostTime').textContent(), /40 · 0.4000 s/);
      for (const [target, ratio] of await contrasts(page, labels)) {
        assert.ok(ratio >= 4.5, `${mode} ${target} contrast ${ratio.toFixed(2)}:1`);
      }
    }
    assert.equal(await page.locator('img').count(), 0);
    assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
    const box = (id) => page.locator(id).boundingBox();
    const [panel, scene, bar] = [await box('#events'), await box('#scene'), await box('#bar')];
    assert.ok(panel.y + panel.height <= scene.y && scene.height >= 260, `pins must leave the swing visible (${scene.height})`);
    assert.ok(scene.y + scene.height <= bar.y + 1, 'the playback bar must not cover the swing');
    const opened = () => page.locator('#views details[open]').evaluateAll((panels) => panels.map(({ id }) => id));
    for (const id of ['metrics', 'delivery']) {
      // The open panel hides the others on a phone, so close it before choosing the next.
      await page.locator('#views details[open] > summary').click();
      await page.locator(`#${id} summary`).click();
      assert.deepEqual(await opened(), [id], 'one side panel at a time');
      await page.waitForFunction((name) => document.getElementById(name).getBoundingClientRect().bottom <= document.getElementById('scene').getBoundingClientRect().top, id);
      assert.ok((await box('#scene')).height >= 260, `${id} must leave the swing visible`);
    }
    await page.locator('#delivery summary').click();
    await page.setViewportSize({ width: 1280, height: 800 });
    await page.waitForFunction(() => {
      const stage = document.getElementById('stage').getBoundingClientRect();
      return stage.top >= document.getElementById('head').getBoundingClientRect().bottom
        && stage.bottom <= document.getElementById('tools').getBoundingClientRect().top + 1
        && stage.height >= 260;
    });
    for (const id of ['delivery', 'metrics', 'events']) {
      await page.locator(`#${id} summary`).click();
      assert.deepEqual(await opened(), [id], 'one side panel at a time on a desktop too');
    }
    const wide = await box('#events');
    assert.ok(wide.width * wide.height < 0.2 * 1280 * 800, 'the open panel leaves the desktop scene clear');
    assert.ok(wide.x + wide.width < 1280 / 3 && wide.y + wide.height <= (await box('#tools')).y + 1, 'the panel keeps to its column');
    await page.setViewportSize({ width: 390, height: 844 });
    await page.locator('#frame').fill('120');
    await page.locator('#ghostFile').setInputFiles({ name: 'bad.rw3', mimeType: 'text/plain', buffer: Buffer.from('bad') });
    await page.waitForFunction(() => document.getElementById('error').textContent.startsWith('Cannot open ghost'));
    assert.equal(await page.locator('#ghostPin').inputValue(), '40', 'failed replacement preserves edited ghost');
    await page.locator('#resetPins').click();
    assert.equal(await page.locator('#primaryPin').inputValue(), '80');
    assert.equal(await page.locator('#ghostPin').inputValue(), '33');
    await page.locator('#eventIndex').selectOption('0');
    await page.locator('#primaryPin').fill('12');
    await page.locator('#frame').fill('11');
    assert.match(await page.locator('#ghostTime').textContent(), /outside/);
    await page.locator('#clearGhost').click();
    assert.equal(await page.locator('#error').textContent(), '', 'removed ghost leaves no stale warning');
    assert.equal(await page.locator('#primaryPin').inputValue(), '12');
    await page.locator('#ghostFile').setInputFiles({ name: 'second.rw3', mimeType: 'text/plain', buffer: Buffer.from(text) });
    await page.locator('#ghostPin').waitFor();
    await page.locator('#demo').click();
    assert.equal(await page.locator('#ghostPin').isVisible(), false);
    assert.equal(await page.locator('#ghostTime').textContent(), '');
  } finally { await browser.close(); }
});

test('the ghost skeleton stays visible through the solid golfer figure', { skip: !playwright() }, async () => {
  const browser = await playwright().chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  try {
    const page = await browser.newPage({ offline: true, viewport: { width: 1280, height: 800 } });
    page.setDefaultTimeout(4000);
    await page.goto(pathToFileURL(html).href);
    await readyViewer(page);
    await openAnalysisControls(page);
    await page.getByRole('button', { name: 'Clear' }).click();
    await page.locator('#events summary').click();
    const pink = async () => (await ghostPixels(page)).normalizedCount;
    assert.equal(await pink(), 0, 'nothing is pink without a ghost');
    // The same recording puts every ghost joint inside the figure.
    await page.locator('#ghostFile').setInputFiles({ name: 'same.rw3', mimeType: 'text/plain', buffer: Buffer.from(generateDemoRW3()) });
    await page.locator('#ghostPin').waitFor();
    for (const mode of ['studio-dark', 'studio-light', 'parkland']) {
      await page.locator('#backdrop').selectOption(mode);
      const drawn = await pink();
      assert.ok(drawn > 1000, `${mode} draws ${drawn} ghost pixels`);
    }
    await page.locator('#clearGhost').click();
    assert.equal(await pink(), 0, 'removing the ghost clears it');
  } finally { await browser.close(); }
});

test('the ghost follows the display axes, and new axes keep the pins and the ghost (#18018)', { skip: !playwright() }, async () => {
  const demo = generateDemoRW3();
  // A cyclic relabelling is a proper rotation: the same swing, recorded Y-up.
  const turned = demo.replace(/\|([XYZ])(?=[\t\r\n])/g, (_, axis) => `|${{ X: 'Z', Y: 'X', Z: 'Y' }[axis]}`);
  assert.notEqual(turned, demo);
  const browser = await playwright().chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  try {
    const page = await browser.newPage({ offline: true, viewport: { width: 1280, height: 800 } });
    page.setDefaultTimeout(4000);
    await page.goto(pathToFileURL(html).href);
    await readyViewer(page);
    await openAnalysisControls(page);
    await page.locator('#events summary').click();
    const seen = [];
    for (const [name, text, up] of [['z.rw3', demo, '+Z'], ['y.rw3', turned, '+Y']]) {
      const file = { name, mimeType: 'text/plain', buffer: Buffer.from(text) };
      await page.locator('#file').setInputFiles(file);
      await page.waitForFunction((axis) => document.getElementById('summary').textContent.startsWith('Local file') && document.getElementById('up').value === axis, up);
      await page.getByRole('button', { name: 'Clear' }).click();
      await page.locator('#ghostFile').setInputFiles(file);
      await page.locator('#ghostPin').waitFor();
      seen.push(await ghostPixels(page));
    }
    assert.ok(seen[0].normalizedCount > 1000);
    seen[0].bounds.forEach((edge, i) => assert.ok(Math.abs(edge - seen[1].bounds[i]) <= 2, `ghost bounds ${seen[0].bounds} and ${seen[1].bounds}`));

    await page.locator('#primaryPin').fill('120');
    await page.locator('#ghostPin').fill('60');
    const kept = async (step) => {
      assert.equal(await page.locator('#primaryPin').inputValue(), '120', `${step} keeps the main pin`);
      assert.equal(await page.locator('#ghostPin').isVisible(), true, `${step} keeps the ghost`);
      assert.equal(await page.locator('#ghostPin').inputValue(), '60', `${step} keeps the ghost pin`);
      await page.getByRole('button', { name: 'Clear' }).click();
      assert.ok((await ghostPixels(page)).count > 300, `${step} still draws the ghost`);
    };
    await page.locator('#confirm').click();
    await kept('Confirm');
    const upright = await ghostPixels(page);
    await page.locator('#up').selectOption('-Y');
    await kept('A new up axis');
    assert.notDeepEqual((await ghostPixels(page)).bounds, upright.bounds, 'the ghost turns with the main recording');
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
    await readyViewer(page);
    await openAnalysisControls(page);
    await page.click('#events summary');
    await page.click('#coach summary');
    assert.equal(await page.locator('#events').evaluate(el => el.open), false, 'coaching must close event pins');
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
    await page.locator('#coach').evaluate(el => { el.scrollTop = el.scrollHeight; });
    assert.ok(await page.locator('#coach summary').evaluate(el => el.getBoundingClientRect().top >= el.parentElement.getBoundingClientRect().top), 'keep the panel toggle accessible');
    await page.selectOption('#coachNormal', 'shaft');
    assert.ok(await page.locator('#coachEnd').isVisible(), 'a shaft plane needs a second point');
    await page.click('#addCoach');
    assert.equal(await page.locator('#coachList section').count(), 4);
    await page.selectOption('#coachKind', 'extension');
    await page.click('#addCoach');
    const planned = page.waitForEvent('download');
    await page.click('#saveCoach');
    const drawn = JSON.parse(fs.readFileSync(await (await planned).path(), 'utf8')).entries.slice(-2);
    assert.deepEqual(drawn.map(e => e.kind), ['plane', 'line']);
    assert.ok(Math.abs(drawn[0].vector[1] * drawn[1].vector[1] + drawn[0].vector[2] * drawn[1].vector[2]) < 1e-9);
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
    await page.click('#coach summary');
    await page.setViewportSize({ width: 390, height: 844 });
    await page.evaluate(() => { document.body.style.fontFamily = '"DejaVu Sans", Verdana'; });
    await page.click('#coach summary');
    await page.fill('#coachText', 'Phone note');
    await page.click('#addCoach');
    assert.equal(await cues.innerText(), 'Phone note');
    await page.waitForFunction(() => document.querySelector('#scene').getBoundingClientRect().top >= document.querySelector('#coach').getBoundingClientRect().bottom);
    assert.ok((await page.locator('#scene').boundingBox()).height >= 200);
    await page.click('#forward');
    assert.equal(await page.locator('#frame').inputValue(), '1');
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
});

test('Confirm enables center overlays only for unambiguous RW3 channels', { skip: !playwright() }, async () => {
  const browser = await playwright().chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  try {
    const page = await browser.newPage({ offline: true });
    await page.goto(pathToFileURL(html).href);
    await readyViewer(page);
    await openAnalysisControls(page);
    const controls = page.locator('#centerPlanes, #centerGround');
    const disabled = () => controls.evaluateAll(buttons => buttons.map(button => button.disabled));
    assert.deepEqual(await disabled(), [true, true]);
    await page.click('#confirm');
    assert.deepEqual(await disabled(), [false, false], 'Confirm enables Address Planes and Ground Projections');

    const duplicate = generateDemoRW3().replace('Club|Yz', 'Club|Yx');
    await page.setInputFiles('#file', { name: 'duplicate.rw3', mimeType: 'text/plain', buffer: Buffer.from(duplicate) });
    await page.waitForFunction(() => document.getElementById('summary').textContent.startsWith('Local file'));
    await page.click('#rotation summary');
    await page.fill('#address', '0');
    await page.click('#confirm');
    assert.deepEqual(await disabled(), [true, true], 'duplicate channels prevent confirmation');
  } finally { await browser.close(); }
});
