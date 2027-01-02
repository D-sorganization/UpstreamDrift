/** Drive the generated, single-file viewer without a network or a native GUI. */
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { buildSwingLabHtml } from '../../../src/motion_capture/swinglab_viewer/build.mjs';
import { openAnalysisControls } from './swinglab_browser_controls.mjs';

let chromium;
try { ({ chromium } = createRequire(import.meta.url)('playwright')); } catch { /* optional browser */ }

/** Count reference-ghost pixels in the real WebGL image. */
const pinkPixels = page => page.evaluate(() => {
  document.getElementById('frame').dispatchEvent(new Event('input'));
  const scene = document.getElementById('scene'), copy = document.createElement('canvas');
  copy.width = scene.width; copy.height = scene.height;
  const ctx = copy.getContext('2d'); ctx.drawImage(scene,0,0);
  const data = ctx.getImageData(0,0,copy.width,copy.height).data;
  let pink = 0;
  for (let i=0; i<data.length; i+=4) if (data[i]>185 && data[i]-data[i+1]>45 && data[i+2]-data[i+1]>24) pink++;
  return pink;
});

test('offline Motion Layers controls, replay export, restoration, C3D tracking gate and v1 clocks', { skip: !chromium }, async t => {
  const folder = mkdtempSync(join(tmpdir(), 'swinglab-layers-'));
  t.after(() => rmSync(folder, {recursive:true}));
  const body = readFileSync(buildSwingLabHtml({baseDir:folder}));
  const browser = await chromium.launch({args:['--enable-unsafe-swiftshader']});
  t.after(() => browser.close());
  const page = await browser.newPage({offline:true, viewport:{width:1280,height:800}, deviceScaleFactor:0.75});
  page.setDefaultTimeout(5000);
  page.setDefaultNavigationTimeout(20000);
  const errors = [];
  page.on('pageerror', error => errors.push(String(error)));
  await page.route('http://localhost/viewer', route => route.fulfill({contentType:'text/html', body}));
  await page.goto('http://localhost/viewer');
  const el = id => page.locator('#' + id);
  const click = id => el(id).click();
  const text = id => el(id).innerText();
  // Imports now enter the unified workspace; its transport button also closes it.
  const enterMix = async () => { if (await el('mix').getAttribute('aria-expanded') !== 'true') await click('mix'); };
  const leaveMix = async () => {
    if (await el('mix').getAttribute('aria-expanded') === 'true') await click('mix');
    await openAnalysisControls(page);
  };
  assert.match(await text('summary'), /240 frames/);
  assert.equal(await el('layers').count(), 1, 'the built viewer offers Motion Layers');
  const pixels = () => pinkPixels(page);
  await enterMix();
  assert.match(await text('mixHead'), /Kinematic replay/i);
  await el('linkClocks').uncheck();
  const mixPixels = () => el('scene').screenshot();
  const initial = await mixPixels();
  await el('bodyClock').fill('44');
  const moved = await mixPixels();
  assert.ok(!initial.equals(moved), 'body input redraws the scene');
  await el('armClock').fill('93');
  assert.ok(!moved.equals(await mixPixels()), 'arm input redraws the scene');
  assert.equal(await el('bodyClock').inputValue(),'44');
  await el('armClock').press('ArrowRight');
  assert.equal(await el('armClock').inputValue(),'94');
  await el('isolate').selectOption('arms');
  const saved = page.waitForEvent('download');
  await click('savePose');
  const pose = JSON.parse(readFileSync(await (await saved).path()));
  assert.equal(pose.kinematic_replay,true);
  assert.equal(pose.frames[0].pivot_time_s,44/240);
  assert.equal(pose.frames[0].arm_time_s,94/240);
  assert.equal(pose.frames[0].positions_m[pose.items.indexOf('Pelvis')],null);
  assert.equal(pose.frames[0].source_status[pose.items.indexOf('Pelvis')],0);
  assert.equal(pose.isolation,'arms');
  await click('resetClocks');
  assert.equal(await el('bodyClock').inputValue(),'94');
  assert.ok(await el('linkClocks').isChecked());
  await leaveMix();

  // A manual Analysis ghost must not leak into isolated poses in Mix.
  await el('reference17937').evaluate(button=>button.click());
  await page.waitForFunction(()=>!document.getElementById('clearGhost').hidden);
  for (const split of [false,true]) {
    await el('split').evaluate((box,on)=>{
      box.checked=on;
      box.dispatchEvent(new Event('change'));
    },split);
    await enterMix();
    await el('isolate').selectOption('arms');
    const labels = await page.locator('.view-name:visible').allTextContents();
    assert.deepEqual(labels,['Player A · Shaft + face'],'only the primary club label remains');
    assert.equal(await pixels(),0,'manual ghost is hidden in isolated Mix');
    await leaveMix();
    assert.equal(await page.locator('.view-name:visible').count(),split ? 2 : 0);
    assert.ok(await pixels()>0,'manual ghost returns in Analysis');
  }
  await el('clearGhost').evaluate(button=>button.click());

  await el('frame').fill('80');
  await click('layers');
  await page.keyboard.press('ArrowRight');
  assert.equal(await el('frame').inputValue(), '80', 'dialog keys leave the source clock alone');
  await el('layerPreset').selectOption('arms');
  await el('freezeAt').selectOption('current');
  await click('addTake');
  await el('frame').fill('130');
  assert.match(await text('layerBanner'), /Kinematic replay/i);
  const sourcePanels = page.locator('#views > details');
  assert.ok(await sourcePanels.evaluateAll(panels => panels.every(panel => panel.inert)),
    'source-only tools cannot export unlabelled replay frames');
  assert.equal(await el('cameras').evaluate(nav => nav.closest('[inert]') === null), true);
  assert.match(await text('layerClock'), /Pivot 0\.3333.*Arms 0\.5417/);
  assert.deepEqual(await page.locator('#joints input:checked').evaluateAll(boxes=>boxes.map(b=>b.value)), ['Club','LHand','RHand']);
  // Isolate the pink ghost from the magenta hand trace.
  await page.getByRole('button', {name:'Clear', exact:true}).click();
  assert.ok(await pixels() > 80, 'a source ghost is visible in the real WebGL image');
  await el('sourceGhost').uncheck();
  assert.equal(await pixels(), 0);
  assert.equal(await el('metrics').isVisible(), false);
  await click('toggle');
  assert.ok(await el('layerBanner').isVisible());
  await click('toggle');
  await click('editTakes');
  await el('layerPreset').selectOption('pivot');
  await el('freezeAt').selectOption('3');
  await click('addTake');
  assert.equal(await el('frame').getAttribute('max'), '479');
  assert.equal(await el('frame').inputValue(), '240');
  assert.match(await text('layerClock'), /cut/i);
  await click('editTakes');
  assert.equal(await page.locator('#takeList button').count(), 2);
  await page.locator('#takeList button').first().click();
  assert.equal(await el('frame').inputValue(), '0');
  const downloaded = page.waitForEvent('download');
  await click('exportLayers');
  const result = JSON.parse(readFileSync(await (await downloaded).path()));
  assert.equal(result.kinematic_replay, true);
  assert.match(result.notice, /Kinematic replay/i);
  assert.equal(result.frames.length, 480);
  assert.equal(result.frames[240].hard_cut, true);
  assert.equal(result.frames[155].positions_m[result.items.indexOf('Club')], null);
  assert.equal(result.frames[130].positions_m[result.items.indexOf('LHand')].length, 3);
  await click('exitLayers');
  assert.equal(await el('frame').inputValue(), '80');
  assert.equal(await el('frame').getAttribute('max'), '239');
  assert.ok(await el('metrics').isVisible());
  assert.equal(await el('layerBanner').isVisible(), false);
  assert.ok(await sourcePanels.evaluateAll(panels => panels.every(panel => !panel.inert)));

  const cwd = fileURLToPath(new URL('../../../', import.meta.url));
  const python = process.env.PYTHON || (process.platform === 'win32' ? 'python' : 'python3');
  execFileSync(python, ['-m', 'tests.unit.motion_capture.test_swinglab_layers', folder], {cwd});
  execFileSync(python, ['-m', 'src.motion_capture.swinglab_viewer.replay_json', join(folder,'input.npz'),
    join(folder,'replay.json'), '--fps', '8'], {cwd});
  await page.setViewportSize({width:390, height:844});
  await el('file').setInputFiles(join(folder,'poor.c3d'));
  await page.waitForFunction(() => document.getElementById('summary').textContent.includes('12 frames'));
  await enterMix();
  assert.ok(await el('bodyClock').isDisabled());
  assert.match(await text('mixMethod'),/rigid.*11/i);
  await leaveMix();
  await click('layers');
  assert.match(await text('layerGate'), /rigid.*11/i);
  assert.deepEqual(await el('layerPreset').evaluate(picker => [...picker.options].map(o => [o.value, o.matches(':disabled')])),
    [['arms',true], ['pivot',true], ['full',false]]);
  assert.equal(await el('layerPreset').inputValue(), 'full');
  assert.equal(await el('layerDialog').evaluate(n => n.scrollWidth <= n.clientWidth), true);
  const wasOpen = await el('drawer').evaluate(node => node.open);
  await el('layerFile').setInputFiles(join(folder,'replay.json'));
  await page.waitForFunction(() => document.getElementById('layerError').textContent.length > 0);
  assert.match(await text('layerError'), /rigid.*11/i);
  assert.equal(await el('layerBanner').isVisible(), false);
  await click('closeLayers');
  await el('file').setInputFiles(join(folder,'rigid.c3d'));
  await page.waitForFunction(() => document.getElementById('layerGate').textContent === '');
  await enterMix();
  await el('linkClocks').uncheck();
  await el('bodyClock').fill('3');
  await el('armClock').fill('8');
  assert.equal(await el('bodyClock').inputValue(),'3');
  await leaveMix();
  await click('layers');
  await el('layerFile').setInputFiles(join(folder,'replay.json'));
  await el('layerBanner').waitFor();
  assert.match(await text('layerBanner'), /estimate/);
  assert.equal(await el('frame').getAttribute('max'), '35');
  const choices = () => page.locator('#joints input:checked').evaluateAll(boxes => boxes.map(box => box.value).sort());
  assert.deepEqual(await choices(), ['Clubhead','LHand','RHand']);
  assert.equal(await el('drawer').evaluate(node => node.open), false, 'let the golfer fill a narrow replay');
  await page.locator('#drawer summary').click();
  await page.getByRole('button',{name:'Clear',exact:true}).click();
  await page.getByRole('button',{name:'Club+Hands',exact:true}).click();
  assert.deepEqual(await choices(), ['Clubhead','LHand','RHand']);
  await page.locator('#drawer summary').click();
  await el('frame').fill('23');
  assert.match(await text('layerClock'), /WARNING.*8\.3 mm/);
  await el('file').setInputFiles({name:'broken.c3d',mimeType:'application/octet-stream',buffer:Buffer.alloc(8)});
  await page.waitForFunction(() => document.getElementById('error').textContent.includes('C3D'));
  assert.equal(await el('frame').inputValue(), '23', 'a failed capture import preserves the replay');
  assert.equal(await page.evaluate(() => document.body.scrollWidth), 390);
  const scene = await el('scene').boundingBox(), banner = await el('layerBanner').boundingBox();
  assert.ok(scene.y >= banner.y + banner.height - 1 && scene.height >= 200, `the banner leaves the golfer visible: scene ${JSON.stringify(scene)}, banner ${JSON.stringify(banner)}`);
  await click('editTakes');
  await el('layerFile').setInputFiles({name:'wrong.json',mimeType:'application/json',buffer:Buffer.from('{}')});
  await page.waitForFunction(() => document.getElementById('layerError').textContent.length > 0);
  await click('closeLayers');
  assert.equal(await el('frame').inputValue(), '23');
  await click('demo');
  assert.equal(await el('drawer').evaluate(node => node.open), wasOpen);
  assert.equal(await el('layerBanner').isVisible(), false);
  assert.equal(await el('frame').getAttribute('max'), '239');
  assert.deepEqual(errors, []);
});

test('local library compares uploads, reports failures and falls back offline', {skip: !chromium}, async t => {
  const dir = mkdtempSync(join(tmpdir(),'library-'));
  t.after(()=>rmSync(dir,{recursive:true}));
  const body = readFileSync(buildSwingLabHtml({baseDir:dir}),'utf8');
  const browser = await chromium.launch({args:['--enable-unsafe-swiftshader']});
  t.after(()=>browser.close());
  const page = await browser.newPage({viewport:{width:390,height:844},hasTouch:true});
  page.setDefaultTimeout(5000);
  const errors = [];
  page.on('pageerror',e=>errors.push(e.message));
  const {generateDemoRW3} = await import('../../../src/motion_capture/rw3_viewer/core.mjs');
  const data = generateDemoRW3();
  const cwd = fileURLToPath(new URL('../../../', import.meta.url));
  const python = process.env.PYTHON || (process.platform === 'win32' ? 'python' : 'python3');
  execFileSync(python,['-m','tests.unit.motion_capture.test_swinglab_layers',dir],{cwd});
  const c3d = readFileSync(join(dir,'rigid.c3d'));
  let slots = ['1.rw3','2.c3d','3.rw3'];
  await page.route('**/*',route=>{
    assert.equal(new URL(route.request().url()).pathname,'/');
    const captures = Object.fromEntries(slots.map(key=>[key,key==='3.rw3'?null:Buffer.from(key==='2.c3d'?c3d:data).toString('base64')]));
    const payload = JSON.stringify({captures,message:''});
    const html = body.replace('<body>','<body><script id="localLibrary" type="application/json">'+payload+'</script>');
    return route.fulfill({body:html,contentType:'text/html'});
  });
  await page.goto('http://127.0.0.1/#library');
  await page.locator('#primarySwing').waitFor();
  assert.equal(await page.locator('#primarySwing option').count(),2);
  assert.match(await page.innerText('#libraryStatus'),/unreadable/i);
  assert.match(await page.innerText('#referenceSwing'),/C3D/);
  await page.selectOption('#referenceSwing','1');
  await page.selectOption('#layout','split');
  assert.ok(await page.isChecked('#split'));
  await page.locator('#phaseImpact').tap();
  const splitImage = await page.locator('#scene').screenshot();
  await page.locator('#mixCamera').dispatchEvent('change');
  assert.ok(splitImage.equals(await page.locator('#scene').screenshot()),
    'switching to split must frame the same view as applying Home at the new aspect');
  await page.setInputFiles('#file',{name:'sample.rw3',mimeType:'text/plain',buffer:Buffer.from(data)});
  await page.waitForFunction(()=>document.querySelector('#primarySwing')?.value==='2');
  await page.selectOption('#layout','overlay');
  assert.equal(await page.isChecked('#split'),false);
  await page.locator('#phaseTop').tap();
  assert.ok(Number(await page.inputValue('#frame'))>0);
  assert.equal(await page.evaluate(()=>document.body.scrollWidth),390);
  // A loaded reference must not stay over an isolated or unlinked pose.
  for (const layout of ['overlay','split']) {
    await page.selectOption('#layout',layout);
    const panes = layout==='split' ? 2 : 1;
    const names = page.locator('.view-name:visible',{hasText:/^Reference/});
    const shown = async why => {
      assert.ok(await pinkPixels(page)>0, layout+': reference shown '+why);
      const captions = await page.locator('.view-name:visible').allTextContents();
      assert.equal(captions.length,panes);
      assert.equal(await names.count(),panes-1);
      assert.match(captions.join(' '),/Ref/);
    };
    const gone = async why => {
      assert.equal(await pinkPixels(page),0, layout+': reference hidden '+why);
      const captions = await page.locator('.view-name:visible').allTextContents();
      assert.equal(captions.length,1);
      assert.equal(await names.count(),0);
      assert.match(captions[0],/^Player A/);
      assert.doesNotMatch(captions[0],/Ref/);
    };
    await shown('with both parts');
    for (const part of ['arms','body']) {
      await page.selectOption('#isolate',part);
      await gone('over '+part+' only');
    }
    await page.selectOption('#isolate','both');
    await shown('again with both parts');
    await page.locator('#linkClocks').uncheck();
    await gone('with unlinked clocks');
    await page.locator('#linkClocks').check();
    await shown('again with linked clocks');
  }
  await page.selectOption('#layout','overlay');
  await page.locator('#mix').tap();
  await page.locator('#upAxis').selectOption('+X',{force:true});
  await page.evaluate(()=>document.getElementById('reference17937').click());
  await page.waitForFunction(()=>!document.getElementById('clearGhost').hidden);
  await page.locator('#mix').tap();
  await page.locator('#mix').tap();
  assert.equal(await page.inputValue('#upAxis'),'+X');
  assert.equal(await page.locator('#clearGhost').evaluate(e=>e.hidden),false);
  slots=['1.rw3','3.rw3'];
  await page.reload();
  await page.locator('#primarySwing').waitFor();
  assert.equal(await page.inputValue('#referenceSwing'),'');
  assert.ok(await page.isDisabled('#layout'));
  assert.match(await page.innerText('#libraryStatus'),/unreadable.*open another swing/i);
  await page.setInputFiles('#file',{name:'second.rw3',mimeType:'text/plain',buffer:Buffer.from(data)});
  await page.waitForFunction(()=>document.querySelector('#primarySwing').value==='1');
  assert.equal(await page.inputValue('#referenceSwing'),'0');
  assert.ok(await page.isEnabled('#layout'));
  await page.selectOption('#layout','split');
  assert.ok(await page.isChecked('#split'));
  await page.selectOption('#primarySwing','0');
  assert.equal(await page.inputValue('#referenceSwing'),'1');
  assert.ok(await page.locator('#referenceSwing option[value="0"]').evaluate(o=>o.disabled));
  slots=[];
  await page.reload();
  await page.locator('#primarySwing').waitFor();
  assert.match(await page.innerText('#primarySwing'),/Synthetic/);
  await page.selectOption('#layout','split');
  await page.locator('#phaseTop').tap();
  for (const label of await page.locator('.view-name').allTextContents()) assert.match(label,/Shaft \+ face/);
  await page.selectOption('#isolate','body');
  assert.doesNotMatch(await page.locator('.view-name').first().innerText(),/Shaft/);
  assert.deepEqual(errors,[]);
});
