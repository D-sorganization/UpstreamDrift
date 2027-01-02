import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {mkdtempSync,rmSync,readFileSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
import test from 'node:test';
import {generateDemoRW3} from '../../../src/motion_capture/rw3_viewer/core.mjs';
import {buildSwingLabHtml} from '../../../src/motion_capture/swinglab_viewer/build.mjs';
import {readyViewer,resolveSwingLabHtml} from './swinglab_browser_controls.mjs';

import {readCapture} from '../../../src/motion_capture/swinglab_viewer/capture.mjs';

test('upper-arm sensors retain their segment identity without overriding elbows',()=>{
  const parse=text=>readCapture(new TextEncoder().encode(text).buffer).frames[0];
  const demo=generateDemoRW3();
  assert.deepEqual(parse(demo).surfaceMarkers.LE,['LUprArm']);
  assert.equal(parse(demo.replaceAll('LUprArm','LElb')).surfaceMarkers.LE,undefined);
});

let chromium;
try { ({chromium}=createRequire(import.meta.url)('playwright')); } catch { /* optional */ }

test('position-only swings retain independent fitted clocks and a tinted reference', {skip:!chromium}, async t=>{
  const dir=mkdtempSync(join(tmpdir(),'sparse-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  const file=resolveSwingLabHtml(buildSwingLabHtml,{baseDir:dir});
  const browser=await chromium.launch({args:['--enable-unsafe-swiftshader']});
  t.after(()=>browser.close());
  const page=await browser.newPage({offline:true});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto(pathToFileURL(file).href);
  await readyViewer(page);
  const data=generateDemoRW3().replaceAll('UprBody|','Torso|');
  for(const [index,name] of ['first','second'].entries()){
    await page.setInputFiles('#file',{name:name+'.rw3',mimeType:'text/plain',buffer:Buffer.from(data.replace('Demo Fixture',name))});
    await page.waitForFunction(i=>document.querySelector('#primarySwing').value===String(i+2),index);
  }
  assert.equal(await page.locator('#primarySwing option').count(),4);
  await page.click('#mix');
  assert.ok(await page.isEnabled('#bodyClock'));
  assert.ok(await page.isDisabled('#savePose'));
  await page.uncheck('#linkClocks');
  await page.locator('#armClock').fill('40');
  assert.equal(await page.inputValue('#bodyClock'),'0');
  await page.selectOption('#isolate','body');
  assert.match(await page.textContent('#fitStatus'),/arms and club hidden/i);
  await page.selectOption('#isolate','arms');
  assert.match(await page.textContent('#fitStatus'),/fitted clocks/i);
  await page.selectOption('#primarySwing','2');
  await page.selectOption('#referenceSwing','3');
  await page.selectOption('#layout','split');
  assert.equal(await page.locator('.view-name:visible').count(),2);
  await page.evaluate(()=>{const m=document.querySelector('#markers');if(m.checked)m.click();});
  const pink=await page.evaluate(()=>{
    const canvas=document.querySelector('#scene'),copy=document.createElement('canvas');
    copy.width=canvas.width;copy.height=canvas.height;
    const ctx=copy.getContext('2d');
    ctx.drawImage(canvas,0,0);
    const {data}=ctx.getImageData(0,0,copy.width,copy.height);
    const counts=[0,0];
    for(let i=0;i<data.length;i+=4)
      if(data[i]>90 && data[i]-data[i+1]>40 && data[i+2]-data[i+1]>15)
        counts[Number((i/4)%copy.width>=copy.width/2)]++;
    return counts;
  });
  assert.ok(pink[1]>pink[0]+100,'reference skin stays pink without markers');
  assert.deepEqual(errors,[]);
});

// Inject the native open-seed pose only into this generated synthetic fixture.
// The production closure threshold and its failing result remain untouched.
test('failed native fits stay plainly labeled on desktop and phone, including isolated clocks', {skip:!chromium}, async t=>{
  const dir=mkdtempSync(join(tmpdir(),'fit-quality-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  const file=resolveSwingLabHtml(buildSwingLabHtml,{baseDir:dir});
  const source=readFileSync(file,'utf8');
  const fixture=source.replace('fit=fitGripFrame(frame,basis.normalize,',
    'fit=window.testOpenSeed?{...fitFrame({},p=>p,seed,0,hasClub),neutralPose:seed}:fitGripFrame(frame,basis.normalize,');
  assert.notEqual(fixture,source);
  writeFileSync(file,fixture);
  const browser=await chromium.launch({args:['--enable-unsafe-swiftshader']});
  t.after(()=>browser.close());
  for(const [width,height] of [[1280,800],[390,844]]){
    const page=await browser.newPage({viewport:{width,height},offline:true});
    await page.goto(pathToFileURL(file).href);
    await readyViewer(page);
    assert.equal(await page.locator('#fitQuality').isVisible(),false,'closed fit has no failure label');
    await page.addInitScript(()=>{window.testOpenSeed=true;});
    await page.reload();
    await readyViewer(page);
    const label=page.locator('#fitQuality');
    assert.equal(await label.textContent(),'Fit failed quality check');
    assert.ok(await label.isVisible());
    const box=await label.boundingBox();
    assert.ok(box.x>=0&&box.y>=0&&box.x+box.width<=width&&box.y+box.height<=height);
    await page.click('#mix');
    await page.selectOption('#primarySwing','1');
    assert.ok(await label.isVisible(),'every selected failing swing is labeled');
    await page.uncheck('#linkClocks');
    await page.locator('#armClock').fill('40');
    assert.ok(await label.isVisible(),'independent clocks retain the failure label');
    await page.selectOption('#isolate','body');
    assert.ok(await label.isVisible(),'isolation retains the failure label');
    await page.selectOption('#isolate','arms');
    assert.ok(await label.isVisible(),'arms-only retains the failure label');
    await page.close();
  }
});
