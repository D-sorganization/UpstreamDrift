import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { buildSwingLabHtml } from '../../../src/motion_capture/swinglab_viewer/build.mjs';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

test('offline +Y anatomy overrides Y_SCREEN=+Z and warns', () => {
  const page = readFileSync(buildSwingLabHtml({baseDir:mkdtempSync(join(tmpdir(),'frame-'))}), 'utf8');
  assert.ok(page.includes('Validation Inspector'));
  const code = page.split('/* frame-start */')[1].split('/* frame-end */')[0];
  const resolve = Function(code + ';return resolveFrame')();
  const track = (item, y) => ({ item, positions:[0,y,0], valid:[1], frames:1 });
  const state = resolve([track('Head',1.8),track('LFoot',0)], {Y_SCREEN:'+Z'});
  const fallback = resolve([track('Head',1.8),track('LFoot',0)], {});
  assert.equal(fallback.matrix[1][1],1);
  assert.equal(state.matrix[1][1],1);
  assert.match(state.warnings.join(' '),/Y_SCREEN.*\+Z.*\+Y/);
});
