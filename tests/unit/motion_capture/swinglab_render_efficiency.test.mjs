/** Verify canonical pose-cache and render-coalescing invariants without requiring a browser. */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const VIEWER_DIR = path.resolve(HERE, '../../../src/motion_capture/swinglab_viewer');

test('split toggle defers intermediate resize render and report export avoids duplicate render', () => {
  const app = fs.readFileSync(path.join(VIEWER_DIR, 'app.mjs'), 'utf8');
  const splitMatch = app.match(/\$\('split'\)\.onchange\s*=\s*\(\)\s*=>\s*\{([^}]+(?:\{[^}]*\}[^}]*)*)\};/);
  assert.ok(splitMatch, 'expected #split onchange handler');
  assert.match(splitMatch[1], /deferRender\s*=\s*true/);
  assert.match(splitMatch[1], /finally\s*\{\s*deferRender\s*=\s*false;\s*\}/);
  assert.match(splitMatch[1], /show\(swing\.frame\)/);
  assert.doesNotMatch(app, /show\(frame\);\s*render\(\);/, 'report export should not call render() right after show(frame)');
});

test('createStudio.show caches unchanged pose state while refreshing reference transparency', () => {
  const canonical = fs.readFileSync(path.join(VIEWER_DIR, 'canonical.mjs'), 'utf8');
  assert.match(canonical, /if\(reference\)for\(const \{material\} of figure\.children\)/);
  const showBody = canonical.slice(canonical.indexOf('show(i){'), canonical.indexOf('layers(distal){'));
  const refIdx = showBody.indexOf('if(reference)');
  const cacheIdx = showBody.indexOf('return drawn.status;');
  assert.ok(refIdx >= 0 && cacheIdx > refIdx, 'reference transparency must refresh before returning cached pose');
  assert.match(showBody, /drawn\.index===i&&drawn\.part===part&&drawn\.settings===settings&&drawn\.targets===targets/);
});
