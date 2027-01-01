import assert from 'node:assert/strict';
import test from 'node:test';
import { analyzeCohort, readCohort, writeCohort } from '../../../src/motion_capture/swinglab_viewer/cohort.mjs';

function row(x, y, group = 'Pro') {
  return { player: '<img onerror=alert(1)>', group, club: 'Iron', source: 'rw3', metrics: { x, y } };
}

test('pairwise deletion, midranks, least squares and sample statistics', () => {
  const rows = [row(1, 4), row(2, 2), row(2, 3), row(3, 1), row(4, NaN), row(null, 7), row(9)];
  const { pairs, r, rho, slope, intercept, groups } = analyzeCohort(rows, 'x', 'y');
  assert.equal(pairs.length, 4);
  assert.ok(Math.abs(r + 3 / Math.sqrt(10)) < 1e-12);
  assert.ok(Math.abs(rho + 3 / Math.sqrt(10)) < 1e-12);
  assert.equal(slope, -1.5);
  assert.equal(intercept, 5.5);
  assert.deepEqual(groups.get('Pro'), { n: 4, mean: 2.5, median: 2.5, iqr: 1.5, sd: Math.sqrt(5 / 3) });
});

test('outliers on either axis stay in the fit and constant axes have no correlation', () => {
  const rows = [1, 2, 3, 4, 5, 100].map(x => row(x, 1));
  const result = analyzeCohort(rows, 'x', 'y');
  assert.deepEqual(result.pairs.map(p => p.flag), [false, false, false, false, false, true]);
  assert.equal(result.r, null);
  assert.equal(result.rho, null);
  assert.equal(analyzeCohort(rows, 'y', 'x').slope, null);
  assert.equal(analyzeCohort([], 'y', 'x').r, null);
});

test('JSON round trip preserves labels without coercing metadata or metrics', () => {
  const rows = [row(1, 2), row(null, 4, '__proto__')];
  assert.deepEqual(readCohort(writeCohort(rows)), rows);
  for (const bad of [row('1', 2), row(true, 2), row(1, 2, ' '), { ...rows[0], player: {} }])
    assert.throws(() => readCohort(JSON.stringify({ version: 1, captures: [bad] })));
  assert.throws(() => readCohort('{"version":2,"captures":[]}'));
});

test('constant decimal measurements never imply an association, and small units preserve scale', () => {
  const constant = [1, 2, 3].map(x => row(x, .1));
  assert.equal(analyzeCohort(constant, 'x', 'y').r, null);
  assert.equal(analyzeCohort(constant, 'x', 'y').groups.get('Pro').sd, 0);
  const tiny = [1, 2, 3].map(x => row(x * 1e-90, (x ** 2) * 1e-90));
  const { r, rho } = analyzeCohort(tiny, 'x', 'y');
  assert.ok(Math.abs(r - Math.sqrt(48 / 49)) < 1e-12);
  assert.equal(rho, 1);
});

test('unrecognized private fields cannot hitch a ride on a combined export', () => {
  const capture = { ...row(1, 2), notes: 'not part of a capture summary' };
  assert.throws(() => readCohort(JSON.stringify({ version: 1, captures: [capture] })));
});
