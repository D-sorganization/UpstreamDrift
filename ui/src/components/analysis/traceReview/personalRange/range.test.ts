import { describe, expect, it } from 'vitest';
import { parseClip } from '../traceSamples';
import { assess, makePlan, readPlan, encodePlan, parseLimit } from './range';

function player(values: (number | null)[] = [20, 30, 35, 40, 45], index = 2) {
  return parseClip({
    times: [7.001, 7.008, 7.01, 7.019, 7.024],
    events: { strike: index },
    channels: { elbow: { values, unit: 'deg', definition: 'included angle', frame: 'arm' } },
    provenance: {
      source: 'private-name',
      calibration_id: 'session-12',
      world_frame: 'Z up',
      convention: 'SI',
    },
  });
}
const clip = player();
const draft = {
  event: 'strike',
  channel: 'elbow',
  lower: 30,
  upper: 40,
  radius: 1,
  cue: 'Keep the same view',
};
const plan = makePlan(clip, draft);

describe('Personal event range', () => {
  it('includes both limits and keeps the observed offsets on an irregular clock', () => {
    const { rows, summary } = assess(clip, plan);
    expect(rows.map((r) => r.index)).toEqual([1, 2, 3]);
    expect(rows.map((r) => r.value)).toEqual([30, 35, 40]);
    expect(rows.map((r) => r.status)).toEqual(['Inside', 'Inside', 'Inside']);
    expect(rows[0].ms).toBeCloseTo(-2, 9);
    expect(rows[2].ms).toBeCloseTo(9, 9);
    expect(summary).toBe('All inside');
  });
  it('distinguishes missing events, missing neighbors and a truncated interval', () => {
    for (const i of [1, 2, 3]) {
      const values: (number | null)[] = [20, 30, 35, 40, 45];
      values[i] = null;
      const result = assess(player(values), plan);
      expect(result.summary).toBe('Incomplete window');
      expect(result.rows[i - 1].status).toBe('Gap');
    }
    const result = assess(player(undefined, 0), plan);
    expect(result.rows[0]).toMatchObject({
      status: 'Outside clip',
      value: null,
      index: null,
      ms: null,
    });
    expect(result.summary).toBe('Incomplete window');
  });
  it('does not infer a crossing or award a score when the side changes', () => {
    expect(assess(player([1, 15, 45, 27, 5]), plan).summary).toBe('Varies by sample');
    expect(assess(player([1, 10, 20, 29, 5]), plan).summary).toBe('All below');
    expect(assess(player([1, 41, 42, 43, 5]), plan).summary).toBe('All above');
    expect(assess(clip, { ...plan, radius: 2 }).rows.map((r) => r.status)).toEqual([
      'Below',
      'Inside',
      'Inside',
      'Inside',
      'Above',
    ]);
  });
  it('round trips only settings and definitions', () => {
    const encoded = encodePlan(plan);
    expect(encoded).not.toMatch(/private-name|session-12|values|times/);
    expect(readPlan(clip, encoded)).toEqual(plan);
    const other = player();
    other.calibration = 'new';
    expect(readPlan(other, encoded)).toEqual(plan);
  });
  it('checks compatibility and bounds again before assessment', () => {
    for (const key of [
      'channel',
      'event',
      'definition',
      'frame',
      'unit',
      'world',
      'convention',
      'format',
    ]) {
      const stale = { ...plan, [key]: 'other' };
      expect(() => readPlan(clip, JSON.stringify(stale))).toThrow();
      expect(() => assess(clip, stale)).toThrow();
    }
    for (const patch of [
      { lower: 40 },
      { lower: 41 },
      { upper: Infinity },
      { radius: 0 },
      { radius: 4 },
      { radius: 1.5 },
      { cue: 'x'.repeat(161) },
      { event: 'missing' },
      { channel: 'missing' },
    ]) {
      expect(() => makePlan(clip, { ...draft, ...patch })).toThrow();
    }
  });
  it('rejects implicit conversions, extra keys, corrupt payloads and plans too large to reload', () => {
    for (const bad of [
      null,
      0,
      [],
      { ...plan, radius: '1' },
      { ...plan, label: 'extra' },
      { ...plan, cue: 0 },
      { ...plan, lower: null },
    ]) {
      expect(() => readPlan(clip, JSON.stringify(bad))).toThrow();
    }
    expect(() => readPlan(clip, '{')).toThrow();
    const oversized = player();
    oversized.channels.get('elbow')!.definition = '分'.repeat(16000);
    expect(() => encodePlan(makePlan(oversized, draft))).toThrow();
  });
  it('accepts finite signed decimals and rejects blank, overflow, underflow, and hex input', () => {
    expect(parseLimit('-3.4e-2')).toBe(-0.034);
    expect(parseLimit('+.5')).toBe(0.5);
    for (const bad of ['', ' ', '1e400', '0xf', '1e-400', '-Infinity', '3,2'])
      expect(() => parseLimit(bad)).toThrow();
  });
});
