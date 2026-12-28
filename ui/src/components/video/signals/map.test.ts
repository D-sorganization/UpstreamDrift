import { describe, it, expect } from 'vitest';
import { parseClip } from '@/components/analysis/traceReview/traceSamples';
import { connect, holdout, signal, observe, signed } from './map';

const clip = parseClip({
  provenance: { source: 'Rig', calibration_id: 'A', world_frame: 'Lab', convention: 'SI' },
  times: [11, 11.005, 11.01, 11.016, 11.02, 11.05, 11.055, 11.06],
  events: { start: 1, duplicate: 1, check: 3, end: 6 },
  channels: {
    turn: {
      unit: 'rad',
      frame: 'Lab',
      definition: 'Turn',
      values: [100, 0, -3, null, 2, 2, -1, 110],
    },
  },
});
const first = { event: 'start', video: 1 };
const last = { event: 'end', video: 1.1 };
const fit = connect(clip, 2, first, last);

describe('manual alignment of event clocks', () => {
  it('retains elapsed time around one pin and trims to the movie', () => {
    const map = connect(clip, 0.03, { event: 'start', video: 0.002 });
    expect(map.rate).toBe(1);
    expect(map.toVideo(11)).toBeNull();
    expect(map.toVideo(11.05)).toBeNull();
    expect(map.toVideo(11.016)).toBeCloseTo(0.013);
    expect(map.toTrace(0.013)).toBeCloseTo(11.016);
    expect(map.toTrace(0.031)).toBeNull();
  });
  it('uses the measured ratio inside both pins, including endpoints', () => {
    expect(fit.rate).toBeCloseTo(0.5);
    expect(fit.toVideo(11.01)).toBeCloseTo(1.01);
    expect(fit.toTrace(1.1)).toBeCloseTo(11.055);
    expect(fit.toTrace(0.999)).toBeNull();
    expect(fit.toVideo(11.06)).toBeNull();
    expect(fit.toTrace(NaN)).toBeNull();
    expect(fit.toVideo(Infinity)).toBeNull();
  });
  it('checks a third independent event without refitting', () => {
    expect(holdout(clip, fit, { event: 'check', video: 1.027 })).toBeCloseTo(5);
    expect(() => holdout(clip, fit, { event: 'duplicate', video: 1 })).toThrow(/independent/);
    expect(() => holdout(clip, fit, { event: 'check', video: 1.2 })).toThrow(/interval/);
    expect(fit.toVideo(11.016)).toBeCloseTo(1.022);
  });
  it.each([
    { event: 'missing', video: 1.1 },
    { event: 'end', video: 1 },
    { event: 'end', video: 0.9 },
    { event: 'end', video: 1.001 },
    { event: 'end', video: 1.5 },
    { event: 'end', video: 2.1 },
    { event: 'duplicate', video: 1.01 },
    { event: 'end', video: NaN },
  ])('rejects unusable pin %j', (pin) => expect(() => connect(clip, 2, first, pin)).toThrow());
  it.each([0, -1, Infinity, NaN])('rejects invalid movie duration %s', (d) => {
    expect(() => connect(clip, d, first)).toThrow();
  });
  it('aligns native samples in video ms and marks long intervals separately', () => {
    const trace = signal(clip, 'turn', fit, 7);
    expect(trace.samples).toHaveLength(6);
    expect(trace.path).toHaveLength(7);
    expect(trace.path[4].value).toBeNull();
    expect(trace.min?.ms).toBeCloseTo(1010);
    expect(trace.max?.ms).toBeCloseTo(1030);
    expect(observe(trace, 1.009)?.value).toBe(-3);
    expect(observe(trace, 1.009)?.offsetMs).toBeCloseTo(0.5);
    expect(observe(trace, 1.022)?.value).toBeNull();
    expect(observe(trace, 1.06)).toBeNull();
    expect(observe(trace, 1.09)?.value).toBe(2);
    expect(observe(trace, 0.99)).toBeNull();
  });
  it('requires an explicit step limit and an existing scalar', () => {
    expect(() => signal(clip, 'turn', fit, 0)).toThrow();
    expect(() => signal(clip, 'turn', fit, NaN)).toThrow();
    expect(() => signal(clip, 'other', fit, 7)).toThrow();
  });
});

it('does not report signed zero for near-exact checks', () => {
  expect(signed(1e-12)).toBe('0.00 ms');
  expect(signed(-1e-12)).toBe('0.00 ms');
});

it('preserves both limiting clock rates and one-pin support before the chosen event', () => {
  for (const rate of [0.25, 4]) {
    const fit = connect(clip, 2, first, { ...last, video: first.video + 0.05 / rate });
    expect(fit.rate).toBeCloseTo(rate);
    expect(fit.toTrace(fit.toVideo(11.016)!)).toBeCloseTo(11.016);
  }
  const translated = connect(clip, 2, first);
  expect(translated.toVideo(11)).toBeCloseTo(0.995);
  expect(holdout(clip, translated, { event: 'end', video: 1.03 })).toBeCloseTo(-20);
});

it('withholds extrema when every aligned measurement is missing', () => {
  const empty = {
    ...clip,
    channels: new Map([
      ['turn', { ...clip.channels.get('turn')!, values: clip.times.map(() => null) }],
    ]),
  };
  const line = signal(empty, 'turn', connect(empty, 2, first), 10);
  expect(line.max).toBeUndefined();
  expect(line.min).toBeUndefined();
  expect(observe(line, 1)?.value).toBeNull();
});
