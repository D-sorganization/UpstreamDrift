import { describe, expect, it } from 'vitest';
import { align, compatible, parseClip, sample, stepTime } from './traceSamples';

const channel = {
  unit: 'rad',
  frame: 'world',
  definition: 'Pelvis turn',
  label: 'Pelvis',
  values: [2, null, 4, 6],
};
const provenance = { source: 'A', convention: 'SI', calibration_id: 'A1', world_frame: 'Z up' };
const clip = {
  times: [7, 7.1, 7.3, 8],
  channels: { pelvis: channel },
  provenance,
  events: { top: 1, impact: 2 },
};
const a = parseClip(clip);
const b = parseClip({ ...clip, times: [0, 0.2, 0.4, 0.6], events: { impact: 1 } });

describe('recorded sample review', () => {
  it('uses event indices on separate, nonuniform clocks and respects missing values', () => {
    expect(compatible(a, b)).toEqual({ events: ['impact'], channels: ['pelvis'] });
    const lines = align(a, b, 'impact', 'pelvis');
    expect(lines[0][0].ms).toBeCloseTo(-300);
    expect(lines[1][0].ms).toBeCloseTo(-200);
    expect(sample(lines[0], 0)).toMatchObject({ value: 4, ms: 0 });
    expect(sample(lines[1], 0)?.value).toBeNull();
    expect(sample(lines[1], 115)).toMatchObject({ value: 4, ms: 200 });
    expect(sample(lines[1], 800)).toBeNull();
  });

  it.each(['definition', 'frame', 'unit'])('excludes a different %s', (key) => {
    const other = parseClip({ ...clip, channels: { pelvis: { ...channel, [key]: 'different' } } });
    expect(compatible(a, other).channels).toEqual([]);
    expect(() => align(a, other, 'impact', 'pelvis')).toThrow(/channel/);
  });

  it('rejects incompatible conventions and unknown anchors', () => {
    const other = parseClip({ ...clip, provenance: { ...provenance, convention: 'local' } });
    expect(compatible(a, other).channels).toEqual([]);
    expect(() => align(a, b, 'top', 'pelvis')).toThrow(/event/);
  });

  it('does not treat vectors as scalar measurements or require identical calibration IDs', () => {
    const xyz = { ...channel, values: clip.times.map(() => [1, 2, 3]) };
    const other = parseClip({
      ...clip,
      channels: { xyz, pelvis: channel },
      provenance: { ...provenance, calibration_id: 'B1' },
    });
    expect(compatible(other, other).channels).toEqual(['pelvis']);
    expect(compatible(a, other).channels).toEqual(['pelvis']);
  });

  it.each([
    null,
    { times: [0, 0, 1, 2] },
    { times: [0, NaN, 1, 2] },
    { events: { top: -1 } },
    { events: { impact: 4 } },
    { events: { impact: 1.5 } },
    { provenance: undefined },
    { channels: { pelvis: { ...channel, values: [1] } } },
    { channels: { pelvis: { ...channel, values: [1, '2', 3, 4] } } },
  ])('rejects malformed recordings', (change) => {
    expect(() => parseClip(change && { ...clip, ...change })).toThrow();
  });
});

it('steps on an irregular clock, allowing gaps without crossing the boundary', () => {
  const line = [0, 10, 25].map((ms) => ({ ms, value: null }));
  expect(stepTime(line, 10, -1)).toBe(0);
  expect(stepTime(line, 10, 1)).toBe(25);
  expect(stepTime(line, 11, -1)).toBe(10);
  expect(stepTime(line, 0, -1)).toBe(0);
  expect(stepTime(line, 25, 1)).toBe(25);
  expect(stepTime([], 0, 1)).toBe(0);
});
