import { describe, expect, it } from 'vitest';
import { align, parseClip, sample, stepTime } from './traceSamples';

function pulse(origin: number) {
  const clip = parseClip({
    times: [0, 48, 50, 52, 100, 148, 152, 200].map((ms) => origin + ms / 1000),
    events: { strike: 4 },
    provenance: { source: 'pulse', calibration_id: 'A', world_frame: 'Z up', convention: 'SI' },
    channels: {
      speed: {
        unit: 'm/s',
        frame: 'world',
        definition: 'Speed',
        values: [0, 4.8, 5, 5.2, 10, null, 4.8, 0],
      },
    },
  });
  return align(clip, clip, 'strike', 'speed')[0];
}

describe.each([0, 7, 31, 3600])('event clock starting at %s seconds', (origin) => {
  const line = pulse(origin);

  it('resolves a midpoint to the earlier sample, even at a gap', () => {
    expect(sample(line, 50)).toBe(line[5]);
    expect(sample(line, -51)).toBe(line[1]);
    expect(sample(line, 50.00001)).toBe(line[6]);
  });

  it('keeps both endpoints readable without extending the trace', () => {
    expect(sample(line, -100)).toBe(line[0]);
    expect(sample(line, 100)).toBe(line[line.length - 1]);
    expect(sample(line, 100.00001)).toBeNull();
    expect(sample(line, -100.00001)).toBeNull();
  });

  it('steps from a matching cursor without a repeat keypress', () => {
    expect(stepTime(line, 48, 1)).toBe(line[6].ms);
    expect(stepTime(line, 48, -1)).toBe(0);
    expect(stepTime(line, 48.00001, -1)).toBe(line[5].ms);
  });
});

it('preserves exact and off-grid reads on narrowly spaced clocks', () => {
  const line = [0, 1e-10, 3e-10, 1].map((ms) => ({ ms, value: ms }));
  expect(sample(line, 1e-10)).toBe(line[1]);
  expect(sample(line, 2.1e-10)).toBe(line[2]);
  expect(sample(line, -1e-11)).toBeNull();
  expect(stepTime(line, 0, 1)).toBe(line[1].ms);
  expect(stepTime(line, 2.1e-10, -1)).toBe(line[1].ms);
  expect(stepTime(line, 2.1e-10, 1)).toBe(line[2].ms);
});
