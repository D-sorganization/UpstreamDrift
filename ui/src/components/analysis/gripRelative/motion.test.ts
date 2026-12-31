import { it, expect } from 'vitest';
import { parseMotion } from '@/api/gripRelative';
import { peakIndex, nearest, tracePath, displayValue } from './motion';
const pin = {
  time_s: -0.02,
  offset_m: 0,
  transverse_m: 0,
  axial_m: 0,
  angle_rad: 0,
  head_rms_m: 0,
  grip_rms_m: 0,
};
const a = {
  ...pin,
  time_s: 0.005,
  offset_m: 0.005,
  transverse_m: 0.003,
  axial_m: -0.004,
  angle_rad: Math.PI / 6,
};
const b = {
  ...pin,
  time_s: 0.008,
  offset_m: null,
  transverse_m: null,
  axial_m: null,
  angle_rad: null,
  head_rms_m: null,
};
const c = { ...a, time_s: 0.01, angle_rad: Math.PI };
const raw = { schema_version: 'grip-relative/1', span_m: 1, reference: 0, samples: [pin, a, b, c] };
it.each([
  { schema_version: 'future' },
  { span_m: 0 },
  { reference: -1 },
  { reference: 2 },
  { reference: 1.1 },
  { samples: [] },
  { samples: [pin, a, a] },
  { samples: [pin, { ...a, grip_rms_m: NaN }] },
  { samples: [pin, { ...a, offset_m: -0.03 }] },
  { samples: [pin, { ...a, angle_rad: 4 }] },
  { samples: [pin, { ...b, angle_rad: 0 }] },
  { samples: [pin, { ...a, head_rms_m: null }] },
])('refuses malformed evidence %j', (change) =>
  expect(() => parseMotion({ ...raw, ...change }, null)).toThrow(),
);
it('rejects an unexpected reference after a request', () =>
  expect(() => parseMotion(raw, 1)).toThrow());
it('keeps tied peaks stable, changes SI to display units and leaves gaps unjoined', () => {
  const { samples } = parseMotion(raw, null);
  expect(peakIndex(samples, 'offset_m')).toBe(1);
  expect(peakIndex(samples, 'angle_rad')).toBe(3);
  expect(peakIndex([b], 'angle_rad')).toBeNull();
  expect(displayValue(a, 'angle_rad')).toBeCloseTo(30);
  expect(displayValue(a, 'axial_m')).toBe(-4);
  expect(displayValue(b, 'angle_rad')).toBeNull();
  expect(tracePath(samples, 'offset_m', 5).match(/M/g)).toHaveLength(2);
  expect(tracePath([pin], 'offset_m', 1)).not.toMatch(/NaN|Infinity/);
});
it('locates native samples using elapsed time, even on an irregular clock', () => {
  const { samples } = parseMotion(raw, null);
  expect([-0.5, -0.019, 0.002, 0.008, 0.03].map((t) => nearest(samples, t))).toEqual([
    0, 0, 1, 2, 3,
  ]);
});
