import { expect, it } from 'vitest';
import { parseClip } from '../traceSamples';
import { sensitivity } from './sensitivity';

function clip(end: number, start = 0) {
  return parseClip({
    provenance: { source: 'marker', world_frame: 'lab', convention: 'SI', calibration_id: 'C' },
    events: { top: 1, strike: 5 },
    times: [0, 0.01, 0.025, 0.03, 0.04, 0.05, 0.07],
    channels: {
      x: {
        frame: 'arm',
        definition: 'Angle',
        unit: 'deg',
        values: [start - 1, start, start + 1, 0, end - 1, end, end + 1],
      },
    },
  });
}
const check = (ref = clip(10), others = [clip(15)], radius = 1) =>
  sensitivity(ref, others, 'x', 'top', 'strike', radius);

it('crosses every start with every end and uses each recording’s own timestamps', () => {
  const slower = clip(3);
  slower.times = slower.times.map((t) => t * 2);
  const { example, rows, total } = check(clip(10), [clip(15), clip(14), slower, clip(8)]);
  expect(total).toBe(9);
  expect(example).toMatchObject({ low: 8, high: 12, nominal: 10, valid: 9 });
  expect(rows.map((row) => row.label)).toEqual(['Above', 'Overlap', 'Below', 'Overlap']);
  expect(rows[2].startMs?.[0]).toBeCloseTo(-20);
  expect(rows[2].endMs?.[1]).toBeCloseTo(40);
  expect(rows[2]).toMatchObject({ low: 1, high: 5, nominal: 3 });
});

it('never classifies incomplete ranges or extrapolates missing samples', () => {
  const partial = clip(90);
  partial.channels.get('x')!.values[4] = null;
  const limited = check(clip(10), [partial]);
  expect(limited.rows[0]).toMatchObject({ valid: 6, label: 'Incomplete' });
  expect(check(partial).rows[0].label).toBe('Incomplete');
  const edge = check(clip(10), [clip(30)], 2);
  expect(edge.total).toBe(25);
  expect(edge.rows[0]).toMatchObject({ valid: 15, label: 'Incomplete' });
  expect(() => check(clip(10), [], 1.5)).toThrow(RangeError);
  expect(() => check(clip(10), [], 4)).toThrow(RangeError);
});

it('fails closed on timing gaps, wrapped shifts, incompatible definitions and absent anchors', () => {
  const clock = clip(15);
  clock.times[6] = 0.9;
  const wrap = clip(15);
  wrap.channels.get('x')!.values[0] = -170;
  const other = clip(15);
  other.world = 'camera';
  const missing = clip(15);
  missing.events.delete('top');
  const result = check(clip(10), [clock, wrap, other, missing]);
  expect(result.rows.map((row) => row.valid)).toEqual([6, 6, 0, 0]);
  expect(result.rows.map((row) => row.label)).toEqual(Array(4).fill('Incomplete'));
  expect(result.rows[0].reason).toMatch(/clock/i);
  expect(result.rows[1].reason).toMatch(/half turn/i);
  expect(result.rows[2].reason).toMatch(/incompatible/i);
  expect(result.rows[3].reason).toMatch(/missing/i);
});

it('does not give a directional label to ranges touching at display precision', () => {
  const result = check(clip(10), [clip(14.000001), clip(14.001)]);
  expect(result.rows.map((row) => row.label)).toEqual(['Overlap', 'Above']);
});
