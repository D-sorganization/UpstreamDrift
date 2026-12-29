import { expect, it } from 'vitest';
import type { Clip } from '../traceSamples';
import { eventSheet, fraction } from './model';

const a: Clip = {
  source: 'private A', calibration: 'private ID', world: 'Z-up', convention: 'SI',
  times: [1, 1.125, 1.5, 1.75],
  events: new Map([['finish', 3], ['impact', 2], ['top', 0], ['early', 1]]),
  channels: new Map([['turn', {
    label: 'Turn', frame: 'local', definition: 'Relative angle', unit: 'rad',
    values: [-1, null, 0, 0.8],
  }]]),
};
const b: Clip = {
  ...a, source: 'private B', times: [17, 17.25, 17.5, 17.75],
  events: new Map([['impact', 1], ['early', 0], ['top', 0], ['finish', 3]]),
  channels: new Map([['turn', { ...a.channels.get('turn')!, values: [1, 0.75, null, 4] }]]),
};

it('orders shared events on A and reads the exact sample in each clip', () => {
  const sheet = eventSheet(a, b, 'impact', 'turn', ['impact', 'early', 'top']);
  expect(sheet.rows.map((row) => row.event)).toEqual(['top', 'early', 'impact']);
  const [top, early, hit] = sheet.rows;
  expect(top.a).toEqual({ index: 0, ms: -500, value: -1 });
  expect(top.b).toEqual({ index: 0, ms: -250, value: 1 });
  expect(top.difference).toBe(2);
  expect(early.a.value).toBeNull();
  expect(early.b.value).toBe(1);
  expect(early.difference).toBeNull();
  expect(hit.difference).toBe(0.75);
  expect(hit.a.value).toBe(0);
  expect(fraction(-1, sheet)).toBe(0);
  expect(fraction(1, sheet)).toBe(1);
  expect(JSON.stringify(sheet)).not.toMatch(/private|calibration|values|times/);
});

it('handles equal readings, gaps and finite endpoints with an unrepresentable difference', () => {
  const same = eventSheet(a, a, 'impact', 'turn', ['top']);
  expect(fraction(-1, same)).toBe(0.5);
  const empty = eventSheet(a, a, 'top', 'turn', ['early']);
  expect(empty.domain).toBeNull();
  const extreme = (v: number) => ({
    ...a, channels: new Map([['turn', { ...a.channels.get('turn')!, values: [v, null, 0, 1] }]]),
  });
  const result = eventSheet(extreme(-1e308), extreme(1e308), 'top', 'turn', ['top']);
  expect(result.rows[0].difference).toBeNull();
  expect(fraction(1e308, result)).toBe(1);
  expect(fraction(0, result)).toBe(0.5);
});

it('rejects a missing anchor, incompatibility, unknown events and duplicate selections', () => {
  expect(() => eventSheet(a, b, '?', 'turn', ['top'])).toThrow();
  expect(() => eventSheet(a, { ...b, world: 'Y-up' }, 'top', 'turn', ['top'])).toThrow();
  expect(() => eventSheet(a, b, 'top', 'bad', ['top'])).toThrow();
  for (const list of [[], ['?'], ['top', 'top'], Array(11).fill('top')])
    expect(() => eventSheet(a, b, 'top', 'turn', list)).toThrow();
});
