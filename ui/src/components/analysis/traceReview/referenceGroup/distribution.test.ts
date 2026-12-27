import { expect, it } from 'vitest';
import { parseClip } from '../traceSamples';
import { distribution, importGolfer, quartiles } from './distribution';

function record(value: number | null, source = 'camera', unit = 'm/s') {
  return {
    times: [0, 0.1],
    provenance: { source, world_frame: 'lab', convention: 'SI', calibration_id: 'C1' },
    events: { top: 0, impact: 1 },
    channels: {
      speed: { unit, frame: 'lab', definition: 'Grip speed', values: [0, value] },
    },
  };
}

const clip = (value: number | null, unit?: string) => parseClip(record(value, 'camera', unit));
const player = clip(8);
const group = (id: number, ...values: number[]) => ({
  id, clips: values.map((value) => clip(value)), bytes: 100,
});
const file = (n: number, source?: string) => new File([JSON.stringify(record(n, source))], 'shot.json');

it('gives every contributing golfer one vote across uneven sample counts', () => {
  const rows = [group(1, 1, 2, 3, 4, 5), group(2, 9), group(3, 13, 17)];
  const result = distribution(player, rows, 'impact', 'speed');
  expect(result.summary).toEqual({ low: 6, median: 9, high: 12 });
  expect(result.value).toBe(8);
  expect(result.used).toBe(8);
  expect(result.rows.map((r) => r.value)).toEqual([3, 9, 15]);
  expect(distribution(player, rows, 'top', 'speed').summary?.high).toBe(0);
});

it('reports unsupported clips without treating a gap as zero', () => {
  const missing = clip(4);
  missing.events.delete('impact');
  const rows = [{ id: 1, bytes: 100, clips: [missing, clip(3, 'mph'), clip(null)] }, group(2, 4)];
  const r = distribution(clip(null), rows, 'impact', 'speed');
  expect(r.value).toBeNull();
  expect(r.rows[0].values.map((v) => v.reason)).toEqual(['Missing event', 'Incompatible channel', 'Gap']);
  expect(r.used).toBe(1);
  expect(r.summary).toBeNull();
});

it('interpolates inclusive quartiles without mutating the source', () => {
  const data = [5, 1, 9, 3];
  expect(quartiles(data)).toEqual({ low: 2.5, median: 4, high: 6 });
  expect(data).toEqual([5, 1, 9, 3]);
  expect(() => quartiles([])).toThrow(RangeError);
  expect(() => quartiles([3, Infinity])).toThrow(RangeError);
});

it('rejects equivalent recordings in any batch, including the player', async () => {
  const groups = [group(1, 1)];
  await expect(importGolfer(player, groups, [file(8, 'renamed')])).rejects.toThrow(/duplicate/i);
  await expect(importGolfer(player, groups, [file(2), file(1)])).rejects.toThrow(/duplicate/i);
  await expect(importGolfer(player, groups, [file(2), file(2)])).rejects.toThrow(/duplicate/i);
  expect(groups).toHaveLength(1);
});

it('bounds reads and rejects an invalid batch as a unit', async () => {
  await expect(importGolfer(player, [], [])).rejects.toThrow(RangeError);
  await expect(importGolfer(player, [], [file(2), new File(['{'], 'x')])).rejects.toThrow();
  const huge = file(2);
  Object.defineProperty(huge, 'size', { value: 17 * 1024 * 1024 });
  await expect(importGolfer(player, [], [huge])).rejects.toThrow(/16 MiB/);
  const batch = await importGolfer(player, [], [file(2), file(3)]);
  expect(batch.clips).toHaveLength(2);
});
