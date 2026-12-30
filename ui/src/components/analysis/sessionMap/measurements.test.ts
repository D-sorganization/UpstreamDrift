import { describe, expect, it } from 'vitest';
import { parseClip } from '../traceReview/traceSamples';
import { contrastMap, readAttempts, type Settings } from './measurements';

const example = (values: (number | null)[], time = [0, 0.02, 0.04]) => ({
  times: time,
  channels: { elbow: { values, unit: 'deg', definition: 'Included angle', frame: 'right arm' } },
  provenance: { source: 'optical', calibration_id: 'lab', world_frame: 'Z up', convention: 'test' },
  events: { impact: 1 },
});
const reference = parseClip(example([20, 21, 22]));
const settings: Settings = { channel: 'elbow', event: 'impact', step: 20, tolerance: 5 };

describe('Event-aligned trial rows', () => {
  it('uses each clip clock, supports signed differences and preserves null readings', () => {
    const clip = parseClip(example([24, null, 19], [8, 8.019, 8.039]));
    const result = contrastMap(reference, [{ clip }], settings);
    expect(result.offsets).toEqual([-100, -80, -60, -40, -20, 0, 20, 40, 60, 80, 100]);
    const row = result.rows[0];
    expect(row.cells[4].delta).toBeNull(); // reference instant precedes the attempt
    expect(row.cells[5].reason).toMatch(/missing/i);
    expect(row.cells[6].delta).toBe(-3);
    expect(row.cells[6].attempt?.ms).toBeCloseTo(20);
    expect(result.limit).toBe(3);
    expect(result.support).toEqual([0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]);
  });

  it('retains two actual sample times and checks their separation independently', () => {
    const a = parseClip(example([12, 13, 14, 15], [0, 0.02, 0.036, 0.08]));
    const b = parseClip(example([25, 26, 27, 28], [0, 0.02, 0.044, 0.08]));
    const { rows } = contrastMap(a, [{ clip: b }], settings);
    expect(rows[0].cells[6].reference?.ms).toBeCloseTo(16);
    expect(rows[0].cells[6].attempt?.ms).toBeCloseTo(24);
    expect(rows[0].cells[6].delta).toBeNull();
    expect(rows[0].cells[6].reason).toMatch(/apart/i);
    expect(rows[0].cells[5].delta).toBe(13);
  });

  it('keeps the earlier gap on a tie and does not extend the recording', () => {
    const clip = parseClip(example([2, 3, null, 5], [0, 0.02, 0.035, 0.045]));
    const row = contrastMap(reference, [{ clip }], settings).rows[0];
    expect(row.cells[6].attempt?.ms).toBeCloseTo(15);
    expect(row.cells[6].delta).toBeNull();
    expect(row.cells[0].reason).toMatch(/outside/i);
    expect(row.cells[4].delta).toBe(-18);
  });

  it('preserves exclusions in file order and never computes incompatible differences', () => {
    const other = parseClip(example([5, 7, 9]));
    const rows = contrastMap(
      reference,
      [
        { error: 'unreadable' },
        { clip: { ...other, world: 'other' } },
        { clip: { ...other, events: new Map() } },
        { clip: other },
      ],
      settings,
    ).rows;
    expect(rows.map((row) => row.reason)).toEqual([
      'unreadable',
      expect.stringMatching(/channel/i),
      expect.stringMatching(/event/i),
      null,
    ]);
    expect(rows.slice(0, 3).every((row) => row.cells.every((c) => c.delta === null))).toBe(true);
    expect(rows[3].cells[5].delta).toBe(-14);
  });

  it('admits tiny clock rounding only, handles all-zero and overflowing comparisons', () => {
    const clip = parseClip(example([20, 21, 22], [3, 3.02, 3.04]));
    const out = contrastMap(reference, [{ clip }], { ...settings, tolerance: 0 });
    expect(out.limit).toBe(0);
    expect(out.support.slice(4, 7)).toEqual([1, 1, 1]);
    const huge = parseClip(example([0, 1e308, 0]));
    const row = contrastMap(huge, [{ clip: parseClip(example([0, -1e308, 0])) }], settings).rows[0];
    expect(row.cells[5].delta).toBeNull();
  });

  it('bounds sampling grids and refuses absent reference selections', () => {
    for (const invalid of [
      { channel: 'none' },
      { event: 'none' },
      { step: 0 },
      { tolerance: -2 },
      { tolerance: 10 },
      { step: NaN },
    ]) {
      expect(() => contrastMap(reference, [], { ...settings, ...invalid })).toThrow(RangeError);
    }
  });
});

it('separates file errors from a rejected batch and checks capacity before reading', async () => {
  const good = new File([JSON.stringify(example([3, 4, 5]))], 'private.json');
  const files = await readAttempts([new File(['bad'], 'private2.json'), good]);
  expect(files[0].error).toMatch(/invalid/i);
  expect(files[1].clip?.events.get('impact')).toBe(1);
  await expect(readAttempts(Array(31).fill(good))).rejects.toThrow(/30/);
  const large = new File([], 'sample.json');
  Object.defineProperty(large, 'size', { value: 17 * 1024 ** 2 });
  await expect(readAttempts([large])).rejects.toThrow(/16 MiB/);
});
