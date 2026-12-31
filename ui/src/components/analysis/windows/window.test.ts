import { it, expect } from 'vitest';
import { inspect, bounds, extent, plot, nearest, type Row } from './window';

const axes = ['speed', 'carry'] as const;
const input: Row[] = [
  { speed: 0, carry: 101, club: 'A' },
  { speed: 3, carry: 100, club: 'B' },
  { speed: 1, carry: 106, club: 'A' },
  { speed: NaN, carry: 102, club: 'A' },
  { speed: 1, carry: 'n/a', club: 'A' },
  { speed: 1, carry: 103, observation_kind: 'aggregate', club: 'A' },
  { speed: 2, carry: 103, club: 'A' },
];

it('scores inclusive pairs inside one group and preserves original analysis row numbers', () => {
  const study = inspect(input, axes, { field: 'club', value: 'A' }, [0, 1, 101, 106]);
  expect(study.total).toBe(6);
  expect(study.hits).toBe(2);
  expect(study.points.map((p) => p.row)).toEqual([1, 3, 7]);
  expect(study.skipped.map((r) => [r.row, r.reason])).toEqual([
    [4, 'missing X'],
    [5, 'missing Y'],
    [6, 'not a shot'],
  ]);
  expect(study.points.map((p) => p.hit)).toEqual([true, true, false]);
});
it('keeps unknown results unknown, including empty or partial bounds', () => {
  expect(bounds(['', '', '', ''])).toBeNull();
  expect(() => bounds(['', '0', '1', '2'])).toThrow();
  expect(() => bounds(['10', '2', '1', '2'])).toThrow();
  expect(() => bounds(['1', '1', '1', '1'])).toThrow();
  expect(() => bounds(['0', '1', '2', '1e999'])).toThrow();
  const all = inspect(input, axes, null, null);
  expect(all.hits).toBeNull();
  expect(all.points.every((p) => p.hit === null)).toBe(true);
  const none = inspect([{ speed: null, carry: Infinity }], axes, null, [0, 1, 0, 1]);
  expect(none.hits).toBeNull();
  expect(none.skipped[0].reason).toBe('missing X and Y');
});
it('prevents cross-device pooling and rejects invalid axes', () => {
  const rows = input.map((r, i) => ({ ...r, monitor_vendor: i % 2 ? 'z' : 'y' }));
  expect(() => inspect(rows, axes, null, null)).toThrow(/monitor_vendor/);
  expect(inspect(rows, axes, { field: 'monitor_vendor', value: 'z' }, null).total).toBe(3);
  expect(() => inspect(input, ['carry', 'carry'], null, null)).toThrow();
  expect(() => inspect(input, axes, null, [0, 1, Infinity, 2])).toThrow();
});
it('uses distinct category keys, including missing names', () => {
  const a = [1, '1', null].map((club) => ({ club, speed: 1, carry: 1 }));
  expect(inspect(a, axes, { field: 'club', value: 1 }, null).points[0].row).toBe(1);
  expect(inspect(a, axes, { field: 'club', value: '1' }, null).points[0].row).toBe(2);
  expect(inspect(a, axes, { field: 'club', value: null }, null).points[0].row).toBe(3);
});
it('fits exact and central ranges and never edits off-scale values or counts', () => {
  const rows = Array.from({ length: 101 }, (_, i) => ({
    speed: i,
    carry: i === 100 ? 12857 : i * 2,
  }));
  const review = inspect(rows, axes, null, [0, 100, 0, 200]);
  const before = JSON.stringify(review);
  expect(
    extent(
      rows.map((r) => r.carry),
      true,
    ),
  ).toEqual([10, 190]);
  const p = plot(review.points, true);
  expect(p.outside).toBe(10);
  expect(p.dots[100]).toMatchObject({ x: 1, y: 1, off: true, row: 101 });
  expect(nearest(p.dots, 0.5, 0.5)?.row).toBe(51);
  expect(plot(review.points, false).outside).toBe(0);
  expect(JSON.stringify(review)).toBe(before);
});
it('avoids collapse for ties, tiny groups, negatives and identical points', () => {
  expect(extent([1, 2], true)).toEqual([1, 2]);
  expect(extent([-1, -1, -1], true)[0]).toBeLessThan(-1);
  expect(() => extent([], true)).toThrow();
  const tied = inspect(Array(50).fill({ speed: 1, carry: 3 }), axes, null, null);
  const p = plot(tied.points, true);
  expect(p.dots.every((d) => d.x === 0.5 && d.y === 0.5 && !d.off)).toBe(true);
  expect(nearest(p.dots, 0.5, 0.5)?.row).toBe(1);
  expect(nearest([], 0, 0)).toBeUndefined();
});

it('links local evidence to its table without copying coordinates or group labels', async () => {
  const { receipt } = await import('./receipt');
  const rows = input.map((r) => ({ ...r, club: 'Sensitive label' }));
  const group = { field: 'club', value: 'Sensitive label' };
  const limits: [number, number, number, number] = [0, 1, 101, 106];
  const study = inspect(rows, axes, group, limits);
  const options = { axes, source: 'Treated', target: limits, group, central: false };
  const result = await receipt(rows, study, options);
  expect(result.tableSha256).toMatch(/^[a-f0-9]{64}$/);
  expect(result.tableSha256).not.toEqual(
    (await receipt([...rows].reverse(), study, options)).tableSha256,
  );
  expect(result.scored).toHaveLength(4);
  expect(result.scored[0]).toEqual({ row: 1, hit: true, offScale: false });
  expect(JSON.stringify(result)).not.toContain('Sensitive label');
  expect(JSON.stringify(result)).not.toContain('"x":');
  expect(result.skipped).toHaveLength(3);
});
