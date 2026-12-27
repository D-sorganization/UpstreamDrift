import { describe, expect, it } from 'vitest';
import { impactExplorerHref, type ImpactParametersResponse } from '@/api/impactParameters';
import { readReference, directions, ray } from './reference';

const card: ImpactParametersResponse = {
  available: true,
  run_id: 'private-run',
  engine: 'lab',
  units: 'mph',
  frame: { handedness: 'left', target_dir: [1, 0, 0], ball_m: [5, 23, 41] },
  impact_time_source: 'peak_clubhead_speed',
  rows: [
    { key: 'clubhead_speed', value: 109.8, unit: 'mph', label: 'Speed' },
    { key: 'attack_angle_deg', value: -3.6, unit: 'deg', label: 'Attack' },
    { key: 'club_path_deg', value: 5, unit: 'deg', label: 'Path' },
    { key: 'face_angle_deg', value: 3, unit: 'deg', label: 'Face' },
    { key: 'face_to_path_deg', value: -2, unit: 'deg', label: 'Face to path' },
    { key: 'dynamic_loft_deg', value: 13, unit: 'deg', label: 'Loft' },
    { key: 'spin_loft_deg', value: 16.7, unit: 'deg', label: 'Spin loft' },
    { key: 'smash_factor', value: null, unit: '', label: 'Smash' },
  ],
};

function read(data = card) {
  const href = impactExplorerHref(data.rows ?? [], data);
  return readReference(new URL(href, 'https://example.test').searchParams)!;
}

describe('delivery reference', () => {
  it('carries rounded source data and convention without run identity', () => {
    const href = impactExplorerHref(card.rows!, card);
    expect(href).not.toMatch(/private-run|ball_m|smash_factor|engine/);
    expect(read()).toMatchObject({
      hand: 'left',
      heading: 90,
      speed: 109.8,
      unit: 'mph',
      event: 'peak_clubhead_speed',
      attack: -3.6,
      path: 5,
      face: 3,
      relative: -2,
      loft: 13,
      spin: 16.7,
    });
  });

  it('keeps legacy links unchanged and ignores unrelated page parameters', () => {
    expect(impactExplorerHref([])).toBe('/tools/impact-explorer');
    expect(impactExplorerHref([card.rows![0]])).toBe(
      '/tools/impact-explorer?clubhead_speed=109.800',
    );
    for (const query of ['', 'club_path_deg=2', 'delivery=unknown', 'delivery=1&delivery=1']) {
      expect(readReference(new URLSearchParams(query))).toBeNull();
    }
  });

  it('uses positive to the right in the top view for either hand', () => {
    const left = read();
    const right = read({ ...card, frame: { handedness: 'right', target_dir: [0, -1, 0] } });
    expect(right.heading).toBe(0);
    expect(directions(left, 0)).toEqual({ path: -5, face: -3, relative: 2 });
    expect(directions(right, 0)).toEqual({ path: 5, face: 3, relative: -2 });
  });

  it('rebases horizontal values about the target but preserves angular separation', () => {
    const left = read();
    expect(directions(left, 4)).toEqual({ path: -9, face: -7, relative: 2 });
    expect(directions({ ...left, path: 178, face: 176 }, 6)).toEqual({
      path: 176,
      face: 178,
      relative: 2,
    });
    expect(left.attack).toBe(-3.6);
    expect(left.path).toBe(5);
    expect(() => directions(left, NaN)).toThrow(RangeError);
    expect(() => directions(left, 11)).toThrow(RangeError);
  });

  it('withholds lateral guidance for incomplete provenance and preserves missing speed units', () => {
    const item = read({ ...card, frame: { target_dir: [0, 0, 0] }, units: 'unknown' });
    expect(directions(item, 2)).toEqual({ path: null, face: null, relative: null });
    expect(item.heading).toBeNull();
    expect(item.unit).toBeNull();
    expect(item.speed).toBeNull();
    expect(item.attack).toBe(-3.6);
  });

  it('does not transfer a row under the wrong unit or a non-finite value', () => {
    const item = read({
      ...card,
      rows: card.rows!.map((row) =>
        row.key === 'club_path_deg' ? { ...row, unit: 'rad' } : { ...row, value: Infinity },
      ),
    });
    expect(item.path).toBeNull();
    expect(item.speed).toBeNull();
    expect(item.face).toBeNull();
  });

  it.each(['', ' ', '0x12', '2.3deg', 'Infinity', 'NaN', '1e100', '181', '1&club_path_deg=2'])(
    'does not coerce an ambiguous angle %s into a reading',
    (text) => {
      const item = readReference(
        new URLSearchParams('delivery=1&hand=right&club_path_deg=' + text),
      );
      expect(item?.path).toBeNull();
    },
  );

  it('uses the geometric target heading, not the golfer, for left and right', () => {
    const [x, y] = ray('overhead', 30, 100);
    expect(x).toBeCloseTo(50);
    expect(y).toBeCloseTo(-86.60254);
    const [a, b] = ray('vertical', -30, 100);
    expect(a).toBeCloseTo(86.60254);
    expect(b).toBeCloseTo(50);
  });

  it('supports meters per second, zero angles and a descending sign', () => {
    const item = read({
      ...card,
      units: 'm/s',
      rows: [
        { key: 'clubhead_speed', value: 42, unit: 'm/s', label: 'Speed' },
        { key: 'attack_angle_deg', value: 0, unit: 'deg', label: 'Attack' },
      ],
    });
    expect(item).toMatchObject({ speed: 42, unit: 'm/s', attack: 0, face: null });
  });
});
