import { describe, it, expect } from 'vitest';
import {
  chartDomain,
  axisText,
  readLayout,
  writeLayout,
  domain,
  rangeStats,
  validLimits,
  type Layout,
} from './layout';
const deg = { values: [-24.5, null, 14.5], definition: 'Axial turn', frame: 'pelvis', unit: 'deg' };
const force = { values: [200, 500, 1100], definition: 'Foot force', frame: 'lab', unit: 'N' };
const channels = { turn: deg, 'force.z': force, ignored: { ...force, definition: 'Not selected' } };
const plot = {
  times: [0.001, 0.003, 0.007],
  source: '/home/private/source',
  channels,
  events: { top: 0.003 },
  provenance: {
    world_frame: 'Z up',
    convention: 'internal rotation',
    calibration_id: 'PRIVATE ID',
  },
};
const layout: Layout = {
  selected: ['force.z', 'turn'],
  colors: { turn: '#123456', 'force.z': '#345678', ignored: '#121212' },
  min: '-40',
  max: '40',
  showEvents: false,
  axes: [{ unit: 'N', min: '0', max: '1000' }],
};
const encoded = () => writeLayout(plot, layout);
const parsed = () => JSON.parse(encoded());
describe('portable plot layout', () => {
  it('contains only the selected display settings and no observations', () => {
    const json = encoded();
    for (const s of [
      'PRIVATE ID',
      '/home',
      'values',
      'times',
      '0.003',
      '1100',
      'ignored',
      'Not selected',
    ])
      expect(json).not.toContain(s);
    const next = {
      ...plot,
      source: 'later',
      channels: { ...channels, turn: { ...deg, values: [null, 2, 3] } },
    };
    expect(readLayout(JSON.parse(json), next)).toEqual({
      ...layout,
      colors: { turn: '#123456', 'force.z': '#345678' },
    });
  });
  it.each(['unit', 'definition', 'frame'])('protects the %s contract', (key) => {
    expect(() =>
      readLayout(parsed(), {
        ...plot,
        channels: { ...channels, turn: { ...deg, [key]: 'different' } },
      }),
    ).toThrow(/turn/);
  });
  it.each(['world_frame', 'convention'])('does not mix %s', (key) => {
    expect(() =>
      readLayout(parsed(), { ...plot, provenance: { ...plot.provenance, [key]: 'different' } }),
    ).toThrow(/convention|world/i);
  });
  it('fails for a missing channel', () => {
    expect(() => readLayout(parsed(), { ...plot, channels: { turn: deg } })).toThrow(/force.z/);
  });
  it.each([null, [], 42, false, {}, 'not a layout'])('refuses malformed documents', (bad) =>
    expect(() => readLayout(bad, plot)).toThrow(),
  );
  it.each([
    { version: 2 },
    { showEvents: 'true' },
    { channels: [] },
    { axes: 'bad' },
    { axes: [{ unit: 'm', min: '0', max: '1' }] },
    { axes: [...layout.axes, ...layout.axes] },
    { max: ' ' },
    { min: 3 },
    { min: '41' },
    { min: 'NaN' },
  ])('validates every setting %o', (patch) => {
    expect(() => readLayout({ ...parsed(), ...patch }, plot)).toThrow();
  });
  it.each([
    { color: 'red' },
    { color: 'url(external)' },
    { key: 'constructor' },
    { key: '__proto__' },
  ])('rejects unsafe or unknown colors and keys', (patch) => {
    const doc = parsed();
    Object.assign(doc.channels[0], patch);
    expect(() => readLayout(doc, plot)).toThrow();
  });
  it('rejects duplicate channels', () => {
    const doc = parsed();
    doc.channels.push(doc.channels[0]);
    expect(() => readLayout(doc, plot)).toThrow();
  });
  it('keeps clipping independent between units', () => {
    expect(domain(layout, 'N')).toEqual([0, 1000]);
    expect(domain(layout, 'deg')).toEqual([-40, 40]);
    expect(rangeStats(force.values, domain(layout, 'N'))).toEqual({
      clipped: 1,
      missing: 0,
      total: 3,
    });
    expect(rangeStats(deg.values, domain(layout, 'deg'))).toEqual({
      clipped: 0,
      missing: 1,
      total: 3,
    });
  });
  it('falls back to auto for an invalid range and rejects exporting it', () => {
    const broken = { ...layout, axes: [{ unit: 'N', min: '9', max: '2' }] };
    expect(domain(broken, 'N')).toEqual(['auto', 'auto']);
    expect(() => writeLayout(plot, broken)).toThrow();
    expect(validLimits({ min: '1e-2', max: '' })).toBe(true);
    expect(validLimits({ min: '', max: '-1e-3' })).toBe(true);
  });
});

it('keeps an exact one-sided domain when the plotter would round the manual edge outwards', () => {
  const upper = { ...layout, min: '', max: '42' };
  expect(chartDomain(upper, 'deg', plot)).toEqual([-24.5, 42]);
  const lower = { ...layout, axes: [{ unit: 'N', min: '104', max: '' }] };
  expect(chartDomain(lower, 'N', plot)).toEqual([104, 1100]);
  const allClipped = chartDomain({ ...layout, min: '', max: '-90' }, 'deg', plot);
  expect(allClipped[0]).toBeLessThan(-90);
  expect(allClipped[1]).toBe(-90);
  const onlyNull = chartDomain(upper, 'deg', {
    channels: { ...channels, turn: { ...deg, values: [null] } },
  });
  expect(onlyNull[0]).toBeLessThan(42);
  expect(onlyNull[1]).toBe(42);
});

it('keeps plot ticks compact without rounding the underlying channel or hiding small values', () => {
  expect(axisText(0.41673548633)).toEqual('0.4167');
  expect(axisText(1.8272980501392757)).toEqual('1.827');
  expect(axisText(0)).toEqual('0');
  expect(axisText(0.00000295)).toMatch(/^2.95e-6$/);
  expect(axisText(-208200000)).toMatch(/^-2.082e\+8$/);
  expect(axisText(Infinity)).toBe('');
});
