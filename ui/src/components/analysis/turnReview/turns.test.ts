import { describe, it, expect } from 'vitest';
import { turnFixture } from './turn.fixture';
import { parseTurnBlock } from './turns';

describe('turn_block/v1', () => {
  it('keeps source labels, independent maxima, names and both methods', () => {
    const data = turnFixture();
    data.markers.pelvis.filled_marker_frames = 5;
    const parsed = parseTurnBlock(data);
    expect(parsed.markers?.pelvis.points).toEqual(['WaistLeft', 'WaistRight']);
    expect(parsed.markers?.pelvis.filled_marker_frames).toBe(5);
    expect(parsed.model?.source).toBe('example_fk');
    expect(parsed.markers?.x_factor.max_backswing_deg).toBe(59);
    expect(parsed.markers?.x_factor_shoulder_girdle.top_deg).toBe(61);
    expect(parsed.event_times_s.impact).toBe(1.24);
  });

  it('preserves a gap in a partial trace when there is no model', () => {
    const data = turnFixture();
    Object.assign(data.markers.x_factor, { status: 'partial', top_deg: null, valid_fraction: 0.8 });
    const parsed = parseTurnBlock({ ...data, model: null });
    expect(parsed.markers?.x_factor.top_deg).toBeNull();
    expect(parsed.model).toBeNull();
  });

  it.each([
    { schema: 'turn_block/v2' },
    { markers: null, model: null },
    { model: {} },
    { event_times_s: { address: 1, top: 0, impact: 2 } },
    { event_times_s: { address: NaN, top: 0, impact: 1 } },
    { unavailable_reason: 'missing markers' },
  ])('rejects a malformed block %o', (patch) => {
    expect(() => parseTurnBlock({ ...turnFixture(), ...patch })).toThrow();
  });

  it.each([
    { status: 'unavailable', reason: 'missing' },
    { status: 'suspect' },
    { top_deg: NaN },
    { address_deg: '0' },
    { impact_deg: Infinity },
    { max_backswing_deg: false },
    { top_deg: undefined },
    { points: ['left'] },
    { valid_fraction: 2 },
    { filled_marker_frames: -2 },
    { filled_marker_frames: 1.1 },
  ])('rejects an ambiguous turn line %o', (patch) => {
    const data = turnFixture();
    Object.assign(data.model.pelvis, patch);
    expect(() => parseTurnBlock(data)).toThrow();
  });
});

it.each([null, 29])(
  'refuses a displayed separation that conflicts with the underlying event lines (%s)',
  (value) => {
    const data = turnFixture();
    data.model.pelvis.impact_deg = value;
    expect(() => parseTurnBlock(data)).toThrow(/separation/i);
  },
);
