import { describe, expect, it } from 'vitest';
import { render, screen, fireEvent, within } from '@testing-library/react';
import { TurnInspector } from './TurnInspector';
import { turnFixture } from './turn.fixture';

describe('event turn inspector', () => {
  it('changes both projections and the signed values at the selected event', () => {
    const turn = turnFixture();
    turn.model.pelvis.top_deg = 51;
    turn.model.x_factor.top_deg = 38;
    turn.model.x_factor_shoulder_girdle.top_deg = 50;
    render(<TurnInspector receipt={{ turn, qualification: 'Example only' }} />);
    expect(screen.getByText('Example only')).toBeInTheDocument();
    const a = within(screen.getByRole('group', { name: 'Capture markers' }));
    const b = within(screen.getByRole('group', { name: 'Model reconstruction' }));
    expect(a.getByText('49.0°')).toBeInTheDocument();
    expect(b.getByText('38.0°')).toBeInTheDocument();
    expect(a.getByRole('img')).toHaveAccessibleName(/Pelvis 40.0°.*Upper trunk 89.0°/i);
    expect(a.getByRole('img').querySelector('[data-line="pelvis"]')).toHaveAttribute(
      'transform',
      'rotate(40)',
    );
    expect(b.getByText('example_fk')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Shoulder girdle' }));
    expect(a.getByText('61.0°')).toBeInTheDocument();
    expect(b.getByText('50.0°')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Impact estimate' }));
    expect(a.getByText('37.0°')).toBeInTheDocument();
    expect(a.getByRole('img')).toHaveAccessibleName(/Pelvis −42.0°.*Shoulder girdle −5.0°/i);
    expect(screen.getByText(/1.240 s/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Address' }));
    expect(a.getAllByText('0.0°').length).toBeGreaterThanOrEqual(3);
  });
  it('marks interpolation and gaps without introducing placeholder angles', () => {
    const data = turnFixture();
    data.markers.pelvis.filled_marker_frames = 4;
    Object.assign(data.markers.upper_trunk, { status: 'partial', top_deg: null, valid_fraction: 0.75 });
    Object.assign(data.markers.x_factor, { status: 'partial', top_deg: null });
    render(<TurnInspector receipt={{ turn: { ...data, model: null } }} />);
    expect(screen.getByText(/4 filled marker samples/i)).toBeInTheDocument();
    expect(screen.getByText(/75.*% valid/)).toBeInTheDocument();
    expect(screen.getByText(/BackLeft.*BackRight/)).toBeInTheDocument();
    expect(screen.getByText(/No model reconstruction/i)).toBeInTheDocument();
    expect(screen.getAllByRole('img')).toHaveLength(1);
    expect(screen.getByRole('img').querySelector('[data-line="upper_trunk"]')).toBeNull();
    expect(screen.queryByText('0.0°')).toBeNull();
    expect(screen.getAllByText('Unavailable').length).toBeGreaterThanOrEqual(2);
  });
  it('keeps maxima in separate text and never draws a composite peak pose', () => {
    render(<TurnInspector receipt={{ turn: turnFixture() }} />);
    expect(screen.getAllByText(/Independent maxima/i)).toHaveLength(2);
    expect(screen.getAllByText('59.0°')).toHaveLength(2);
    expect(screen.getAllByRole('img')).toHaveLength(2);
    expect(screen.queryByRole('button', { name: /peak|max/i })).toBeNull();
  });
  it.each([
    undefined,
    { turn: {} },
    { turn: { schema: 'turn_block/v1', unavailable_reason: 'Missing marker tracks' } },
  ])('preserves runs without usable turn data', (receipt) => {
    render(<TurnInspector receipt={receipt} />);
    expect(screen.getByText(/turn.*unavailable/i)).toBeInTheDocument();
    expect(screen.queryByRole('img')).toBeNull();
  });
});

it.each([
  [49, 1],
  [-26, 0],
  [0, null],
  [null, null],
] as const)('uses the reported signed separation for the arc, including %s', (split, sweep) => {
  const data = turnFixture();
  data.markers.x_factor.top_deg = split;
  if (split !== null) data.markers.upper_trunk.top_deg = 40 + split;
  render(<TurnInspector receipt={{ turn: { ...data, model: null } }} />);
  const sector = screen.getByRole('img').querySelector('[data-line="separation"]');
  if (sweep === null) expect(sector).toBeNull();
  else {
    expect(sector).toHaveAttribute('transform', 'rotate(40)');
    expect(sector?.getAttribute('d')).toContain(` 0 0 ${sweep} `);
  }
});
