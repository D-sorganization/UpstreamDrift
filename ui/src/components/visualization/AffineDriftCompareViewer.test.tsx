import { describe, it, expect, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { AffineDriftCompareViewer } from './AffineDriftCompareViewer';
import type { AffineDriftCompareData } from './AffineDriftCompareViewer';
import fixtureData from './fixtures/affineDriftCompare.v1.json';

const cloneFixture = () => structuredClone(fixtureData) as unknown as AffineDriftCompareData;

function expectRejected(data: unknown, matcher: RegExp) {
  const spy = vi.spyOn(console, 'error').mockImplementation(() => {});
  try {
    expect(() => render(<AffineDriftCompareViewer data={data} />)).toThrow(matcher);
  } finally {
    spy.mockRestore();
  }
}

describe('AffineDriftCompareViewer', () => {
  it('parses the versioned affinedrift_compare.v1 fixture and renders run labels and units', () => {
    expect(fixtureData.schema_version).toBe('affinedrift_compare.v1');
    expect(fixtureData.runs.map((r) => r.id)).toEqual(['coupled_trunk', 'free_trunk']);
    expect(fixtureData.units).toEqual({ angle: 'deg', time: 's', position: 'm' });

    render(<AffineDriftCompareViewer data={fixtureData} />);
    expect(screen.getByText(fixtureData.title)).toBeInTheDocument();
    expect(screen.getByText(/Units: angle \(deg\), time \(s\), position \(m\)/)).toBeInTheDocument();
  });

  it('rejects invalid schema_version in fixture parser', () => {
    const spy = vi.spyOn(console, 'error').mockImplementation(() => {});
    expect(() =>
      render(<AffineDriftCompareViewer data={{ ...fixtureData, schema_version: 'wrong.v0' }} />),
    ).toThrow(/schema_version/i);
    spy.mockRestore();
  });

  it('rejects a trunk_angle_deg series shorter than time_s instead of zero-filling', () => {
    const bad = cloneFixture();
    bad.runs[0].trunk_angle_deg = bad.runs[0].trunk_angle_deg.slice(0, -1);
    expectRejected(bad, /trunk_angle_deg/);
  });

  it('rejects a marker frame_index outside the time_s range', () => {
    const bad = cloneFixture();
    bad.markers.impact.frame_index = bad.time_s.length;
    expectRejected(bad, /frame_index/);
  });

  it('rejects a frame missing a joint that skeleton_bones references', () => {
    const bad = cloneFixture();
    delete (bad.runs[1].frames[4] as Record<string, unknown>)['lead_wrist'];
    expectRejected(bad, /lead_wrist/);
  });

  it('rejects a non-finite trunk angle instead of rendering NaN geometry', () => {
    const bad = cloneFixture();
    bad.runs[0].trunk_angle_deg[3] = Number.NaN;
    expectRejected(bad, /finite/i);
  });

  it('renders synchronized SVG skeletons and aligned trunk-angle traces', () => {
    render(<AffineDriftCompareViewer />);

    expect(screen.getByTestId('skeleton-overlay-svg')).toBeInTheDocument();
    expect(screen.getByTestId('skeleton-run-coupled_trunk')).toBeInTheDocument();
    expect(screen.getByTestId('skeleton-run-free_trunk')).toBeInTheDocument();
    expect(screen.getByTestId('trunk-trace-svg')).toBeInTheDocument();
    expect(screen.getByTestId('trace-line-coupled_trunk')).toBeInTheDocument();
    expect(screen.getByTestId('trace-line-free_trunk')).toBeInTheDocument();
    expect(screen.getByTestId('trace-cursor')).toBeInTheDocument();
  });

  it('jumps to Top of Swing and Impact and updates active frame and impact delta readout', () => {
    render(<AffineDriftCompareViewer />);

    const slider = screen.getByRole('slider', { name: /frame scrub/i });
    const topBtn = screen.getByRole('button', { name: /top of swing/i });
    const impactBtn = screen.getByRole('button', { name: /impact/i });

    fireEvent.click(topBtn);
    expect(slider).toHaveValue(String(fixtureData.markers.top_of_swing.frame_index));

    fireEvent.click(impactBtn);
    expect(slider).toHaveValue(String(fixtureData.markers.impact.frame_index));

    const deltaCard = screen.getByTestId('impact-delta-readout');
    expect(deltaCard).toHaveTextContent('Free Trunk');
    expect(deltaCard).toHaveTextContent('9.4 deg');
  });

  it('scrubs synchronized frames via the range slider', () => {
    render(<AffineDriftCompareViewer />);
    const slider = screen.getByRole('slider', { name: /frame scrub/i });

    fireEvent.change(slider, { target: { value: '1' } });
    expect(slider).toHaveValue('1');
    expect(screen.getByTestId('active-time-readout')).toHaveTextContent(
      `${fixtureData.time_s[1].toFixed(2)} s`,
    );
  });
});
