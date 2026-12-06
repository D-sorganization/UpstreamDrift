/**
 * Analysis Tools mounts the dynamic ISP ribbon, MacKenzie force arrows,
 * and the live readout (#16020).
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import fixtures from '../components/visualization/fixtures/ispDynamicFixtures.v1.json';
import { AnalysisToolsPage } from './AnalysisTools';

vi.mock('@react-three/fiber', () => ({
  Canvas: ({ children }: { children: React.ReactNode }) => (
    <div data-testid="isp-canvas-mock">{children}</div>
  ),
}));
vi.mock('@react-three/drei', () => ({
  OrbitControls: () => null,
  Line: () => <div data-testid="isp-line-mock" />,
}));
// plateImportForm.ts shadows PlateImportForm.tsx on case-insensitive
// filesystems, so the page's ground-reaction child is not this test's subject.
vi.mock('@/components/analysis/GroundReactionCharts', () => ({
  GroundReactionCharts: () => <div data-testid="ground-reaction-charts" />,
}));

const gapsScene = (fixtures as { invalidGaps: object }).invalidGaps;

const okEmpty = () =>
  Promise.resolve({
    ok: true,
    json: async () => ({}),
    blob: async () => new Blob([]),
  });

function sceneFile(payload: unknown, name = 'scene.json'): File {
  return new File([JSON.stringify(payload)], name, { type: 'application/json' });
}

function setFrame(index: number): void {
  fireEvent.change(screen.getByTestId('isp-frame-slider'), {
    target: { value: String(index) },
  });
}

describe('AnalysisToolsPage dynamic ISP ribbon (#16020)', () => {
  beforeEach(() => {
    vi.stubGlobal('fetch', vi.fn().mockImplementation(okEmpty));
  });

  it('stays unavailable and draws no ribbon or force arrows before a scene is loaded', () => {
    render(<AnalysisToolsPage />);
    expect(screen.getByTestId('isp-dynamic-panel')).toBeInTheDocument();
    expect(screen.getByTestId('isp-scene-unavailable')).toHaveTextContent(/unavailable/i);
    expect(document.querySelectorAll('[data-isp-ribbon-segment]')).toHaveLength(0);
    expect(document.querySelectorAll('[data-isp-arrow]')).toHaveLength(0);
  });

  it('draws the ribbon, MacKenzie arrows, and a readout that follows the frame', async () => {
    const user = userEvent.setup();
    render(<AnalysisToolsPage />);
    await user.upload(screen.getByTestId('isp-scene-file'), sceneFile(gapsScene));

    await waitFor(() => {
      expect(document.querySelectorAll('[data-isp-ribbon-segment]').length).toBeGreaterThan(0);
    });
    expect(document.querySelector('[data-isp-arrow="F_s"]')).toBeTruthy();
    expect(document.querySelector('[data-isp-arrow="F_t"]')).toBeTruthy();
    expect(document.querySelector('[data-isp-arrow="F_n"]')).toBeTruthy();
    expect(screen.getByTestId('isp-status-badge')).toHaveTextContent('valid');
    expect(screen.getByTestId('isp-readout-panel')).toHaveTextContent('95.0');

    setFrame(1);
    await waitFor(() => {
      expect(screen.getByTestId('isp-readout-panel')).toHaveTextContent('100.0');
    });
    expect(screen.getByTestId('isp-readout-panel')).not.toHaveTextContent('95.0');
    expect(screen.getByTestId('isp-status-badge')).toHaveTextContent('valid');
    expect(document.querySelectorAll('[data-isp-arrow]')).toHaveLength(0);
    expect(document.querySelectorAll('[data-isp-ribbon-segment]').length).toBeGreaterThan(0);

    setFrame(3);
    await waitFor(() => {
      expect(screen.getByTestId('isp-status-badge')).toHaveTextContent('invalid_gap');
    });
    expect(document.querySelectorAll('[data-isp-arrow]')).toHaveLength(0);

    await user.click(screen.getByTestId('isp-ribbon-toggle'));
    expect(document.querySelectorAll('[data-isp-ribbon-segment]')).toHaveLength(0);
    expect(document.querySelectorAll('[data-isp-arrow]')).toHaveLength(0);
  });

  it('styles the dynamic ISP panel with semantic theme tokens', () => {
    render(<AnalysisToolsPage />);
    const panel = screen.getByTestId('isp-dynamic-panel');
    const rawPalette =
      /\b(?:[a-zA-Z0-9_-]+:)*(?:bg|text|border|ring|divide)-(?:gray|blue)-\d+/;
    const rawClasses = [panel, ...panel.querySelectorAll('*')]
      .map((node) => node.getAttribute('class') ?? '')
      .filter((value) => rawPalette.test(value));
    expect(rawClasses).toEqual([]);
    expect(panel.className).toContain('bg-surface');
    expect(panel.className).toContain('border-token-border');
  });

  it('refuses a payload that does not declare the ISP view contract', async () => {
    const user = userEvent.setup();
    render(<AnalysisToolsPage />);
    await user.upload(
      screen.getByTestId('isp-scene-file'),
      sceneFile({ schema_version: 'isp_scene.v1', frames: [] }),
    );
    await waitFor(() => {
      expect(screen.getByTestId('isp-scene-unavailable')).toBeInTheDocument();
    });
    expect(screen.getByTestId('isp-scene-unavailable')).toHaveTextContent(/unavailable/i);
    expect(document.querySelectorAll('[data-isp-ribbon-segment]')).toHaveLength(0);
    expect(document.querySelectorAll('[data-isp-arrow]')).toHaveLength(0);
  });
});
