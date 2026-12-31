import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { fireEvent, screen } from '@testing-library/react';
import { mountPortfolio } from '../../../../../src/shared/python/reporting/swing_report/portfolio.mjs';
import page from './fixtures/portfolioPage.json';

let root: HTMLElement;
let unmount: () => void;

const button = (name: string) => screen.getByRole('button', { name });
const tab = (name: string) => fireEvent.click(screen.getByRole('tab', { name }));
const open = (name: RegExp) => fireEvent.click(screen.getByRole('link', { name }));

function mount(data: object = page, links = false) {
  unmount = mountPortfolio(root, data, { links });
}

beforeEach(() => {
  root = document.body.appendChild(document.createElement('div'));
});

afterEach(() => {
  unmount();
  root.remove();
  window.location.hash = '';
});

describe('portfolio hub', () => {
  it('links every swing and keeps the address of its host', () => {
    mount();
    const links = screen.getAllByRole('link').map((a) => a.getAttribute('href'));
    expect(links).toEqual(['#swing/swing-1', '#swing/swing-2', '#compare/1', '#compare/2']);
    open(/^Before/);
    expect(window.location.hash).toBe('');
    open(/Portfolio/);
    expect(screen.getByText('Swing Cards')).toBeVisible();
  });

  it('opens a swing from the address of the offline page', () => {
    window.location.hash = '#swing/swing-2';
    mount(page, true);
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('After');
  });

  it('shows the hub for an address it does not know', () => {
    window.location.hash = '#swing/%';
    mount(page, true);
    expect(screen.getByText('Swing Cards')).toBeVisible();
  });

  it('shows labels as text and removes everything on unmount', () => {
    const title = '<img src=x onerror=alert(1)>';
    mount({ ...page, title });
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent(title);
    expect(root.querySelector('img')).toBeNull();
    unmount();
    expect(root).toBeEmptyDOMElement();
  });
});

describe('swing page', () => {
  beforeEach(() => {
    mount();
    open(/^Before/);
  });

  it('shows the peak order in each sequence convention', () => {
    expect(screen.getByText('Peak Order: Consistent')).toBeVisible();
    const orders = [...root.querySelectorAll('.sp-orders li')].map((li) => li.textContent);
    expect(orders).toHaveLength(3);
    expect(orders).toContain('(d) Swing Plane (FSP Normal): Pelvis → Thorax → Lead Arm → Club');
  });

  it('opens on the swing plane and switches to Global Z with one click', () => {
    expect(screen.getByRole('rowheader', { name: 'Swing Plane (FSP Normal) · Club · Peak Speed' })).toBeVisible();
    fireEvent.click(button('(b) Global Z'));
    expect(button('(b) Global Z')).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByRole('rowheader', { name: 'Global Z · Club · Peak Speed' })).toBeVisible();
    expect(screen.queryByRole('rowheader', { name: /^Swing Plane/ })).toBeNull();
  });

  it('keeps axial roll out of the sequence', () => {
    fireEvent.click(button('(c) Axial Roll'));
    expect(screen.getByText(/Not a sequence measure/)).toBeVisible();
    expect(screen.queryByRole('rowheader', { name: /Pelvis/ })).toBeNull();
  });

  it('gives each wrist angle its coaching and ISB names', () => {
    tab('Wrists');
    expect(screen.getByText(/Bow \(\+\) \/ Cup \(-\).*ISB:/)).toBeVisible();
  });

  it('moves between tabs with the arrow keys', () => {
    fireEvent.keyDown(screen.getByRole('tab', { name: 'Kinematic Sequence' }), { key: 'ArrowLeft' });
    expect(screen.getByRole('tab', { name: 'All Metrics' })).toHaveFocus();
    expect(screen.getByRole('table', { name: 'All Metrics' })).toBeVisible();
  });

  it('lists every metric with its source, or the reason it is missing', () => {
    tab('All Metrics');
    const name = 'Swing Plane (FSP Normal) · Club · Peak Speed';
    expect(screen.getByRole('row', { name: new RegExp(name.replace(/[()]/g, '\\$&')) })).toHaveTextContent(/deg\/s.*Measured/);
    const metrics = Object.keys(page.reports[0].report.manifest!.metrics).length;
    expect(screen.getAllByRole('rowheader')).toHaveLength(metrics + 2);
    open(/Portfolio/);
    open(/^After/);
    tab('Shaft');
    expect(screen.getAllByText('Not available: No flexible-shaft fit was supplied')).toHaveLength(2);
  });
});

describe('impact-aligned comparison', () => {
  it('omits units for invalid ranges and keeps them for valid comparisons', () => {
    const data = structuredClone(page);
    const { metrics, events } = data.comparisons[0].result;
    Object.assign(metrics[0], { bounds: [4, 2] });
    Object.assign(events[0], { bounds_ms: [null, 8] });
    mount(data);
    open(/After minus Before/);
    for (const name of ['Metric Differences', 'Event Timing (ms)']) {
      const rows = screen.getByRole('table', { name }).querySelectorAll('tbody tr');
      expect(rows[0].children[4]).toHaveTextContent(/^—$/);
      expect(rows[1].children[4]).toHaveTextContent(/ to .* (deg\/s|ms)$/);
    }
  });

  it('opens an event table and scrubs the two elapsed clocks together', () => {
    mount();
    open(/After minus Before/);
    expect(screen.getByRole('table', { name: 'Event Timing (ms)' })).toHaveTextContent('Impact');
    const slider = screen.getByRole('slider');
    expect(slider).toHaveValue('11');
    fireEvent.input(slider, { target: { value: '10' } });
    expect(root.querySelector('output')).toHaveTextContent('-100 ms');
    fireEvent.click(button('Impact'));
    expect(slider).toHaveValue('11');
    expect(root.querySelector('output')).toHaveTextContent('Within Uncertainty');
    open(/Portfolio/);
    expect(screen.queryByRole('slider')).toBeNull();
  });

  it('renders event-only reference data without inventing curves', () => {
    window.location.hash = '#compare/2';
    mount(page, true);
    expect(screen.queryByRole('slider')).toBeNull();
    expect(screen.getByText(/^Event values only/i)).toBeVisible();
    expect(screen.getByRole('table', { name: 'Metric Differences' })).toBeVisible();
  });
});

describe('unavailable portfolio readings', () => {
  it.each(['constructor', 'toString', '__proto__', null])('ignores inherited labels for %s', (key) => {
    const data = structuredClone(page);
    const report = data.reports[0].report;
    Object.assign(report.sequence_order!, { check: key });
    Object.assign(report.manifest!.metrics.sequence_fsp_normal_club_peak_speed, { provenance: key });
    mount(data);
    open(/^Before/);
    expect(root).toHaveTextContent('Peak Order Not Reported');
    expect(root).toHaveTextContent('Unknown Source');
    expect(root).not.toHaveTextContent('native code');
  });

  it('shows reasons for null values, missing shaft data and malformed channels', () => {
    const data = structuredClone(page);
    const manifest = data.reports[0].report.manifest!;
    Object.assign(manifest, { shaft: null });
    Object.assign(manifest.metrics, {
      sequence_fsp_normal_club_peak_speed: { value: null, detail: 'Occluded' },
      x_factor_cardan_axial_top: null,
      lead_flexion_impact: 3,
    });
    mount(data);
    expect(screen.getByText('Occluded')).toBeVisible();
    open(/^Before/);
    tab('All Metrics');
    expect(screen.getByText('Not available: Occluded')).toBeVisible();
    expect(screen.getAllByText('Not available: Not reported').length).toBeGreaterThanOrEqual(4);
  });

  it.each([null, {}, [1], [4, 2], [NaN, 1], [1, Infinity]].map((bounds) => ({ bounds })))(
    'does not display invalid limits $bounds',
    ({ bounds }) => {
      const data = structuredClone(page);
      Object.assign(data.reports[0].report.manifest!.metrics.sequence_fsp_normal_club_peak_speed, { bounds });
      mount(data);
      open(/^Before/);
      const name = 'Swing Plane (FSP Normal) · Club · Peak Speed';
      expect(screen.getByRole('rowheader', { name }).parentElement?.children[2]).toHaveTextContent(/^—$/);
    },
  );
});

describe('missing swing data', () => {
  it('opens a swing with no manifest', () => {
    const data = structuredClone(page);
    Object.assign(data.reports[0].report, { manifest: null });
    mount(data);
    open(/^Before/);
    expect(screen.getByText('Handedness Not Reported')).toBeVisible();
  });

  it('omits jumps and units for missing event times', () => {
    const data = structuredClone(page);
    Object.assign(data.comparisons[0].result.events[0], { baseline_ms: null });
    mount(data);
    open(/After minus Before/);
    expect(screen.queryByRole('button', { name: 'Address' })).toBeNull();
    const table = screen.getByRole('table', { name: 'Event Timing (ms)' });
    expect(table.querySelector('tbody tr')?.children[1]).toHaveTextContent(/^—$/);
  });
});
