import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { fireEvent, screen, within } from '@testing-library/react';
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

describe('portfolio curve playhead', () => {
  const slider = () => screen.getByRole('slider', { name: 'Swing Time' }) as HTMLInputElement;

  it('shares the measured clock across curves, tabs and conventions', () => {
    mount();
    open(/^Before/);
    expect(slider().value).toBe('1100');
    expect(slider()).toHaveAttribute('aria-valuetext', '0.0 ms from impact');
    expect(screen.getByText('Nearest Frame · 1100.0 ms')).toBeVisible();
    const impact = screen.getByRole('img', { name: 'Front Projection' }).innerHTML;
    fireEvent.click(button('Top'));
    expect(Number(slider().value)).toBeCloseTo(799.0946, 3);
    expect(screen.getByText('Nearest Frame · 800.0 ms')).toBeVisible();
    expect(screen.getByRole('img', { name: 'Front Projection' }).innerHTML).not.toBe(impact);
    fireEvent.click(button('(b) Global Z'));
    expect(screen.getByRole('img', { name: /Global Z/ })).toBeVisible();
    tab('Convention Lab');
    expect(within(screen.getByRole('tabpanel')).getAllByRole('img')).toHaveLength(4);
    expect(Number(slider().value)).toBeCloseTo(799.0946, 3);
    tab('Wrists');
    expect(within(screen.getByRole('tabpanel')).getAllByRole('img')).toHaveLength(3);
    fireEvent.click(button('P6'));
    expect(slider()).toHaveAttribute('aria-valuetext', '−45.8 ms from impact');
    expect(screen.getByText('Nearest Frame · 1100.0 ms')).toBeVisible();
    expect(screen.getAllByText('Trail unavailable')).toHaveLength(3);
    fireEvent.input(slider(), { target: { value: '0' } });
    expect(screen.getByText('−25.0 deg')).toBeVisible();
    tab('X-Factor Stretch');
    expect(screen.getByText('14.5 deg')).toBeVisible();
    open(/Portfolio/);
    open(/^After/);
    expect(slider().value).toBe('1100');
  });

  it('shows gaps without bridging or guessing a missing value', () => {
    const data = structuredClone(page);
    const curves = data.reports[0].report.curves!;
    const values = curves.series.sequence_fsp_normal_pelvis.values as Array<number | null>;
    values[4] = null;
    mount(data);
    open(/^Before/);
    fireEvent.input(slider(), { target: { value: '350' } });
    expect(screen.getByText('Gap')).toBeVisible();
    const path = root.querySelector('path[data-curve="sequence_fsp_normal_pelvis"]');
    expect(path?.getAttribute('d')?.match(/M/g)).toHaveLength(2);
    expect(path?.getAttribute('d')).not.toMatch(/NaN|Infinity/);
  });

  it('keeps event-only reports readable with an explanation', () => {
    const data = structuredClone(page);
    Object.assign(data.reports[0].report, { curves: null });
    mount(data);
    open(/^Before/);
    expect(screen.queryByRole('slider')).toBeNull();
    expect(screen.getByText(/No sampled curves/)).toBeVisible();
    expect(screen.getByRole('table', { name: /Swing Plane/ })).toBeVisible();
  });

  it('interpolates by elapsed time and rejects out-of-range jumps or incompatible units', () => {
    const data = structuredClone(page);
    const curves = data.reports[0].report.curves!;
    curves.elapsed_ms.splice(0, 2, 20, 80);
    curves.series.sequence_fsp_normal_pelvis.values.splice(0, 2, -20, 40);
    curves.series.sequence_fsp_normal_thorax.units = 'rad/s';
    mount(data);
    open(/^Before/);
    expect(button('Address')).toBeDisabled();
    fireEvent.input(slider(), { target: { value: '35' } });
    expect(screen.getByText('−5.0 deg/s')).toBeVisible();
    expect(screen.getByText('Thorax unavailable')).toBeVisible();
    tab('Shaft');
    expect(screen.queryByRole('slider')).toBeNull();
    tab('Convention Lab');
    expect(slider().value).toBe('35');
    expect(screen.getByRole('img', { name: /^\(c\) Axial Roll/ })).toBeVisible();
    expect(screen.getAllByText('−5.0 deg/s')).toHaveLength(1);
  });

  it('explains when rounded timestamps would collapse an interval', () => {
    const data = structuredClone(page);
    const curves = data.reports[0].report.curves!;
    curves.elapsed_ms[3] = curves.elapsed_ms[2];
    mount(data);
    open(/^Before/);
    expect(screen.queryByRole('slider')).toBeNull();
    expect(screen.getByText(/strictly increasing/)).toBeVisible();
    expect(screen.getByRole('table', { name: /Swing Plane/ })).toBeVisible();
  });

  it('can reveal a coincident trace without changing swing time', () => {
    mount();
    open(/^Before/);
    const club = screen.getByRole('checkbox', { name: /Club/ });
    const path = root.querySelector('path[data-curve="sequence_fsp_normal_club"]');
    fireEvent.click(club);
    expect(path).not.toBeVisible();
    fireEvent.click(button('Top'));
    expect(path).not.toBeVisible();
    fireEvent.click(club);
    expect(path).toBeVisible();
    expect(Number(slider().value)).toBeCloseTo(799.0946, 3);
  });
});

describe('what-if labs', () => {
  const labs = [
    {
      id: 'ball-flight',
      kind: 'ball_flight_dispersion',
      title: 'Ball-Flight Dispersion',
      provenance: 'simulated',
      based_on: { id: 'swing-1', label: 'Before' },
      shots: [
        { carry_m: 200, lateral_m: -6 },
        { carry_m: 210, lateral_m: 0 },
        { carry_m: 215, lateral_m: 6 },
        { carry_m: 205, lateral_m: 0 },
      ],
      summary: {
        count: 4,
        mean_carry_m: 207.5,
        mean_lateral_m: 0,
        sd_carry_m: 6.5,
        sd_lateral_m: 4.9,
        coverage: 0.95,
        ellipse: { semi_major_m: 15, semi_minor_m: 8, angle_deg: 10 },
      },
    },
    {
      id: 'grip-stance',
      kind: 'grip_stance_sensitivity',
      title: 'Grip/Stance Sensitivity',
      provenance: 'simulated',
      based_on: { id: 'swing-1', label: 'Before' },
      scenarios: [
        {
          id: 'stronger-grip',
          label: 'Stronger grip',
          grip_change_deg: 4,
          stance_width_m: 0.55,
          outcomes: [
            { name: 'carry_m', value: -2, units: 'm', estimate: true },
          ],
        },
      ],
    },
  ];

  it('links both simulated tiles from the hub', () => {
    mount({ ...page, labs });
    const links = screen.getAllByRole('link').map((a) => a.getAttribute('href'));
    expect(links).toContain('#lab/ball-flight');
    expect(links).toContain('#lab/grip-stance');
    expect(screen.getByText('What-If Labs')).toBeVisible();
    open(/Ball-Flight Dispersion/);
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent(
      'Ball-Flight Dispersion',
    );
  });

  it('draws one dispersion point per simulated shot', () => {
    mount({ ...page, labs });
    open(/Ball-Flight Dispersion/);
    expect(screen.getByRole('img', { name: 'Ball-Flight Dispersion' })).toBeVisible();
    expect(root.querySelectorAll('circle')).toHaveLength(4);
    expect(screen.getByText(/207\.5 m/)).toBeVisible();
    expect(screen.getByText(/nothing here is measured/)).toBeVisible();
  });

  it('labels grip and stance outcomes as estimates', () => {
    mount({ ...page, labs });
    open(/Grip\/Stance Sensitivity/);
    expect(screen.getByText('Stronger grip')).toBeVisible();
    expect(screen.getByText(/\(estimate\)/)).toBeVisible();
    expect(screen.getByText(/Model estimate/)).toBeVisible();
  });

  it('opens a lab from the address of the offline page', () => {
    window.location.hash = '#lab/grip-stance';
    mount({ ...page, labs }, true);
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent(
      'Grip/Stance Sensitivity',
    );
  });
});
