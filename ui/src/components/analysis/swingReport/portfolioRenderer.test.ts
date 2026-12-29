import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, screen, within } from '@testing-library/react';
import { mountPortfolio } from './portfolioRenderer';
import page from './fixtures/portfolioPage.json';

let root: HTMLElement;
let unmount: () => void;

const button = (name: string | RegExp) => screen.getByRole('button', { name });
const tab = (name: string) => fireEvent.click(screen.getByRole('tab', { name }));
const open = (name: RegExp) => fireEvent.click(screen.getByRole('link', { name }));
const figures = () => Array.from(root.querySelectorAll('.sp-plot svg'));

function mount(data: object = page) {
  unmount = mountPortfolio(root, data);
}

beforeEach(() => {
  // jsdom has no canvas; the 3D view then draws nothing.
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
  root = document.body.appendChild(document.createElement('div'));
});

afterEach(() => {
  unmount();
  root.remove();
  vi.restoreAllMocks();
});

describe('portfolio hub', () => {
  it('links every swing, comparison and what-if tile', () => {
    mount();
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('Synthetic Swings');
    expect(screen.getAllByRole('link').map((a) => a.getAttribute('href'))).toEqual([
      '#swing/swing-1',
      '#swing/swing-2',
      '#compare/swing-1/swing-2',
      '#compare/swing-1/swing-3',
      '#what-if/dispersion',
      '#what-if/sensitivity',
    ]);
    expect(screen.getAllByText('Simulated')).toHaveLength(2);
  });

  it('keeps the address of its host and returns to the hub', () => {
    mount();
    open(/^Before/);
    expect(window.location.hash).toBe('');
    open(/Portfolio/);
    expect(screen.getByText('Swing Cards')).toBeVisible();
  });

  it('says why a what-if result is missing', () => {
    mount({ ...page, what_if: { dispersion: null, sensitivity: null } });
    open(/Ball-Flight/);
    expect(screen.getByText(/no simulated ball-flight dispersion/)).toBeVisible();
  });

  it('shows labels as text', () => {
    const title = '<img src=x onerror=alert(1)>';
    mount({ ...page, title });
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent(title);
    expect(root.querySelector('img')).toBeNull();
  });

  it('removes everything on unmount', () => {
    mount();
    unmount();
    expect(root).toBeEmptyDOMElement();
  });
});

describe('swing card', () => {
  beforeEach(() => {
    mount();
    open(/^Before/);
  });

  it('shows the order check, source and residual', () => {
    expect(screen.getByText('Order (a)/(b)/(d): Consistent')).toBeVisible();
    expect(screen.getByText('Residual 0.40 mm')).toBeVisible();
  });

  it('moves one playhead in every plot from the event buttons and the slider', () => {
    tab('Convention Lab');
    expect(figures()).toHaveLength(4);
    const heads = () => [...root.querySelectorAll('.sp-playhead')].map((l) => l.getAttribute('x1'));
    const before = heads();
    fireEvent.click(button('Top'));
    const after = heads();
    expect(new Set(after).size).toBe(1);
    expect(after[0]).not.toBe(before[0]);
    expect(button('Top')).toHaveAttribute('aria-pressed', 'true');
    fireEvent.input(screen.getByRole('slider'), { target: { value: '-100' } });
    expect(root.querySelector('output')).toHaveTextContent('−100.0 ms');
    expect(button('Top')).toHaveAttribute('aria-pressed', 'false');
  });

  it('opens on the swing plane and switches to Global Z with one click', () => {
    expect(figures()[0]).toHaveAccessibleName(/Swing Plane \(FSP Normal\)/);
    fireEvent.click(button('(b) Global Z'));
    expect(figures()).toHaveLength(1);
    expect(figures()[0]).toHaveAccessibleName(/Global Z/);
  });

  it('labels convention (c) as axial roll and leaves the pelvis out', () => {
    tab('Convention Lab');
    const roll = figures()[2];
    expect(roll).toHaveAccessibleName(/^\(c\) Axial Roll: Lead Arm, Lead Forearm, Club/);
  });

  it('gives each wrist angle its coaching and ISB names and lists missing curves', () => {
    tab('Wrists');
    expect(screen.getByText(/Bow \(\+\) \/ Cup \(-\)/)).toBeVisible();
    expect(screen.getByText('ISB: Ulnar (+) / Radial (-) Deviation')).toBeVisible();
    expect(screen.getAllByText('Not captured: Trail.')).toHaveLength(3);
  });

  it('explains absent forces', () => {
    tab('Forces and Torques');
    expect(screen.getByText(/no force or torque channels/)).toBeVisible();
  });

  it('moves between tabs with the arrow keys', () => {
    const first = screen.getByRole('tab', { name: 'Kinematic Sequence' });
    fireEvent.keyDown(first, { key: 'ArrowLeft' });
    expect(screen.getByRole('tab', { name: 'All Metrics' })).toHaveFocus();
    expect(screen.getByRole('table', { name: 'All Metrics' })).toBeVisible();
  });

  it('plays from the start after the end and stops on unmount', () => {
    const cancel = vi.spyOn(window, 'cancelAnimationFrame');
    vi.spyOn(window, 'requestAnimationFrame').mockReturnValue(7);
    fireEvent.input(screen.getByRole('slider'), { target: { value: '9999' } });
    fireEvent.click(button('Play'));
    expect(button('Pause')).toBeVisible();
    expect(root.querySelector('output')).toHaveTextContent('−1100.0 ms');
    unmount();
    expect(cancel).toHaveBeenCalledWith(7);
  });
});

it('keeps the video on the shared time', () => {
  const [first, ...rest] = page.reports;
  const video = { media: 'data:video/mp4;base64,AAAA', impact_s: 2 };
  mount({ ...page, reports: [{ ...first, video }, ...rest] });
  open(/^Before/);
  const player = root.querySelector('video')!;
  expect(player.currentTime).toBeCloseTo(2);
  fireEvent.input(screen.getByRole('slider'), { target: { value: '-500' } });
  expect(player.currentTime).toBeCloseTo(1.5);
  fireEvent.error(player);
  expect(screen.getByText(/cannot be played here/)).toBeVisible();
});

describe('comparison', () => {
  it('draws solid against dashed and shades by the reported verdict', () => {
    mount();
    open(/^After minus Before/);
    const shades = () => [
      root.querySelectorAll('.sp-gate-strong').length,
      root.querySelectorAll('.sp-gate-weak').length,
    ];
    expect(shades()).toEqual([0, 1]);
    const lines = () => [...root.querySelectorAll('path.sp-line')].map((l) => l.getAttribute('stroke-dasharray'));
    expect(lines()).toEqual([null, '7 5']);
    fireEvent.change(screen.getByLabelText('Curve'), { target: { value: 'lead_flexion' } });
    // The fixture's coarse clock lifts the limit wherever the wrist moves fast, so the
    // same 6 degrees is a clear difference only near the two turning points.
    expect(shades()).toEqual([2, 3]);
    expect(root.querySelector('.sp-verdict')).toHaveTextContent(/^Within noise/);
    fireEvent.input(screen.getByRole('slider'), { target: { value: '-700' } });
    expect(root.querySelector('.sp-verdict')).toHaveTextContent(/^Beyond uncertainty/);
  });

  it('puts clear differences first and mutes the rest', () => {
    mount();
    open(/^After minus Before/);
    const table = screen.getByRole('table', { name: 'Metrics, Comparison Minus Baseline' });
    const [, first] = within(table).getAllByRole('row');
    expect(first).toHaveTextContent(/Lead Flexion.*\+6\.0 deg.*Beyond uncertainty/);
    const quiet = within(table).getAllByText('Within noise')[0].closest('tr')!;
    expect(quiet).toHaveClass('sp-muted');
    expect(quiet).toHaveAttribute('title', expect.stringMatching(/uncertainty/));
    fireEvent.click(screen.getByLabelText('Only Differences Beyond Uncertainty'));
    expect(screen.queryByText('Lead Pronation Impact')).toBeNull();
  });

  it('shows an averaged reference as event values only', () => {
    mount();
    open(/^Synthetic Average minus Before/);
    expect(screen.getByRole('table', { name: /Event Times/ })).toBeVisible();
    expect(root.querySelector('canvas')).toBeNull();
    expect(screen.queryByRole('slider')).toBeNull();
    expect(figures()).toHaveLength(0);
  });
});
