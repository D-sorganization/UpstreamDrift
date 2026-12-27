import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import * as api from '@/api/gripWrench';
import { GripWrenchCharts } from '../GripWrenchCharts';

vi.mock('@/api/fetch', () => ({ apiFetch: vi.fn() }));

const x = [3, -3, null, -3];
const y = [4, 4, null, 4];
const z = [0, 0, null, 0];
const magnitude = [5, 5, null, 5];
const world = { x, y, z, magnitude };
const data: api.GripWrenchResponse = {
  available: true,
  run_id: 'lesson',
  time_s: [0, 0.02, 0.05, 0.06],
  events: { impact: 0.021 },
  split_method: 'mixed',
  split_method_by_sample: ['efc_force', 'allocation', 'unavailable', 'efc_force'],
  unavailable_reasons: ['', '', 'No hand split', ''],
  traces: {
    couple_nm: world,
    couple_local_nm: { x: y, y: [-3, 3, null, 3], z, magnitude },
    net_force_n: world,
  },
};

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

async function open(payload = data) {
  vi.spyOn(api, 'fetchGripWrench').mockResolvedValue(payload);
  render(<GripWrenchCharts runId="lesson" />);
  const summary = await screen.findByText('Signed Grip Components');
  expect(screen.queryByRole('slider')).toBeNull();
  fireEvent.click(summary);
  return screen.findByRole('combobox', { name: 'Grip Quantity' });
}

it('reveals a rotation under equal magnitudes and keeps force in world coordinates', async () => {
  const choice = await open();
  expect(screen.getByText('World Axes')).toBeVisible();
  expect(screen.getByText('−3 N·m')).toBeVisible();
  expect(screen.getByText('Sample Split · allocation')).toBeVisible();
  expect(screen.getByText('−1 ms from impact')).toBeVisible();
  fireEvent.change(screen.getByLabelText('Couple frame'), { target: { value: 'club' } });
  expect(screen.getByText('Club Axes')).toBeVisible();
  expect(screen.getByText('+3 N·m')).toBeVisible();
  expect(screen.queryByText('−3 N·m')).toBeNull();
  fireEvent.change(choice, { target: { value: 'net_force_n' } });
  expect(screen.getByText('World Axes')).toBeVisible();
  expect(screen.getByText('−3 N')).toBeVisible();
  expect(screen.getByTestId('grip-chart-net_force')).toBeInTheDocument();
  expect(api.fetchGripWrench).toHaveBeenCalledTimes(1);
});

it('keeps the cursor across quantities, gaps and a jump back to the closest sample', async () => {
  await open();
  const slider = screen.getByRole('slider', { name: 'Grip Sample' });
  expect(slider).toHaveValue('1');
  fireEvent.change(slider, { target: { value: '2' } });
  expect(screen.getAllByText('Gap')).toHaveLength(3);
  expect(screen.getByText('No hand split')).toBeVisible();
  expect(screen.getByText('+29 ms from impact')).toBeVisible();
  fireEvent.click(screen.getByRole('button', { name: 'Nearest Impact' }));
  expect(slider).toHaveValue('1');
  expect(screen.queryByText('Gap')).toBeNull();
});

it('shows no substitute for missing local measurements or unknown events', async () => {
  const choice = await open({ ...data, events: {}, traces: { couple_nm: world } });
  expect(screen.queryByRole('button', { name: 'Nearest Impact' })).toBeNull();
  expect(screen.getByRole('slider')).toHaveValue('0');
  fireEvent.change(screen.getByLabelText('Couple frame'), { target: { value: 'club' } });
  expect(screen.getByText(/No verified components/)).toBeVisible();
  expect(screen.queryByText('+3 N·m')).toBeNull();
  fireEvent.change(choice, { target: { value: 'left_force_n' } });
  expect(screen.getByText('World Axes')).toBeVisible();
});

it('withholds signed loads when the response identifies a different run', async () => {
  vi.spyOn(api, 'fetchGripWrench').mockResolvedValue({ ...data, run_id: 'other' });
  render(<GripWrenchCharts runId="lesson" />);
  await screen.findByText(/mixed|does not identify the selected run/);
  expect(screen.queryByText('Signed Grip Components')).toBeNull();
});

it('withholds a nonmonotone clock', async () => {
  vi.spyOn(api, 'fetchGripWrench').mockResolvedValue({ ...data, time_s: [0, 0.02, 0.01, 0.06] });
  render(<GripWrenchCharts runId="lesson" />);
  fireEvent.click(await screen.findByText('Signed Grip Components'));
  expect(await screen.findByText(/increasing sample clock/)).toBeVisible();
  expect(screen.queryByRole('slider')).toBeNull();
});

it('marks the reading with a dot that does not stretch with the strip', async () => {
  await open();
  const strip = screen.getByRole('img', { name: 'X · −3 N·m' });
  expect(strip.querySelector('circle')).toBeNull();
  const dots = [...strip.querySelectorAll('path[stroke-linecap="round"][d$="h0"]')];
  // Sample 2 of 4 is a third of the way through 0.06 s, at the bottom of a ±4 N·m scale.
  expect(dots).toHaveLength(2);
  dots.forEach((dot) => {
    const [x, y] = dot.getAttribute('d')!.match(/[\d.]+/g)!.map(Number);
    expect(x).toBeCloseTo(100, 9);
    expect(y).toBeCloseTo(57.5, 9);
    expect(dot).toHaveAttribute('vector-effect', 'non-scaling-stroke');
  });
});
