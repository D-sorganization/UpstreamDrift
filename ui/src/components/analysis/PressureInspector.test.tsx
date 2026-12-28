import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import type { GroundReactionResponse } from '@/api/groundReaction';
import { GroundReactionCharts } from './GroundReactionCharts';
import * as api from '@/api/groundReaction';

const point = { x: [-0.15, -0.14, null, -0.1, -0.05], y: [0, 0.01, null, 0.025, 0.026] };
const data: GroundReactionResponse = {
  available: true,
  time_s: [0, 0.01, 0.02, 0.03, 0.12],
  feet: ['left'],
  events: { impact: 0.021, 'force.impact': 0.03, invalid: 1 },
  measured_qualified: false,
  traces: {
    left_force_n: { z: [200, 250, 0, 300, 350] },
    left_force_bw: { z: [0.25, 0.3, 0, 0.35, 0.4] },
    left_cop_m: point,
    net_force_bw: { z: [1, 1, 1, 1, 1] },
    measured_left_force_n: { z: [null, 246, 2, 309, 345] },
    measured_left_cop_m: { ...point, x: [null, -0.15, null, -0.12, -0.05] },
  },
};
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.useRealTimers();
});

async function open(payload = data) {
  vi.spyOn(api, 'fetchGroundReaction').mockResolvedValue(payload);
  const view = render(<GroundReactionCharts />);
  fireEvent.click(await screen.findByRole('button', { name: 'Inspect pressure movement' }));
  const panel = within(screen.getByRole('region', { name: 'Pressure replay' }));
  const slider = panel.getByRole('slider', { name: 'Pressure sample' });
  return { panel, slider, ...view };
}

describe('source-aware movement inspector', () => {
  it('shows current model force in N even with BW charts, hides missing locations and retains event offsets', async () => {
    const { panel, slider } = await open();
    expect(panel.getByText('200 N')).toBeInTheDocument();
    expect(panel.getByText(/World X/)).toBeInTheDocument();
    fireEvent.change(panel.getByLabelText('Jump to event'), { target: { value: 'impact' } });
    expect(slider).toHaveValue('2');
    expect(panel.getByText('0 N')).toBeInTheDocument();
    expect(panel.getByText(/No position/)).toBeInTheDocument();
    expect(panel.getByText(/−1.0 ms/)).toBeInTheDocument();
    expect(panel.queryByRole('option', { name: /invalid/ })).toBeNull();
    fireEvent.click(panel.getByRole('button', { name: 'Next sample' }));
    expect(slider).toHaveValue('3');
    expect(panel.getByText('300 N')).toBeInTheDocument();
    expect(panel.queryByText(/−1.0 ms/)).toBeNull();
  });
  it('never substitutes computed readings for a missing plate sample, even on source changes', async () => {
    const { panel, slider } = await open();
    fireEvent.change(panel.getByLabelText('Pressure source'), { target: { value: 'plate' } });
    expect(panel.getByText(/Unqualified plate/)).toBeInTheDocument();
    expect(panel.queryByText('200 N')).toBeNull();
    expect(panel.getByText('Load unavailable')).toBeInTheDocument();
    fireEvent.change(panel.getByLabelText('Jump to event'), { target: { value: 'force.impact' } });
    expect(panel.getByText('309 N')).toBeInTheDocument();
    fireEvent.change(panel.getByLabelText('Pressure source'), { target: { value: 'model' } });
    expect(slider).toHaveValue('3');
    expect(panel.getByText('300 N')).toBeInTheDocument();
    fireEvent.change(panel.getByLabelText('Trail length'), { target: { value: '0' } });
    expect(panel.getByRole('img', { name: /Centre of pressure/ }).querySelectorAll('path')).toHaveLength(
      0,
    );
  });
  it('plays against elapsed time, stops at a gap and cancels animation when collapsed', async () => {
    const { panel, slider } = await open();
    vi.useFakeTimers();
    const play = () => fireEvent.click(panel.getByRole('button', { name: 'Play pressure replay' }));
    play();
    act(() => vi.advanceTimersByTime(64));
    expect(slider).toHaveValue('2');
    act(() => vi.advanceTimersByTime(120));
    expect(slider).toHaveValue('3');
    expect(panel.getByText(/Clock gap/)).toBeInTheDocument();
    fireEvent.click(panel.getByRole('button', { name: 'Next sample' }));
    expect(slider).toHaveValue('4');
    play();
    fireEvent.click(screen.getByRole('button', { name: 'Inspect pressure movement' }));
    expect(vi.getTimerCount()).toBe(0);
  });
  it('retires an open replay while another run is loading, even before the response arrives', async () => {
    const { rerender } = await open();
    vi.mocked(api.fetchGroundReaction).mockReturnValue(new Promise(() => {}));
    rerender(<GroundReactionCharts runId="another" />);
    expect(screen.queryByRole('region', { name: 'Pressure replay' })).toBeNull();
  });
  it('allows measured-only data with unknown qualification and no inferred net point', async () => {
    const { panel } = await open({
      ...data,
      measured_qualified: null,
      traces: {
        measured_left_cop_m: point,
        measured_left_force_n: { z: [10, 20, 0, 40, 50] },
      },
    });
    expect(panel.getByText(/Plate qualification unknown/)).toBeInTheDocument();
    expect(panel.getByText('10 N')).toBeInTheDocument();
    expect(panel.queryByText('Net')).toBeNull();
  });
  it('can resume after reaching the final sample and stops when a manual sample is chosen', async () => {
    const { panel, slider } = await open({ ...data, time_s: [0, 0.01, 0.02, 0.03, 0.04] });
    vi.useFakeTimers();
    const play = () => fireEvent.click(panel.getByRole('button', { name: 'Play pressure replay' }));
    fireEvent.change(panel.getByLabelText('Replay speed'), { target: { value: '1' } });
    play();
    act(() => vi.advanceTimersByTime(80));
    expect(slider).toHaveValue('4');
    play();
    expect(slider).toHaveValue('0');
    fireEvent.change(slider, { target: { value: '2' } });
    act(() => vi.advanceTimersByTime(100));
    expect(slider).toHaveValue('2');
  });
  it('zooms to one foot at equal scale while retaining its time and force history', async () => {
    const { panel, slider } = await open({
      ...data,
      feet: ['left', 'right'],
      traces: {
        ...data.traces,
        right_cop_m: { ...point, x: [0.15, 0.16, 0.14, 0.15, 0.18] },
        right_force_n: { z: [150, 170, null, 110, 200] },
      },
    });
    fireEvent.change(slider, { target: { value: '1' } });
    const grid = () => panel.getByText(/World X/).textContent;
    const before = grid();
    expect(panel.getByText('170 N')).toBeInTheDocument();
    fireEvent.change(panel.getByLabelText('Map focus'), { target: { value: 'left' } });
    expect(grid()).not.toEqual(before);
    expect(slider).toHaveValue('1');
    expect(panel.getByText('250 N')).toBeInTheDocument();
    expect(panel.queryByText('170 N')).toBeNull();
    const plot = panel.getByRole('img', { name: /Vertical force history/ });
    const line = plot.querySelector('path')?.getAttribute('d') ?? '';
    expect(line.match(/M/g)).toHaveLength(2);
    expect(plot.querySelector('line[data-cursor]')?.getAttribute('x1')).toBe('35');
    fireEvent.change(panel.getByLabelText('Pressure source'), { target: { value: 'plate' } });
    expect(panel.getByText('246 N')).toBeInTheDocument();
  });
  it('omits the control for invalid clocks without removing the original static charts', async () => {
    vi.spyOn(api, 'fetchGroundReaction').mockResolvedValue({
      ...data,
      time_s: [0, 0.01, 0.02, 0.02, 0.12],
    });
    render(<GroundReactionCharts />);
    expect(await screen.findByTestId('ground-reaction-chart-cop_path')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Inspect pressure movement' })).toBeNull();
  });
});
