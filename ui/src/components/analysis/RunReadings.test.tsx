import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { MemoryRouter } from 'react-router';
import * as grip from '@/api/gripWrench';
import * as impact from '@/api/impactParameters';
import { GripWrenchCharts } from './GripWrenchCharts';
import { ImpactParametersPanel } from './ImpactParametersPanel';

vi.mock('@/api/fetch', () => ({ apiFetch: vi.fn() }));

function pending<T>() {
  let finish!: (v: T) => void;
  let fail!: (e: Error) => void;
  const promise = new Promise<T>((resolve, reject) => {
    finish = resolve;
    fail = reject;
  });
  return { promise, finish, fail };
}

function load(run: string, split = run): grip.GripWrenchResponse {
  return { run_id: run, available: true, split_method: split, time_s: [0, 1] };
}

function card(run: string, speed: number, units = 'mph'): impact.ImpactParametersResponse {
  return {
    run_id: run,
    units,
    available: true,
    rows: [{ key: 'clubhead_speed', label: 'Speed', value: speed, unit: units }],
  };
}
const show = (id: string | null) => (
  <MemoryRouter>
    <ImpactParametersPanel runId={id} />
  </MemoryRouter>
);

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe('matching a result to the current request', () => {
  it('hides old grip charts before a replacement arrives and preserves the chosen frame', async () => {
    const next = pending<grip.GripWrenchResponse>();
    const fetch = vi
      .spyOn(grip, 'fetchGripWrench')
      .mockResolvedValueOnce(load('A'))
      .mockReturnValue(next.promise);
    const ui = render(<GripWrenchCharts runId="A" />);
    await screen.findByText('A');
    fireEvent.change(screen.getByLabelText('Couple frame'), { target: { value: 'club' } });
    expect(fetch).toHaveBeenCalledTimes(1);
    ui.rerender(<GripWrenchCharts runId="B" />);
    expect(screen.queryByTestId('grip-chart-couple')).toBeNull();
    expect(screen.getByRole('status')).toHaveTextContent(/loading/i);
    expect(fetch.mock.calls[0][1]?.aborted).toBe(true);
    await act(async () => next.finish(load('B')));
    expect(screen.getByLabelText('Couple frame')).toHaveValue('club');
    expect(screen.getByTestId('grip-split-method')).toHaveTextContent('B');
  });

  it('ignores late responses even after returning to the original run', async () => {
    const old = pending<grip.GripWrenchResponse>();
    const other = pending<grip.GripWrenchResponse>();
    vi.spyOn(grip, 'fetchGripWrench')
      .mockReturnValueOnce(old.promise)
      .mockReturnValueOnce(other.promise)
      .mockResolvedValue(load('A', 'latest'));
    const ui = render(<GripWrenchCharts runId="A" />);
    ui.rerender(<GripWrenchCharts runId="B" />);
    ui.rerender(<GripWrenchCharts runId="A" />);
    await screen.findByText('latest');
    await act(async () => old.finish(load('A', 'obsolete')));
    await act(async () => other.fail(new Error('past problem')));
    expect(screen.queryByRole('alert')).toBeNull();
    expect(screen.getByTestId('grip-split-method')).toHaveTextContent('latest');
  });

  it('removes the previous impact data and link when changing run', async () => {
    const next = pending<impact.ImpactParametersResponse>();
    vi.spyOn(impact, 'fetchImpactParameters')
      .mockResolvedValueOnce(card('A', 99))
      .mockReturnValue(next.promise);
    const ui = render(show('A'));
    await screen.findByText('99.0 mph');
    ui.rerender(show('B'));
    expect(screen.queryByRole('link')).toBeNull();
    expect(screen.queryByTestId('impact-diagram')).toBeNull();
    expect(screen.getByRole('status')).toHaveTextContent(/loading/i);
    await act(async () => next.finish(card('B', 103)));
    expect(screen.getByText('103.0 mph')).toBeVisible();
  });

  it.each(['Units', 'Target heading', 'Left-handed'])(
    'clears readings while changing %s',
    async (name) => {
      const next = pending<impact.ImpactParametersResponse>();
      vi.spyOn(impact, 'fetchImpactParameters')
        .mockResolvedValueOnce(card('A', 88))
        .mockReturnValue(next.promise);
      render(show('A'));
      await screen.findByText('88.0 mph');
      const control = screen.getByLabelText(name);
      if (name === 'Left-handed') fireEvent.click(control);
      else fireEvent.change(control, { target: { value: name === 'Units' ? 'm/s' : '-20' } });
      expect(screen.queryByText('88.0 mph')).toBeNull();
      await act(async () => next.finish(card('A', 44, name === 'Units' ? 'm/s' : 'mph')));
      expect(screen.getByTestId('impact-clubhead_speed')).toHaveTextContent('44.0');
    },
  );

  it('rejects mismatched units and retries the current request', async () => {
    const next = pending<impact.ImpactParametersResponse>();
    vi.spyOn(impact, 'fetchImpactParameters')
      .mockResolvedValueOnce(card('A', 50, 'm/s'))
      .mockReturnValue(next.promise);
    render(show('A'));
    expect(await screen.findByRole('alert')).toHaveTextContent(/unit/i);
    expect(screen.queryByRole('link')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: /retry/i }));
    expect(screen.queryByRole('alert')).toBeNull();
    await act(async () => next.finish(card('A', 90)));
    expect(screen.getByText('90.0 mph')).toBeVisible();
  });

  it('rejects another run’s response even if its request is current', async () => {
    vi.spyOn(grip, 'fetchGripWrench').mockResolvedValue(load('B'));
    vi.spyOn(impact, 'fetchImpactParameters').mockResolvedValue(card('B', 90));
    render(
      <>
        {show('A')}
        <GripWrenchCharts runId="A" />
      </>,
    );
    expect(await screen.findAllByRole('alert')).toHaveLength(2);
    expect(screen.queryByTestId('grip-split-method')).toBeNull();
    expect(screen.queryByTestId('impact-clubhead_speed')).toBeNull();
  });

  it('keeps active-run mode and hides previous errors during a change', async () => {
    const next = pending<grip.GripWrenchResponse>();
    vi.spyOn(grip, 'fetchGripWrench')
      .mockRejectedValueOnce(new Error('Unavailable run'))
      .mockReturnValue(next.promise);
    const ui = render(<GripWrenchCharts runId="A" />);
    await screen.findByRole('alert');
    ui.rerender(<GripWrenchCharts />);
    expect(screen.queryByRole('alert')).toBeNull();
    await act(async () => next.finish(load('active', 'measured')));
    expect(screen.getByTestId('grip-split-method')).toHaveTextContent('measured');
  });
});
