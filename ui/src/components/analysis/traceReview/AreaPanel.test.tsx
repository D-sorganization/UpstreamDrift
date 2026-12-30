import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, expect, it } from 'vitest';
import { TraceReview } from './TraceReview';

afterEach(cleanup);

async function setup(player: (number | null)[]) {
  render(<TraceReview />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  for (const source of ['Reference Clip', 'Player Clip']) {
    const payload = {
      times: [0, 0.1, 0.2, 0.25],
      events: { impact: 2, top: 1 },
      provenance: { source, calibration_id: 'example', world_frame: 'Z up', convention: 'SI' },
      channels: {
        head: {
          unit: 'm/s',
          frame: 'world',
          label: 'Head Speed',
          definition: 'Speed',
          values: source === 'Reference Clip' ? [1, 1, 1, null] : player,
        },
      },
    };
    const file = new File([JSON.stringify(payload)], 'example.json');
    fireEvent.change(screen.getByLabelText(source), { target: { files: [file] } });
  }
  fireEvent.click(await screen.findByText('Signal Area Timing'));
  return within(await screen.findByRole('region', { name: 'Area Timing' }));
}

it('shows a common clock, a later half-area time, and the quartile readings', async () => {
  const panel = await setup([0, 1, 2, 2]);
  expect(panel.getByText(/41.4 ms later/)).toBeVisible();
  expect(panel.getByText(/smaller than one sample interval/i)).toBeVisible();
  expect(panel.getByText('−58.6 ms')).toBeVisible();
  expect(panel.getByText(/Head Speed/)).toBeVisible();
  expect(panel.getByRole('img').querySelectorAll('path[d*="Q"]')).toHaveLength(2);
  fireEvent.change(screen.getByLabelText('Review Time'), { target: { value: '-50' } });
  expect(panel.getByText(/41.4 ms later/)).toBeVisible();
});

it('withholds a comparison across a gap and respects the plot window and event', async () => {
  const panel = await setup([null, 1, 1, 1]);
  expect(panel.getByText(/Gap in the window/)).toBeVisible();
  expect(panel.queryByRole('img')).toBeNull();
  fireEvent.change(screen.getByLabelText('Window'), { target: { value: '100' } });
  expect(panel.getByLabelText('Area Window')).toHaveValue('100');
  expect(panel.getByText(/same time/i)).toBeVisible();
  fireEvent.change(screen.getByLabelText('Align At'), { target: { value: 'top' } });
  expect(panel.getByText(/Gap in the window/)).toBeVisible();
  expect(panel.queryByRole('img')).toBeNull();
});

it('limits the interval independently without altering the plot cursor', async () => {
  const panel = await setup([-5, 1, 1, 1]);
  expect(panel.getByText(/Negative reading/)).toBeVisible();
  fireEvent.change(panel.getByLabelText('Area Window'), { target: { value: '50' } });
  expect(panel.getByRole('img')).toBeVisible();
  fireEvent.change(panel.getByLabelText('Area Window'), { target: { value: '75' } });
  expect(panel.getByLabelText('Area Window')).toHaveValue('75');
  expect(panel.getByRole('img')).toBeVisible();
  expect(screen.getByLabelText('Review Time')).toHaveValue('0');
  expect(screen.getByLabelText('Window')).toHaveValue('500');
});
