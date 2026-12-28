import { fireEvent, render, screen, within } from '@testing-library/react';
import { expect, it } from 'vitest';
import { TraceReview } from '../TraceReview';

const load = (label: string, rate: number, unit = 'deg') => {
  const meta = { unit: 'deg', frame: 'joint', definition: 'flexion' };
  const payload = {
    times: [0, 1 / rate, 2 / rate],
    provenance: { source: label, world_frame: 'Z up', convention: 'A', calibration_id: 'b' },
    events: { impact: 1, finish: 2 },
    channels: {
      right: { ...meta, label: 'Right', values: [1, 2, 3] },
      left: { ...meta, label: 'Left', unit, values: [4, 5, null] },
    },
  };
  const file = new File([JSON.stringify(payload)], 'clip.json');
  fireEvent.change(screen.getByLabelText(label), { target: { files: [file] } });
};

it('shares the cursor with the time plot while keeping both clocks and nullable readings', async () => {
  render(<TraceReview />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  load('Reference Clip', 100);
  load('Player Clip', 80);
  fireEvent.click(await screen.findByRole('button', { name: 'Plot Two Channels' }));
  const plot = within(screen.getByRole('region', { name: 'Channel Coordination' }));
  expect(plot.getByRole('img')).toHaveAccessibleName(/Right.*Left/);
  expect(plot.getByLabelText('Equal Axis Scales')).toBeChecked();
  fireEvent.click(plot.getByRole('button', { name: 'Previous A Sample' }));
  expect(screen.getByText('Cursor · -10 ms')).toBeVisible();
  expect(plot.getByText(/B · Sample 1/)).toHaveTextContent('-12.5 ms');
  fireEvent.keyDown(screen.getByLabelText('Review Time'), { key: 'ArrowRight' });
  expect(plot.getByText(/A · Sample 2/)).toHaveTextContent('0 ms');
  fireEvent.click(plot.getByRole('button', { name: 'Next A Sample' }));
  expect(plot.getAllByText(/Gap/).length).toBeGreaterThan(0);
  fireEvent.click(screen.getByRole('button', { name: 'Clear Clips' }));
  expect(screen.queryByLabelText('Channel Coordination')).toBeNull();
});

it('offers only compatible second channels', async () => {
  render(<TraceReview />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  load('Reference Clip', 100);
  load('Player Clip', 80, 'rad');
  await screen.findByLabelText('Review Time');
  expect(screen.queryByText('Plot Two Channels')).toBeNull();
});

it('keeps the paired plot open and its choices when the window or event changes', async () => {
  render(<TraceReview />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  load('Reference Clip', 100);
  load('Player Clip', 80);
  fireEvent.click(await screen.findByRole('button', { name: 'Plot Two Channels' }));
  const choose = (label: string, value: string) =>
    fireEvent.change(screen.getByLabelText(label), { target: { value } });
  choose('Connect Steps Up To', '50');
  choose('Window', '100');
  choose('Align At', 'finish');
  expect(screen.getByLabelText('Connect Steps Up To')).toHaveValue('50');
  choose('Channel', 'left'); // The former vertical channel is now the horizontal one.
  expect(screen.getByLabelText('Vertical Channel')).toHaveValue('right');
  expect(screen.getByLabelText('Connect Steps Up To')).toHaveValue('50');
});

it('keeps keyboard focus on the step buttons at the ends of the clip', async () => {
  render(<TraceReview />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  load('Reference Clip', 100);
  load('Player Clip', 80);
  fireEvent.click(await screen.findByRole('button', { name: 'Plot Two Channels' }));
  for (const name of ['Previous A Sample', 'Next A Sample']) {
    const button = screen.getByRole('button', { name });
    button.focus();
    for (let i = 0; i < 3; i++) fireEvent.click(button);
    expect(button).toHaveAttribute('aria-disabled', 'true');
    expect(button).toBeEnabled();
    expect(button).toHaveFocus();
  }
  expect(screen.getByText('Cursor · 10 ms')).toBeVisible();
});
