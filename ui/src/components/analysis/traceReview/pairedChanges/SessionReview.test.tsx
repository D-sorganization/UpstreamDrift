import { fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { expect, it } from 'vitest';
import { TraceReview } from '../TraceReview';

function file(n: number) {
  const raw = {
    times: [0, 0.2, 0.5],
    events: { address: 0, top: 1, impact: 2 },
    provenance: { source: 'marker', world_frame: 'lab', calibration_id: 'C1', convention: 'SI' },
    channels: { elbow: { unit: 'deg', frame: 'lab', definition: 'Angle', values: [0, 10, n] } },
  };
  return new File([JSON.stringify(raw)], 'take-' + n + '.json');
}

const load = (label: string, ...ends: number[]) =>
  fireEvent.change(screen.getByLabelText(label), { target: { files: ends.map(file) } });

it('keeps the selected trial linked to the chart and invalidates consent on edits', async () => {
  const user = userEvent.setup();
  render(<TraceReview />);
  await user.click(screen.getByText('Compare Two Swings'));
  load('Reference Clip', 30);
  await user.click(await screen.findByRole('button', { name: 'Compare Paired Changes' }));
  load('Session Swings', 25, 15, 5);
  await screen.findByText('3 of 3 complete pairs');
  const verify = screen.getByRole('checkbox');
  expect(screen.queryByRole('img')).toBeNull();
  await user.click(verify);
  expect(screen.getByRole('img')).toHaveAccessibleName(/Top.*Impact/);
  expect(screen.getByText(/Median change \+5 deg/)).toBeVisible();
  await user.selectOptions(screen.getByLabelText('Inspect Swing'), '2');
  expect(screen.getByText(/Swing 3.*−5 deg/)).toBeVisible();
  await user.selectOptions(screen.getByLabelText('Start Event'), 'address');
  expect(verify).not.toBeChecked();
  expect(screen.queryByRole('img')).toBeNull();
  await user.click(verify);
  load('Session Swings', 30, 80);
  expect(await screen.findByRole('alert')).toHaveTextContent(/Duplicate/);
  expect(screen.queryByRole('img')).toBeNull();
  expect(screen.queryByText('3 of 3 complete pairs')).toBeNull();
  load('Reference Clip', 60);
  expect(screen.queryByLabelText('Session Swings')).toBeNull();
});

it('keeps event controls chronological and shows the actual scale beside the plot', async () => {
  const user = userEvent.setup();
  render(<TraceReview />);
  await user.click(screen.getByText('Compare Two Swings'));
  load('Reference Clip', 30);
  await user.click(await screen.findByRole('button', { name: 'Compare Paired Changes' }));
  load('Session Swings', 20);
  await user.click(await screen.findByRole('checkbox'));
  expect(screen.getByText('30 deg')).toBeVisible();
  expect(screen.getByText('10 deg')).toBeVisible();
  await user.selectOptions(screen.getByLabelText('Start Event'), 'address');
  await user.selectOptions(screen.getByLabelText('End Event'), 'top');
  await user.selectOptions(screen.getByLabelText('Start Event'), 'top');
  expect(screen.getByLabelText('End Event')).toHaveValue('impact');
  await user.click(screen.getByRole('button', { name: 'Compare Paired Changes' }));
  await user.click(screen.getByRole('button', { name: 'Compare Paired Changes' }));
  expect(screen.queryByRole('checkbox')).toBeNull();
});

it('keeps the session across review layouts and drops it with the clips', async () => {
  const user = userEvent.setup();
  render(<TraceReview />);
  await user.click(screen.getByText('Compare Two Swings'));
  load('Reference Clip', 30);
  load('Player Clip', 40);
  await user.click(await screen.findByRole('button', { name: 'Compare Paired Changes' }));
  load('Session Swings', 25, 15, 5);
  await screen.findByText('3 of 3 complete pairs');
  await user.click(screen.getByRole('button', { name: 'Choose Review Tools' }));
  for (const layout of ['Timing', 'Measurement', 'Lesson', 'All Tools']) {
    await user.click(screen.getByRole('button', { name: layout }));
    expect(screen.getByText('3 of 3 complete pairs')).toBeVisible();
  }
  expect(screen.getByRole('button', { name: 'Reference Group' })).toBeVisible();
  await user.click(screen.getByRole('button', { name: 'Clear Clips' }));
  expect(screen.queryByRole('region', { name: 'Paired Changes' })).toBeNull();
});

it('exposes incomplete timing windows and links range controls to the swing inspector', async () => {
  const user = userEvent.setup();
  render(<TraceReview />);
  await user.click(screen.getByText('Compare Two Swings'));
  load('Reference Clip', 30);
  await user.click(await screen.findByRole('button', { name: 'Compare Paired Changes' }));
  load('Session Swings', 11, 12, 13);
  await user.click(await screen.findByRole('checkbox'));
  await user.click(screen.getByRole('button', { name: 'Check Endpoint Timing' }));
  const second = screen.getByRole('button', { name: /Swing 2.*Incomplete/ });
  second.focus();
  await user.keyboard('{Enter}');
  expect(screen.getByLabelText('Inspect Swing')).toHaveValue('1');
  expect(second).toHaveAttribute('aria-pressed', 'true');
  expect(second).toHaveTextContent('3/9');
  expect(screen.getByText('Above 0 · Overlap 0 · Below 0 · Incomplete 3')).toBeVisible();
  await user.selectOptions(screen.getByLabelText('Shift Each Event'), '2');
  expect(second).toHaveTextContent('3/25');
  expect(screen.getByText(/Median change \+2 deg/)).toBeVisible();
  await user.click(screen.getByRole('checkbox'));
  expect(screen.queryByLabelText('Shift Each Event')).toBeNull();
});

it('previews the current handout and clears a stale download on edits', async () => {
  const user = userEvent.setup();
  render(<TraceReview />);
  await user.click(screen.getByText('Compare Two Swings'));
  load('Reference Clip', 30);
  await user.click(await screen.findByRole('button', { name: 'Compare Paired Changes' }));
  load('Session Swings', 11, 12, 13);
  await user.click(await screen.findByRole('checkbox'));
  await user.click(screen.getByRole('button', { name: 'Check Endpoint Timing' }));
  await user.click(screen.getByRole('button', { name: 'Prepare Session Handout' }));
  await user.type(screen.getByLabelText('Coach Cue'), 'Keep the tempo.');
  const preview = screen.getByRole('button', { name: 'Preview Handout' });
  await user.click(preview);
  const frame = screen.getByTitle('Session Handout Preview');
  expect(frame).toHaveAttribute('sandbox', '');
  expect(frame.getAttribute('srcdoc')).toContain('Keep the tempo.');
  expect(frame.getAttribute('srcdoc')).not.toMatch(/take-11|take-12|take-13|C1/);
  expect(screen.getByRole('button', { name: 'Save Handout' })).toBeEnabled();
  await user.selectOptions(screen.getByLabelText('Inspect Swing'), '1');
  expect(screen.queryByTitle('Session Handout Preview')).toBeNull();
  expect(screen.queryByRole('button', { name: 'Save Handout' })).toBeNull();
  await user.click(preview);
  await user.selectOptions(screen.getByLabelText('Shift Each Event'), '2');
  expect(screen.queryByTitle('Session Handout Preview')).toBeNull();
  await user.click(preview);
  await user.type(screen.getByLabelText('Coach Cue'), ' Again.');
  expect(screen.queryByRole('button', { name: 'Save Handout' })).toBeNull();
});
