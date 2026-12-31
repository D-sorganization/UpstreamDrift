import { fireEvent, render, screen } from '@testing-library/react';
import { expect, it } from 'vitest';
import { TraceReview } from './TraceReview';

const button = (name: string) => screen.getByRole('button', { name });
const press = (name: string) => fireEvent.click(button(name));
const select = (name: string, value: string) =>
  fireEvent.change(screen.getByLabelText(name), { target: { value } });

async function start() {
  render(<TraceReview />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  press('Try Driver and Iron');
  await screen.findByText('Right arm angle (deg)');
  press('Choose Review Tools');
}

it('keeps phase, event sheet and trace cursors while swapping layouts', async () => {
  await start();
  press('Phase Checkpoints');
  select('Phase Intervals', '20');
  select('Checkpoint', '12');
  select('Review Time', '-40');
  press('Event Sheet');
  fireEvent.click(screen.getByLabelText('Include top'));
  press('Timing');
  expect(screen.getByText('60% of phase')).toBeVisible();
  expect(screen.getByLabelText('Include top')).not.toBeVisible();
  expect(button('Check event timing')).toBeVisible();
  press('Lesson');
  expect(screen.getByLabelText('Include top')).toBeChecked();
  expect(screen.getByLabelText('Include top')).toBeVisible();
  expect(screen.getByLabelText('Checkpoint')).not.toBeVisible();
  fireEvent.click(screen.getByLabelText('Show phase checkpoints'));
  expect(screen.getByLabelText('Checkpoint')).toHaveValue('12');
  expect(screen.getByText('60% of phase')).toBeVisible();
  expect(screen.getByLabelText('Review Time')).toHaveValue('-40');
  press('All Tools');
  expect(button('Sustained peaks')).toBeVisible();
  expect(button('Reference Group')).toBeVisible();
});

it('clears hidden recordings and retains layout preferences for the next lesson', async () => {
  await start();
  press('Reference Group');
  expect(screen.getByRole('region', { name: 'Group Comparison' })).toBeVisible();
  press('Measurement');
  expect(screen.queryByRole('region', { name: 'Group Comparison' })).toBeNull();
  expect(screen.getByText('Signal Area Timing')).toBeVisible();
  press('Clear Clips');
  expect(screen.queryByText('Right arm angle (deg)')).toBeNull();
  press('Try Driver and Iron');
  await screen.findByText('Right arm angle (deg)');
  press('Choose Review Tools');
  expect(button('Measurement')).toHaveAttribute('aria-pressed','true');
  press('All Tools');
  expect(button('Reference Group')).toHaveAttribute('aria-expanded','false');
});
