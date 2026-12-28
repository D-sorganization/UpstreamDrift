import { act, fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { BiomechanicsExplorer } from '../BiomechanicsExplorer';

const load = (label: string, values: (number | null)[], offset = 0, unit = 'rad') => {
  const payload = {
    times: [0, 0.1, 0.2, 0.3].map((t) => t + offset),
    provenance: { source: label, world_frame: 'Z up', convention: 'SI', calibration_id: 'test' },
    events: { impact: 2, top: 0 },
    channels: {
      turn: { unit, frame: 'lab', definition: 'Trunk turn', values, label: 'Turn' },
    },
  };
  const file = new File([JSON.stringify(payload)], 'swing.json');
  fireEvent.change(screen.getByLabelText(label), { target: { files: [file] } });
};

it('compares locally, preserves a gap, re-anchors and removes both clips', async () => {
  const network = vi.spyOn(globalThis, 'fetch');
  try {
    render(<BiomechanicsExplorer />);
    fireEvent.click(screen.getByText('Compare Two Swings'));
    load('Reference Clip', [0, null, 0.25, 0.3]);
    load('Player Clip', [0.1, 0.2, 0.75, 0.8], 7);
    expect(await screen.findByText('+0.5 rad')).toBeVisible();
    const plot = screen.getByRole('img', { name: /Turn/ });
    expect(plot.querySelectorAll('path')[0].getAttribute('d')?.match(/M/g)).toHaveLength(2);
    fireEvent.change(screen.getByLabelText('Review Time'), { target: { value: '-100' } });
    expect(screen.getByText('Gap')).toBeVisible();
    fireEvent.change(screen.getByLabelText('Align At'), { target: { value: 'top' } });
    expect(screen.getByText('+0.1 rad')).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: 'Clear Clips' }));
    expect(screen.queryByRole('img', { name: /Turn/ })).toBeNull();
    expect(network).not.toHaveBeenCalled();
  } finally {
    network.mockRestore();
  }
});

it('recalculates event bands for each clock and clears the view on replacement', async () => {
  render(<BiomechanicsExplorer />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  load('Reference Clip', [0, 5, 10, 4]);
  load('Player Clip', [0, 10, 20, 19], 7);
  fireEvent.click(await screen.findByText('Event Bands'));
  expect(screen.getAllByText(/Sample interval exceeds/)[0]).toBeVisible();
  fireEvent.change(screen.getByLabelText('Maximum Interval'), { target: { value: '100' } });
  fireEvent.click(screen.getByRole('button', { name: 'Inspect 50%' }));
  expect(screen.getByText('A · 5 rad')).toBeVisible();
  expect(screen.getByText('B · 10 rad')).toBeVisible();
  expect(screen.getByText('3 samples · 200 ms')).toBeVisible();
  fireEvent.change(screen.getByLabelText('Align At'), { target: { value: 'top' } });
  expect(screen.getAllByText(/positive event reading/)).toHaveLength(2);
  expect(screen.queryByText('B · 10 rad')).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Clear Clips' }));
  expect(screen.queryByText('Event Bands')).toBeNull();
});

it('forgets pending reads on clear and rejects broken replacements', async () => {
  render(<BiomechanicsExplorer />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  let finish!: (body: string) => void;
  const pending = new Promise<string>((resolve) => {
    finish = resolve;
  });
  fireEvent.change(screen.getByLabelText('Reference Clip'), {
    target: { files: [{ size: 50, text: () => pending }] },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Clear Clips' }));
  await act(async () =>
    finish(
      JSON.stringify({
        times: [1, 2],
        events: { impact: 0 },
        channels: {},
        provenance: { source: 'old', world_frame: 'Z up', convention: 'SI', calibration_id: 'test' },
      }),
    ),
  );
  load('Player Clip', [0, 1, 2, 3]);
  await act(async () => {});
  expect(screen.queryByRole('alert')).toBeNull();
  load('Reference Clip', [1, 2, 3, 4]);
  expect(await screen.findByRole('img', { name: /Turn/ })).toBeInTheDocument();
  fireEvent.change(screen.getByLabelText('Reference Clip'), {
    target: { files: [new File(['{'], 'broken.json')] },
  });
  expect(await screen.findByRole('alert')).toHaveTextContent('Cannot read');
  expect(screen.queryByRole('img', { name: /Turn/ })).toBeNull();
});

it('steps on the reference clock, marks measured samples and resets on replacement', async () => {
  render(<BiomechanicsExplorer />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  load('Reference Clip', [0, null, 0.25, 0.3]);
  load('Player Clip', [0.1, 0.2, 0.75, 0.8]);
  expect(await screen.findByText('+0.5 rad')).toBeVisible();
  const cursor = screen.getByRole('slider', { name: 'Review Time' });
  fireEvent.keyDown(cursor, { key: 'ArrowLeft' });
  expect(screen.getByText('Gap')).toBeVisible();
  expect(screen.getByText('Cursor · -100 ms')).toBeVisible();
  fireEvent.keyDown(cursor, { key: 'ArrowRight' });
  expect(screen.getByText('+0.5 rad')).toBeVisible();
  fireEvent.change(screen.getByLabelText('Align At'), { target: { value: 'top' } });
  load('Player Clip', [0, 0, 1, 1]);
  expect(await screen.findByText('+0.75 rad')).toBeVisible();
  expect(screen.getByLabelText('Align At')).toHaveValue('impact');
});

it('shows unitless ratios without a spurious 1 suffix', async () => {
  render(<BiomechanicsExplorer />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  load('Reference Clip', [0, 0.3, 0.5, 0.1], 0, '1');
  load('Player Clip', [0, 0.2, 1, 0.1], 0, '1');
  expect(await screen.findByText('Turn (Unitless)')).toBeVisible();
  expect(screen.getByText('+0.5')).toBeVisible();
  expect(screen.queryByText('1 1')).toBeNull();
});

it('offers an optical pair only before loading and resets it on clear', async () => {
  render(<BiomechanicsExplorer />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  const examples = () => screen.queryByRole('button', { name: 'Try Driver and Iron' });
  fireEvent.click(examples()!);
  expect(await screen.findByText('Right arm angle (deg)')).toBeVisible();
  expect(screen.getByText(/different clubs/i)).toBeVisible();
  fireEvent.change(screen.getByLabelText('Align At'), { target: { value: 'tour_baseline_impact' } });
  expect(screen.getByLabelText('Align At')).toHaveValue('tour_baseline_impact');
  fireEvent.change(screen.getByLabelText('Channel'), { target: { value: 'l_elbow' } });
  expect(screen.getByText('Left arm angle (deg)')).toBeVisible();
  expect(examples()).toBeNull();
  load('Player Clip', [1, 2, 3, 4]);
  expect(await screen.findByText(/No matching scalar/)).toBeVisible();
  expect(screen.queryByText('Save Iron Example')).toBeNull();
  expect(screen.getByText('Save Driver Example')).toBeVisible();
  fireEvent.click(screen.getByText('Clear Clips'));
  expect(examples()).toBeVisible();
  expect(screen.queryByText('Save Driver Example')).toBeNull();
});

it('keeps examples out of the way of pending and rejected files', async () => {
  render(<BiomechanicsExplorer />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  const file = { size: 5, text: () => Promise.resolve('oops') };
  fireEvent.change(screen.getByLabelText('Player Clip'), { target: { files: [file] } });
  expect(screen.queryByText('Try Driver and Iron')).toBeNull();
  expect(await screen.findByRole('alert')).toHaveTextContent('Cannot read');
  expect(screen.queryByText('Try Driver and Iron')).toBeNull();
});
