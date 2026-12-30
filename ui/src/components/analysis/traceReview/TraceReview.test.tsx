import { act, fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import * as downloads from '@/utils/saveBlob';
import { BiomechanicsExplorer } from '../BiomechanicsExplorer';

const load = (
  label: string,
  values: (number | null)[],
  offset = 0,
  unit = 'rad',
  times = [0, 0.1, 0.2, 0.3],
) => {
  const payload = {
    times: times.map((t) => t + offset),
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
    fireEvent.click(screen.getByRole('button', { name: 'Reference Group' }));
    expect(screen.getByLabelText('Add One Golfer')).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: 'Clear Clips' }));
    expect(screen.queryByLabelText('Add One Golfer')).toBeNull();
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
        provenance: {
          source: 'old',
          world_frame: 'Z up',
          convention: 'SI',
          calibration_id: 'test',
        },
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

it('inspects measured phase checkpoints without moving the event cursor', async () => {
  render(<BiomechanicsExplorer />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  load('Reference Clip', [0, null, 0.25, 0.3]);
  load('Player Clip', [0.1, 0.2, 0.75, 0.8], 7);
  fireEvent.click(await screen.findByRole('button', { name: 'Phase Checkpoints' }));
  const select = (label: string, value: string) =>
    fireEvent.change(screen.getByLabelText(label), { target: { value } });
  expect(screen.getByLabelText('Phase Start')).toHaveValue('top');
  expect(screen.getByLabelText('Phase End')).toHaveValue('impact');
  expect(screen.getByText('Gap at sample 1')).toBeVisible();
  expect(screen.getByText('0.2 rad')).toBeVisible();
  select('Phase Intervals', '4');
  select('Checkpoint', '1');
  expect(screen.getAllByText('No sample in tolerance')).toHaveLength(2);
  select('Checkpoint', '4');
  expect(screen.getByText('100% of phase')).toBeVisible();
  expect(screen.getByLabelText('Review Time')).toHaveValue('0');
  select('Phase Start', 'impact');
  expect(screen.getByText(/Choose events in forward order/)).toBeVisible();
  expect(screen.queryByLabelText('Checkpoint')).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Clear Clips' }));
  expect(screen.queryByLabelText('Phase Start')).toBeNull();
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

it('exports selected readings and leaves the review clock and input paths alone', async () => {
  const save = vi.spyOn(downloads, 'saveBlob').mockImplementation(() => {});
  try {
    render(<BiomechanicsExplorer />);
    fireEvent.click(screen.getByText('Compare Two Swings'));
    load('Reference Clip', [null, 0.1, 0.25, 0.3]);
    load('Player Clip', [0, 0.2, 0.75, 0.8], 7);
    fireEvent.click(await screen.findByRole('button', { name: 'Event Sheet' }));
    const button = (name: string) => screen.getByRole('button', { name });
    const tick = (name: string) => fireEvent.click(screen.getByRole('checkbox', { name }));
    tick('Include top');
    expect(screen.getByRole('img', { name: 'Turn event comparison' })).toBeInTheDocument();
    fireEvent.click(button('Save Event SVG'));
    const [drawing, filename] = save.mock.calls[0];
    expect(filename).toBe('swing-events.svg');
    const xml = new DOMParser().parseFromString(await drawing.text(), 'image/svg+xml');
    expect(xml.querySelector('parsererror')).toBeNull();
    expect(xml.documentElement.textContent).toContain('Gap');
    expect(xml.documentElement.textContent).not.toMatch(/swing.json|Reference Clip|Player Clip/);
    tick('Include impact');
    fireEvent.change(screen.getByLabelText('Align At'), { target: { value: 'top' } });
    fireEvent.click(button('Save Event JSON'));
    const result = JSON.parse(await save.mock.calls[1][0].text());
    expect(result.anchor).toBe('top');
    expect(result.rows).toHaveLength(1);
    expect(result.rows[0].a.value).toBeNull();
    expect(result.rows[0].b.ms).toBe(0);
    expect(result.rows[0].difference).toBeNull();
    tick('Include top');
    expect(button('Save Event SVG')).toBeDisabled();
    expect(button('Save Event JSON')).toBeDisabled();
    load('Player Clip', [0, 0, 1, 1]);
    expect(await screen.findByText('+0.75 rad')).toBeVisible();
    expect(button('Event Sheet')).toHaveAttribute('aria-expanded', 'false');
  } finally {
    save.mockRestore();
  }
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

it('checks event placement without moving the plot and forgets scenarios on channel reset', async () => {
  render(<BiomechanicsExplorer />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  load('Reference Clip', [1, 2, 3, 4]);
  load('Player Clip', [2, 3, 4, 5], 7);
  const show = await screen.findByRole('button', { name: 'Check event timing' });
  fireEvent.click(show);
  expect(screen.getByText('Both signs')).toBeVisible();
  expect(screen.getByText('9 of 9 pairs')).toBeVisible();
  fireEvent.click(screen.getByRole('button', { name: /A \+1, B -1,/ }));
  expect(screen.getByLabelText('Selected difference')).toHaveTextContent('-1 rad');
  expect(screen.getByLabelText('Review Time')).toHaveValue('0');
  fireEvent.click(screen.getByRole('button', { name: '±2 samples' }));
  expect(screen.getByText('16 of 25 pairs')).toBeVisible();
  expect(screen.getByLabelText('Selected difference')).toHaveTextContent('+1 rad');
  fireEvent.change(screen.getByLabelText('Review Time'), { target: { value: '100' } });
  expect(screen.getByText('9 of 25 pairs')).toBeVisible();
  fireEvent.change(screen.getByLabelText('Align At'), { target: { value: 'top' } });
  expect(screen.queryByLabelText('Selected difference')).toBeNull();
});

it.each([
  [-100, -110, '+7 rad'],
  [100, 110, '-3 rad'],
])('keeps the original pair at the %i ms chart edge without drawing offscreen', async (ms, at, delta) => {
  render(<BiomechanicsExplorer />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  load('Reference Clip', [0, 2, 3, 5], 0, 'rad', [-0.2, -0.1, 0, 0.1]);
  load('Player Clip', [8, 9, 4, 2], 0, 'rad', [-0.2, -0.11, 0, 0.11]);
  fireEvent.change(await screen.findByLabelText('Window'), { target: { value: '100' } });
  fireEvent.change(screen.getByLabelText('Review Time'), { target: { value: String(ms) } });
  fireEvent.click(screen.getByRole('button', { name: 'Check event timing' }));
  expect(screen.getByText('Original ' + delta)).toBeVisible();
  expect(screen.getByText(delta)).toBeVisible();
  expect(screen.getByText(at + ' ms · Outside window')).toBeVisible();
  const plot = screen.getByRole('img', { name: /Turn/ });
  expect(plot.parentElement!.querySelectorAll('span')).toHaveLength(1);
});

it('distinguishes an unobserved scenario from a negative difference without color', async () => {
  render(<BiomechanicsExplorer />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  load('Reference Clip', [1, null, 3, 4]);
  load('Player Clip', [1, 2, 3, 4]);
  fireEvent.click(await screen.findByRole('button', { name: 'Check event timing' }));
  expect(screen.getByText('6 of 9 pairs')).toBeVisible();
  const missing = screen.getByRole('button', { name: 'A -1, B 0, unavailable' });
  expect(missing).toHaveTextContent('×');
  fireEvent.click(missing);
  expect(screen.getByText('Missing value')).toBeVisible();
  expect(screen.getByRole('button', { name: 'A +1, B 0, -1 rad' })).toHaveTextContent('−');
});

it('steps the existing plot from the timing panel at narrow widths', async () => {
  render(<BiomechanicsExplorer />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  load('Reference Clip', [1, 2, 3, 4]);
  load('Player Clip', [1, 2, 3, 4]);
  fireEvent.click(await screen.findByRole('button', { name: 'Check event timing' }));
  const slider = screen.getByLabelText('Review Time') as HTMLInputElement;
  fireEvent.click(screen.getByRole('button', { name: 'Previous A sample' }));
  expect(slider.valueAsNumber).toBeCloseTo(-100);
  fireEvent.click(screen.getByRole('button', { name: 'Next A sample' }));
  expect(slider.valueAsNumber).toBe(0);
  fireEvent.click(screen.getByRole('button', { name: 'Next A sample' }));
  expect(screen.getByRole('button', { name: 'Next A sample' })).toBeDisabled();
  fireEvent.click(screen.getByRole('button', { name: 'Reset timing cursor' }));
  expect(slider.valueAsNumber).toBe(0);
});

it('reports when moving an extreme clock origin collapses distinct timestamps', async () => {
  render(<BiomechanicsExplorer />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  for (const label of ['Reference Clip', 'Player Clip']) {
    const file = new File(
      [
        JSON.stringify({
          times: [0, 1, 1e16],
          events: { impact: 2 },
          provenance: { source: label, world_frame: 'Z up', convention: 'SI', calibration_id: 'a' },
          channels: { turn: { unit: 'deg', frame: 'lab', definition: 'Turn', values: [1, 2, 3] } },
        }),
      ],
      'clock.json',
    );
    fireEvent.change(screen.getByLabelText(label), { target: { files: [file] } });
  }
  fireEvent.click(await screen.findByRole('button', { name: 'Check event timing' }));
  expect(screen.getByRole('alert')).toHaveTextContent('increasing');
});
