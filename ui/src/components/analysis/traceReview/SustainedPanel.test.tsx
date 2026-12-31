import { fireEvent, render, screen, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { SustainedPanel } from './SustainedPanel';

const colors = ['#54dfd0', '#ffb36b'];

const line = (values: (number | null)[], step = 5) =>
  values.map((value, i) => ({ value, ms: step * (i - 2) }));
const pair = [line([0, 1, 2, 1, 0]), line([0, 4, 8, 4, 0])];
const choose = (duration: string) =>
  fireEvent.click(screen.getByRole('button', { name: 'Inspect ' + duration }));
const details = () => within(screen.getByRole('group', { name: 'Selected peaks' }));

describe('coach review of sustained peaks', () => {
  it('computes only on request and compares means with their windows', () => {
    render(<SustainedPanel colors={colors} lines={pair} span={500} unit="m/s" label="Hand speed" />);
    expect(screen.queryByRole('group', { name: 'Selected peaks' })).toBeNull();
    fireEvent.click(screen.getByText('Sustained peaks'));
    choose('10 ms');
    expect(details().getByText('1.5 m/s')).toBeVisible();
    expect(details().getByText('6 m/s')).toBeVisible();
    expect(details().getByText('+4.5 m/s')).toBeVisible();
    expect(details().getAllByText('−5 to 5 ms')).toHaveLength(2);
    expect(details().getByRole('img', { name: /Hand speed/ })).toBeVisible();
    choose('Sample');
    expect(details().getByText('+6 m/s')).toBeVisible();
    fireEvent.click(screen.getByText('Sustained peaks'));
    expect(screen.queryByRole('group', { name: 'Selected peaks' })).toBeNull();
  });

  it('separates an unavailable difference from zero and identifies edge ties', () => {
    render(
      <SustainedPanel
        colors={colors}
        lines={[line([1, 1, 1, 1]), line([1, null, 1, 1])]}
        span={100}
        unit="1"
        label="Relative speed"
      />,
    );
    fireEvent.click(screen.getByText('Sustained peaks'));
    choose('10 ms');
    expect(details().getByText('Tied · earliest')).toBeVisible();
    expect(details().getByText('At boundary')).toBeVisible();
    expect(details().getByText('No complete interval')).toBeVisible();
    expect(details().getByText('No difference available')).toBeVisible();
  });

  it('recomputes after changing the gap limit and search span', () => {
    const lines = [line([1, 2, 3, 4], 12), line([3, 2, 1, 1], 12)];
    const props = { lines, unit: 'deg/s', label: 'Turn' };
    const { rerender } = render(<SustainedPanel colors={colors} {...props} span={Infinity} />);
    fireEvent.click(screen.getByText('Sustained peaks'));
    choose('25 ms');
    expect(details().getAllByText('No complete interval')).toHaveLength(2);
    fireEvent.change(screen.getByLabelText('Largest step'), { target: { value: '20' } });
    expect(details().queryByText('No complete interval')).toBeNull();
    rerender(<SustainedPanel colors={colors} {...props} span={12} />);
    expect(details().getAllByText('No complete interval')).toHaveLength(2);
  });

  it('keeps the rest of the review usable if a calculation overflows', () => {
    const huge = line([1e308, 1e308, 1e308]);
    render(<SustainedPanel colors={colors} lines={[huge, huge]} span={500} unit="m/s" label="Speed" />);
    fireEvent.click(screen.getByText('Sustained peaks'));
    expect(screen.getByRole('alert')).toHaveTextContent(/range/i);
  });
});

it('follows the channel and resets on clip replacement in the explorer', async () => {
  const { TraceReview } = await import('./TraceReview');
  render(<TraceReview />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  const channel = { frame: 'lab', unit: 'm/s', definition: 'Speed', values: [0, 2, 4, 2, 0] };
  const file = new File(
    [
      JSON.stringify({
        times: [0, 0.005, 0.01, 0.015, 0.02],
        events: { top: 2 },
        provenance: {
          source: 'demo',
          calibration_id: 'test',
          world_frame: 'lab',
          convention: 'SI',
        },
        channels: { hand: channel, club: { ...channel, values: [0, 5, 10, 5, 0] } },
      }),
    ],
    'swing.json',
  );
  function load(label: string) {
    fireEvent.change(screen.getByLabelText(label), { target: { files: [file] } });
  }
  load('Reference Clip');
  load('Player Clip');
  fireEvent.click(await screen.findByText('Sustained peaks'));
  choose('10 ms');
  expect(details().getAllByText('3 m/s')).toHaveLength(2);
  fireEvent.change(screen.getByLabelText('Channel'), { target: { value: 'club' } });
  expect(details().getAllByText('7.5 m/s')).toHaveLength(2);
  load('Player Clip');
  expect(await screen.findByText('Sustained peaks')).toHaveAttribute('aria-expanded', 'false');
});
