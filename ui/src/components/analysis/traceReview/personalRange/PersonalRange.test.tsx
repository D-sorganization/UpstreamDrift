import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { it, expect, vi, afterEach } from 'vitest';
import { TraceReview } from '../TraceReview';
import { saveBlob } from '@/utils/saveBlob';
vi.mock('@/utils/saveBlob', () => ({ saveBlob: vi.fn() }));

const player = {
  times: [0, 0.01, 0.016],
  events: { strike: 1 },
  channels: { turn: { values: [30, 37, 45], unit: 'deg', frame: 'arm', definition: 'Arm angle' } },
  provenance: {
    source: 'PRIVATE',
    world_frame: 'Y up',
    convention: 'RH',
    calibration_id: 'DEVICE',
  },
};
const file = (data: unknown) => new File([JSON.stringify(data)], 'trial.json');
const load = (label: string, item: unknown) =>
  fireEvent.change(screen.getByLabelText(label), { target: { files: [item] } });
const edit = (label: string, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } });
const click = (name: string) => fireEvent.click(screen.getByRole('button', { name }));
async function open() {
  render(<TraceReview />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  load('Player Clip', file(player));
  fireEvent.click(await screen.findByText('Personal Event Range'));
}
afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

it('reviews only the player and discards stale results on edits and replacement', async () => {
  await open();
  expect(screen.getByLabelText('Lower Limit')).toHaveValue('');
  edit('Lower Limit', '30');
  edit('Upper Limit', '40');
  edit('Coaching Cue', 'Same view');
  click('Check Range');
  expect(screen.getByText('Varies by sample')).toBeVisible();
  expect(screen.getByText('37 deg')).toBeVisible();
  expect(screen.getByText('Above')).toBeVisible();
  expect(screen.getByText('−10 ms')).toBeVisible();
  click('Save Plan');
  const [blob, name] = vi.mocked(saveBlob).mock.calls[0];
  expect(name).toBe('personal-range.json');
  expect(await blob.text()).not.toMatch(/PRIVATE|DEVICE|values/);
  edit('Upper Limit', '45');
  expect(screen.queryByText('Varies by sample')).toBeNull();
  click('Check Range');
  expect(screen.getByText('All inside')).toBeVisible();
  load('Player Clip', file(player));
  await screen.findByText('Personal Event Range');
  expect(screen.queryByText('All inside')).toBeNull();
  load('Load Plan', new File([blob], name));
  await screen.findByDisplayValue('Same view');
  expect(screen.queryByText('Varies by sample')).toBeNull();
  fireEvent.click(screen.getByText('Personal Event Range'));
  click('Check Range');
  expect(screen.getByText('Varies by sample')).toBeVisible();
  click('Clear Clips');
  expect(screen.queryByText('Personal Event Range')).toBeNull();
});

it('discards a failed import and rejects an outdated load', async () => {
  await open();
  edit('Lower Limit', '20');
  edit('Upper Limit', '50');
  click('Check Range');
  let finish!: (value: string) => void;
  load('Load Plan', {
    size: 12,
    text: () =>
      new Promise<string>((resolve) => {
        finish = resolve;
      }),
  });
  expect(screen.queryByText('All inside')).toBeNull();
  load('Load Plan', file({ bad: true }));
  expect(await screen.findByRole('alert')).toHaveTextContent(/incomplete/i);
  await act(async () => finish('{'));
  expect(screen.getByRole('alert')).toHaveTextContent(/incomplete/i);
  expect(screen.getByLabelText('Lower Limit')).toHaveValue('');
  expect(screen.queryByRole('button', { name: 'Save Plan' })).toBeNull();
});

it('survives batched file replacement with a different channel definition', async () => {
  await open();
  edit('Lower Limit', '20');
  edit('Upper Limit', '50');
  click('Check Range');
  const payload = {
    ...player,
    channels: { turn: { ...player.channels.turn, definition: 'Other' } },
  };
  await act(async () =>
    load('Player Clip', { size: 20, text: async () => JSON.stringify(payload) }),
  );
  expect(screen.getByLabelText('Lower Limit')).toHaveValue('');
  expect(screen.queryByText('All inside')).toBeNull();
});

it('keeps a full reading available and never rounds an outside sample onto the limit', async () => {
  render(<TraceReview />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  load(
    'Player Clip',
    file({
      ...player,
      channels: { turn: { ...player.channels.turn, values: [29.9999999999, 37.123456789, 45] } },
    }),
  );
  fireEvent.click(await screen.findByText('Personal Event Range'));
  edit('Lower Limit', '30');
  edit('Upper Limit', '40');
  click('Check Range');
  expect(
    screen.getAllByText('29.9999999999 deg').find((element) => element.closest('li')),
  ).toBeVisible();
  expect(screen.getByText('37.123 deg')).toBeVisible();
  fireEvent.click(screen.getByLabelText('Full Precision'));
  expect(screen.getByText('37.123456789 deg')).toBeVisible();
});
