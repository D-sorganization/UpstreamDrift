import { render, screen, fireEvent, act } from '@testing-library/react';
import { expect, it, vi, afterEach } from 'vitest';
import { SignalSession } from './SignalSession';

const data = {
  provenance: { source: 'Studio', calibration_id: 'R4', world_frame: 'Lab', convention: 'SI' },
  times: [4, 4.005, 4.01, 4.015, 4.02],
  events: { end: 4, start: 0, check: 2 },
  channels: {
    rate: { unit: 'rad/s', definition: 'Thorax speed', frame: 'Lab', values: [1, 3, 6, null, 2] },
    yaw: { unit: 'rad', definition: 'Waist yaw', frame: 'Lab', values: [0, 1, 2, 3, 4] },
  },
};
function load(input: unknown) {
  fireEvent.change(screen.getByLabelText('GolfMetrics JSON'), {
    target: { files: [new File([JSON.stringify(input)], 'swing.json')] },
  });
}
function setup() {
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
  const apply = vi.fn();
  render(<SignalSession source="blob:local" initial={1} onApply={apply} />);
  const player = screen.getByLabelText('Signal preview') as HTMLVideoElement;
  Object.defineProperty(player, 'duration', { value: 2 });
  fireEvent.loadedMetadata(player);
  return { apply, player };
}
const button = (name: string) => screen.getByRole('button', { name });
function seek(value: number) {
  fireEvent.change(screen.getByLabelText('Video position'), { target: { value: String(value) } });
}
afterEach(() => vi.restoreAllMocks());

it('links a local video, checks a third observation and seeks the visible peak', async () => {
  const { apply, player } = setup();
  const network = vi.spyOn(globalThis, 'fetch');
  load(data);
  await screen.findByText(/Studio/);
  fireEvent.click(button('Set first'));
  expect(screen.getByText('1 rad/s')).toBeVisible();
  seek(1.04);
  fireEvent.change(screen.getByLabelText('Recorded event'), { target: { value: 'end' } });
  fireEvent.click(button('Set second'));
  expect(screen.getByText(/0.5000×/)).toBeVisible();
  fireEvent.click(button('Maximum'));
  expect(player.currentTime).toBeCloseTo(1.02);
  expect(screen.getByText('6 rad/s')).toBeVisible();
  expect(screen.getByLabelText('Measured sample')).toBeInTheDocument();
  seek(1.022);
  fireEvent.change(screen.getByLabelText('Recorded event'), { target: { value: 'check' } });
  fireEvent.click(button('Check event'));
  expect(screen.getByText(/\+2.00 ms/)).toBeVisible();
  seek(1.03);
  expect(screen.getByText('Missing value')).toBeVisible();
  expect(screen.queryByLabelText('Measured sample')).toBeNull();
  fireEvent.change(screen.getByLabelText('Signal'), { target: { value: 'yaw' } });
  expect(screen.getByText('3 rad')).toBeVisible();
  fireEvent.click(button('Use position'));
  expect(apply).toHaveBeenCalledWith(1.03);
  expect(network).not.toHaveBeenCalled();
});

it('keeps a valid pin when a second one fails and clears stale matches on replacement', async () => {
  setup();
  load(data);
  await screen.findByText(/Studio/);
  fireEvent.click(button('Set first'));
  fireEvent.click(button('Set second'));
  expect(screen.getByRole('alert')).toHaveTextContent(/later/);
  expect(screen.getByText('1 rad/s')).toBeVisible();
  load({ ...data, events: {} });
  expect(await screen.findByText(/needs a named event/)).toBeVisible();
  expect(screen.queryByText('1 rad/s')).toBeNull();
  load({ ...data, channels: {} });
  expect(await screen.findByText(/needs a scalar/)).toBeVisible();
  load({});
  expect(await screen.findByRole('alert')).toHaveTextContent(/GolfMetrics/);
  expect(screen.queryByText(/Studio/)).toBeNull();
});

it('shows gaps, honors the recording window and steps across real samples', async () => {
  setup();
  load(data);
  await screen.findByText(/Studio/);
  fireEvent.click(button('Set first'));
  const slider = screen.getByLabelText('Signal position');
  fireEvent.keyDown(slider, { key: 'ArrowRight' });
  expect(screen.getByText('3 rad/s')).toBeVisible();
  fireEvent.change(screen.getByLabelText('Maximum step'), { target: { value: '4' } });
  expect(
    screen.getByRole('img', { name: /rate/ }).querySelector('path')?.getAttribute('d')?.match(/M/g),
  ).toHaveLength(4);
  seek(1.0075);
  expect(screen.getByText('Clock gap')).toBeVisible();
  seek(1.021);
  expect(screen.getByText('Outside alignment')).toBeVisible();
  fireEvent.click(button('Clear pins'));
  expect(screen.queryByLabelText('Signal position')).toBeNull();
});

it('takes playback readings on decoded frames and releases callbacks', () => {
  const { player } = setup();
  let handle!: VideoFrameRequestCallback;
  player.requestVideoFrameCallback = vi.fn((fn) => {
    handle = fn;
    return 15;
  });
  player.cancelVideoFrameCallback = vi.fn();
  Object.defineProperty(player, 'paused', { value: false, configurable: true });
  fireEvent.play(player);
  act(() => handle(200, { mediaTime: 1.012 } as VideoFrameCallbackMetadata));
  expect(screen.getByLabelText('Video position')).toHaveValue('1.012');
  Object.defineProperty(player, 'paused', { value: true });
  fireEvent.pause(player);
  expect(player.cancelVideoFrameCallback).toHaveBeenCalledWith(15);
});

it('separates a pending seek, a requested time and the timestamp actually presented', () => {
  const { player } = setup();
  let handle!: VideoFrameRequestCallback;
  player.requestVideoFrameCallback = vi.fn((fn) => {
    handle = fn;
    return 23;
  });
  player.cancelVideoFrameCallback = vi.fn();
  seek(1.02);
  fireEvent.seeking(player);
  expect(screen.getByText('Seeking…')).toBeVisible();
  expect(screen.getByLabelText('Signal preview')).toHaveAttribute('aria-busy', 'true');
  fireEvent.seeked(player);
  act(() => handle(200, { mediaTime: 1.016666 } as VideoFrameCallbackMetadata));
  expect(screen.getByText('Frame 1.0167 s')).toBeVisible();
  expect(screen.getByLabelText('Video position')).toHaveValue('1.02');
  expect(screen.getByLabelText('Signal preview')).toHaveAttribute('aria-busy', 'false');
});

it('ignores an older presentation callback after a second seek', () => {
  const { player } = setup();
  const queue: VideoFrameRequestCallback[] = [];
  player.requestVideoFrameCallback = vi.fn((fn) => queue.push(fn));
  player.cancelVideoFrameCallback = vi.fn();
  seek(0.3);
  fireEvent.seeking(player);
  seek(1.2);
  fireEvent.seeking(player);
  fireEvent.seeked(player);
  expect(player.cancelVideoFrameCallback).toHaveBeenCalledWith(1);
  act(() => queue[1](200, { mediaTime: 1.2 } as VideoFrameCallbackMetadata));
  act(() => queue[0](205, { mediaTime: 0.3 } as VideoFrameCallbackMetadata));
  expect(screen.getByText('Frame 1.2000 s')).toBeVisible();
  expect(screen.getByLabelText('Video position')).toHaveValue('1.2');
});
