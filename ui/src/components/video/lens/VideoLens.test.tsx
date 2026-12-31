import { createRef } from 'react';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { VideoLens } from './VideoLens';

vi.mock('@/utils/nativeDialogRef', () => ({
  nativeDialogRef: (node: HTMLDialogElement | null) => {
    if (node) node.open = true;
  },
}));

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function mount(callbacks = true) {
  const player = createRef<HTMLVideoElement>();
  const video = document.createElement('video');
  player.current = video;
  const draw = vi.fn();
  const clear = vi.fn();
  const schedule = vi.fn();
  const cancel = vi.fn();
  const source = 'blob:clip';
  const paint = { drawImage: draw, clearRect: clear };
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(paint as unknown as CanvasRenderingContext2D);
  Object.defineProperties(video, {
    src: { value: source }, currentSrc: { value: source },
    videoWidth: { value: 960 }, videoHeight: { value: 540 },
    readyState: { value: 4 }, duration: { value: 6 }, currentTime: { value: 2, writable: true },
    requestVideoFrameCallback: { value: callbacks ? schedule : undefined },
    cancelVideoFrameCallback: { value: callbacks ? cancel : undefined },
  });
  schedule.mockReturnValue(81);
  const tree = render(<VideoLens player={player} source={source} />);
  expect(draw).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: 'Detail Lens' }));
  return { tree, player, video, draw, clear, schedule, cancel };
}

it('uses a single decoder, redraws a paused crop and preserves playback time', () => {
  const { draw, video } = mount();
  const zoom = screen.getByRole('slider', { name: 'Zoom' });
  fireEvent.change(zoom, { target: { value: '2' } });
  fireEvent.change(screen.getByRole('slider', { name: 'Horizontal target' }), { target: { value: '100' } });
  expect(draw).toHaveBeenLastCalledWith(video, 690, 135, 270, 270, 0, 0, expect.any(Number), expect.any(Number));
  expect(document.querySelectorAll('video')).toHaveLength(0);
  expect(video.currentTime).toBe(2);
  fireEvent.click(screen.getByRole('button', { name: 'Recenter' }));
  expect(draw).toHaveBeenLastCalledWith(video, 345, 135, 270, 270, 0, 0, expect.any(Number), expect.any(Number));
});

it('paints presented frames, cancels on close and ignores late frame callbacks', () => {
  const { schedule, cancel, draw } = mount();
  draw.mockClear();
  act(() => schedule.mock.calls[0][0](0, { mediaTime: 2.1 }));
  expect(draw).toHaveBeenCalledTimes(2);
  fireEvent.click(screen.getByRole('button', { name: 'Close Lens' }));
  expect(cancel).toHaveBeenCalledWith(81);
  draw.mockClear();
  act(() => schedule.mock.calls[1][0](0, { mediaTime: 2.2 }));
  expect(draw).not.toHaveBeenCalled();
  expect(schedule).toHaveBeenCalledTimes(2);
});

it('blanks both surfaces while seeking and on error, then repaints after a paused seek', () => {
  const { video, draw, clear } = mount(false);
  clear.mockClear();
  fireEvent.seeking(video);
  expect(clear).toHaveBeenCalledTimes(2);
  draw.mockClear();
  fireEvent.seeked(video);
  expect(draw).toHaveBeenCalledTimes(2);
  fireEvent.error(video);
  expect(screen.getByRole('alert')).toHaveTextContent(/frame/i);
  expect(clear).toHaveBeenCalledTimes(4);
});

it('drops prior content and listeners on a new source', () => {
  const { tree, player, video, draw } = mount(false);
  tree.rerender(<VideoLens player={player} source="blob:other" />);
  expect(screen.queryByRole('dialog')).toBeNull();
  draw.mockClear();
  fireEvent.timeUpdate(video);
  expect(draw).not.toHaveBeenCalled();
});

it('changes the existing player clock only when the coach seeks', () => {
  const { video } = mount();
  fireEvent.change(screen.getByRole('slider', { name: 'Player time in seconds' }), { target: { value: '4' } });
  expect(video.currentTime).toBe(4);
  fireEvent.seeked(video);
  expect(screen.getByText('Player 4.000 s')).toBeInTheDocument();
});

it('keeps the canvas layout stable while the transport is being dragged', () => {
  const { video } = mount();
  const full = screen.getByLabelText('Full frame and crop window');
  fireEvent.seeking(video);
  expect(screen.getByRole('status')).toHaveTextContent(/waiting/i);
  expect(full.closest('.hidden')).toBeNull();
  expect(full).toHaveAttribute('aria-disabled', 'true');
  fireEvent.seeked(video);
  expect(full).toHaveAttribute('aria-disabled', 'false');
});

it('shows the requested time at once, so quick key presses and drags add up', () => {
  const { video } = mount();
  const slider = screen.getByRole('slider', { name: 'Player time in seconds' });
  fireEvent.change(slider, { target: { value: '4' } });
  // No seeked event yet. The decoder may still be working on this position.
  expect(slider).toHaveValue('4');
  fireEvent.change(slider, { target: { value: '4.06' } });
  expect(slider).toHaveValue('4.06');
  expect(video.currentTime).toBe(4.06);
});

it('mounts outside the controls panel, which is hidden across the layout breakpoint', () => {
  const player = createRef<HTMLVideoElement>();
  player.current = document.createElement('video');
  render(<aside><VideoLens player={player} source="blob:clip" /></aside>);
  fireEvent.click(screen.getByRole('button', { name: 'Detail Lens' }));
  expect(screen.getByRole('dialog').closest('aside')).toBeNull();
});
