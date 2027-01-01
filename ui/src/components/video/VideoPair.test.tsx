import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { VideoPair } from './VideoPair';

beforeEach(() => {
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
  vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue();
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function setup() {
  const tree = render(<VideoPair primary="blob:primary" reference="blob:reference" />);
  function video(name: string, duration: number, time: number) {
    const el = screen.getByLabelText(name) as HTMLVideoElement;
    Object.defineProperty(el, 'duration', { configurable: true, value: duration });
    fireEvent.loadedMetadata(el);
    el.currentTime = time;
    fireEvent.timeUpdate(el);
    return el;
  }
  const a = video('Player Video', 3, 1.1);
  const b = video('Reference Video', 5, 3.8);
  return { a, b, ...tree };
}
const click = (name: string) => fireEvent.click(screen.getByRole('button', { name }));
function link() {
  click('Mark A');
  click('Mark B');
  click('Link Videos');
}

it('uses local marks and a shared range, including a fine correction and re-marking', () => {
  const { a, b } = setup();
  expect(screen.getByRole('button', { name: 'Link Videos' })).toBeDisabled();
  expect(b.muted).toBe(true);
  click('Mark A');
  click('Move B Later by 5 ms');
  expect(b.currentTime).toBeCloseTo(3.805);
  click('Mark B');
  click('Link Videos');
  expect(a.controls).toBe(false);
  const slider = screen.getByRole('slider', { name: 'Time From Marks' });
  expect(Number(slider.getAttribute('min'))).toBeCloseTo(-1.1);
  expect(Number(slider.getAttribute('max'))).toBeCloseTo(1.195);
  fireEvent.change(slider, { target: { value: '-0.2' } });
  expect(a.currentTime).toBeCloseTo(0.9);
  expect(b.currentTime).toBeCloseTo(3.605);
  click('To Marks');
  expect(a.currentTime).toBeCloseTo(1.1);
  expect(b.currentTime).toBeCloseTo(3.805);
  click('Edit Marks');
  expect(b.controls).toBe(true);
  expect(screen.queryByRole('slider')).toBeNull();
});

it('stops both decoders on rejection, surfaces the problem and allows retry', async () => {
  const { a, b } = setup();
  link();
  vi.mocked(b.play).mockResolvedValueOnce().mockRejectedValueOnce(new Error('bad file'));
  click('Play Both');
  expect(await screen.findByRole('alert')).toHaveTextContent(/play/i);
  expect(a.pause).toHaveBeenCalled();
  expect(screen.getByRole('button', { name: 'Play Both' })).toBeEnabled();
});

it('starts at one selected speed and pauses both on unmount', async () => {
  const { a, b, unmount } = setup();
  link();
  fireEvent.change(screen.getByLabelText('Review Speed'), { target: { value: '0.25' } });
  click('Play Both');
  await waitFor(() => expect(a.play).toHaveBeenCalledTimes(2));
  expect([a.playbackRate, b.playbackRate]).toEqual([0.25, 0.25]);
  vi.mocked(a.pause).mockClear();
  unmount();
  expect(a.pause).toHaveBeenCalledTimes(2);
});

it('clears a failed source and keeps invalid media out of linked mode', () => {
  const { a } = setup();
  click('Mark A');
  fireEvent.error(a);
  expect(screen.getByRole('alert')).toHaveTextContent(/Player Video/);
  expect(screen.getByRole('button', { name: 'Mark A' })).toBeDisabled();
  expect(screen.getByRole('button', { name: 'Link Videos' })).toBeDisabled();
});

it('distinguishes displayed frame times from the media clock and cancels callbacks', () => {
  const proto = HTMLVideoElement.prototype;
  const { requestVideoFrameCallback: request, cancelVideoFrameCallback: cancel } = proto;
  const frames: VideoFrameRequestCallback[] = [];
  const cancelled: number[] = [];
  proto.requestVideoFrameCallback = (callback) => frames.push(callback);
  proto.cancelVideoFrameCallback = (id) => {
    cancelled.push(id);
  };
  try {
    const { unmount } = setup();
    act(() => frames[0](0, { mediaTime: 1.08 } as VideoFrameCallbackMetadata));
    expect(screen.getByText('Frame · 1.080 s')).toBeVisible();
    expect(screen.getByText('1.100 s')).toBeVisible();
    unmount();
    expect(cancelled.sort()).toEqual([2, 3]);
  } finally {
    proto.requestVideoFrameCallback = request;
    proto.cancelVideoFrameCallback = cancel;
  }
});
