import { createRef } from 'react';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, it, expect, vi } from 'vitest';
import { VideoGuides } from '../VideoGuides';
import { startCapture } from './capture';
import { rows, sequence } from './strip';

vi.mock('./capture', () => ({ startCapture: vi.fn() }));
const start = vi.mocked(startCapture);
const button = (name: string | RegExp) => screen.getByRole('button', { name });
const press = (name: string | RegExp) => fireEvent.click(button(name));
const dispose = vi.fn();
const samples = sequence(
  [1, 2, 5].map((presented) => ({
    presented,
    seconds: presented * 0.02,
    pixels: new Uint8ClampedArray(rows * 4),
  })),
);

function mount() {
  const ref = createRef<HTMLVideoElement>();
  render(
    <VideoGuides videoRef={ref} image={{ width: 640, height: 360 }}>
      {() => <video ref={ref} />}
    </VideoGuides>,
  );
  const video = ref.current!;
  vi.spyOn(video, 'pause').mockImplementation(() => {});
  press('Line');
  const point = /Place point/;
  press(point);
  fireEvent.keyDown(button(point), { key: 'ArrowRight' });
  press(point);
  fireEvent.click(screen.getByText('Line Motion'));
  return video;
}
beforeEach(() => {
  start.mockImplementation((_v, _image, _points, listener) => ({
    stop: () => listener.done(samples),
    dispose,
  }));
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
    createImageData: (w: number, h: number) => ({ data: new Uint8ClampedArray(w * h * 4) }),
    putImageData: vi.fn(),
  } as unknown as CanvasRenderingContext2D);
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.clearAllMocks();
});

it('reads an existing line, inspects presented samples and seeks only when asked', () => {
  const video = mount();
  press('Capture Playback');
  expect(start.mock.calls[0][2]).toEqual([
    [320, 180],
    [326, 180],
  ]);
  press('Stop and Review');
  expect(screen.getByText(/2 missed presentations/)).toBeVisible();
  const slider = screen.getByRole('slider', { name: 'Captured Picture' });
  fireEvent.change(slider, { target: { value: '2' } });
  expect(screen.getByText(/100 ms/)).toBeVisible();
  fireEvent.click(screen.getByLabelText('Change From First'));
  expect(start).toHaveBeenCalledOnce();
  expect(video.currentTime).toBe(0);
  press('Show Picture');
  expect(video.currentTime).toBeCloseTo(0.1);
  press('Clear Strip');
  expect(screen.queryByRole('slider')).toBeNull();
});
it('cancels on undo and ignores stale completions after a new capture', () => {
  mount();
  press('Capture Playback');
  const first = start.mock.calls[0][3];
  press('Stop and Review');
  press('Capture Playback');
  act(() => first.done(samples));
  expect(screen.queryByRole('slider')).toBeNull();
  press('Undo');
  expect(dispose).toHaveBeenCalled();
  expect(screen.queryByText('Line Motion')).toBeNull();
});
it('reports player errors and allows another attempt', () => {
  start.mockImplementationOnce(() => {
    throw new Error('Try a longer line');
  });
  mount();
  press('Capture Playback');
  expect(screen.getByRole('alert')).toHaveTextContent('Try a longer line');
  press('Capture Playback');
  expect(screen.queryByRole('alert')).toBeNull();
  expect(button('Stop and Review')).toBeVisible();
});

it('carries the chosen column and mode through expansion, dismissal and a player seek', () => {
  const proto = HTMLDialogElement.prototype;
  const added = (['showModal', 'close'] as const).filter((k) => typeof proto[k] !== 'function');
  for (const k of added)
    proto[k] = function () {
      this.open = k === 'showModal';
    };
  try {
    const player = mount();
    press('Capture Playback');
    press('Stop and Review');
    const choose = () => screen.getByRole('slider', { name: 'Captured Picture' });
    fireEvent.change(choose(), { target: { value: '1' } });
    fireEvent.click(screen.getByLabelText('Change From First'));
    press('Expand Strip');
    const dialog = screen.getByRole('dialog', { name: 'Line Motion' });
    expect(dialog).toContainElement(choose());
    expect(choose()).toHaveValue('1');
    expect(screen.getByLabelText('Change From First')).toBeChecked();
    fireEvent.change(choose(), { target: { value: '2' } });
    fireEvent(dialog, new Event('cancel', { cancelable: true }));
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(choose()).toHaveValue('2');
    expect(player.currentTime).toBe(0);
    press('Expand Strip');
    press('Show Picture');
    expect(player.currentTime).toBeCloseTo(0.1);
    expect(screen.queryByRole('dialog')).toBeNull();
  } finally {
    cleanup();
    for (const k of added) Reflect.deleteProperty(proto, k);
  }
});

it('retains a labeled prior strip when a new pass cannot be verified', () => {
  mount();
  press('Capture Playback');
  press('Stop and Review');
  start.mockImplementationOnce(() => {
    throw new Error('Wait for playback');
  });
  press('Capture Playback');
  expect(screen.getByRole('alert')).toHaveTextContent('Previous strip retained');
  expect(screen.getByRole('slider', { name: 'Captured Picture' })).toBeVisible();
  press('Capture Playback');
  expect(screen.queryByRole('slider')).toBeNull();
  act(() => start.mock.calls[2][3].error('Unverified frame'));
  expect(screen.getByRole('alert')).toHaveTextContent('Previous strip retained');
  expect(screen.getByRole('slider')).toBeVisible();
});
