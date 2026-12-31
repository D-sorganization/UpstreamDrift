import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { VideoTrace } from './VideoTrace';

const proto = HTMLDialogElement.prototype;
const methods = Object.getOwnPropertyDescriptors(proto);
beforeEach(() => {
  Object.assign(proto, {
    showModal(this: HTMLDialogElement) {
      this.open = true;
    },
    close(this: HTMLDialogElement) {
      this.open = false;
    },
  });
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  for (const k of ['showModal', 'close'] as const) {
    if (methods[k]) Object.defineProperty(proto, k, methods[k]);
    else Reflect.deleteProperty(proto, k);
  }
});
const button = (name: string) => screen.getByRole('button', { name });
const pick = () => button('Place Clubhead');

function launch() {
  const download = vi.fn(),
    close = vi.fn();
  const main = document.createElement('video');
  main.currentTime = 0.14;
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
  render(
    <VideoTrace source="blob:test" player={{ current: main }} close={close} download={download} />,
  );
  const video = screen.getByLabelText('Trace preview') as HTMLVideoElement;
  Object.defineProperties(video, {
    duration: { value: 2 },
    videoWidth: { value: 640, configurable: true },
    videoHeight: { value: 360 },
    readyState: { value: 2 },
    seeking: { value: false, configurable: true },
  });
  fireEvent.loadedMetadata(video);
  fireEvent.seeked(video);
  return { video, close, main, download };
}

it('seeks from the main player, accepts keyboard observation, corrects, removes and exports', () => {
  const { video, download, main, close } = launch();
  expect(main.pause).toHaveBeenCalled();
  expect(video.currentTime).toBeCloseTo(0.14);
  fireEvent.keyDown(pick(), { key: 'ArrowRight', shiftKey: true });
  fireEvent.keyDown(pick(), { key: 'Enter' });
  expect(screen.getByText('321, 180 px')).toBeInTheDocument();
  fireEvent.keyDown(pick(), { key: 'ArrowDown', shiftKey: true });
  fireEvent.keyDown(pick(), { key: 'Enter' });
  expect(screen.getByText('321, 181 px')).toBeInTheDocument();
  fireEvent.click(button('Remove mark'));
  expect(button('Export CSV')).toBeDisabled();
  fireEvent.click(button('Undo'));
  expect(screen.getByText('321, 181 px')).toBeInTheDocument();
  fireEvent.click(button('Export CSV'));
  expect(download).toHaveBeenCalledWith(expect.any(Blob), 'swing-traces.csv');
  fireEvent.click(button('Close tracing'));
  expect(close).toHaveBeenCalled();
  expect(main.currentTime).toBeCloseTo(0.14);
});

it('rejects margins, hides marks during seeks and cannot annotate a playing clip', () => {
  const { video } = launch();
  vi.spyOn(pick(), 'getBoundingClientRect').mockReturnValue(new DOMRect(0, 0, 640, 640));
  fireEvent.click(pick(), { clientX: 30, clientY: 30, detail: 1 });
  expect(button('Export CSV')).toBeDisabled();
  fireEvent.click(pick(), { clientX: 30, clientY: 170, detail: 1 });
  expect(screen.getByText('30, 30 px')).toBeInTheDocument();
  fireEvent.seeking(video);
  expect(pick()).toBeDisabled();
  expect(screen.queryByText('30, 30 px')).toBeNull();
  fireEvent.seeked(video);
  fireEvent.play(video);
  expect(pick()).toBeDisabled();
  fireEvent.pause(video);
  expect(pick()).toBeEnabled();
  Object.defineProperty(video, 'videoWidth', { value: 1280 });
  fireEvent.resize(video);
  expect(button('Export CSV')).toBeDisabled();
});

it('steps in player time, switches tracks, and returns to a saved observation', () => {
  const { video } = launch();
  fireEvent.change(screen.getByLabelText('Trace point'), { target: { value: 'head' } });
  fireEvent.keyDown(button('Place Head'), { key: 'Enter' });
  fireEvent.change(screen.getByLabelText('Step interval'), { target: { value: '50' } });
  fireEvent.click(button('Step forward'));
  expect(video.currentTime).toBeCloseTo(0.19);
  fireEvent.seeked(video);
  expect(button('Remove mark')).toBeDisabled();
  fireEvent.click(button('Previous mark'));
  expect(video.currentTime).toBeCloseTo(0.14);
  fireEvent.seeked(video);
  expect(button('Remove mark')).toBeEnabled();
});

it('can isolate the active trace or suppress connecting lines without discarding points', () => {
  const { video, download } = launch();
  fireEvent.keyDown(pick(), { key: 'Enter' });
  video.currentTime = 0.19;
  fireEvent.seeked(video);
  fireEvent.keyDown(pick(), { key: 'ArrowRight' });
  fireEvent.keyDown(pick(), { key: 'Enter' });
  const trace = () => document.querySelectorAll('circle[data-observation]');
  expect(trace()).toHaveLength(2);
  expect(document.querySelector('polyline')).toBeTruthy();
  fireEvent.click(screen.getByLabelText('Points only'));
  expect(document.querySelector('polyline')).toBeNull();
  fireEvent.change(screen.getByLabelText('Trace point'), { target: { value: 'hands' } });
  fireEvent.keyDown(button('Place Hands'), { key: 'Enter' });
  expect(trace()).toHaveLength(3);
  fireEvent.click(screen.getByLabelText('Selected track only'));
  expect(trace()).toHaveLength(1);
  expect(trace()[0].getAttribute('data-observation')).toBe('hands');
  fireEvent.click(button('Export CSV'));
  expect(download).toHaveBeenCalledOnce();
  fireEvent.click(screen.getByLabelText('Selected track only'));
  expect(trace()).toHaveLength(3);
});

it('returns the exact paused position and refuses an unsettled preview or replaced source', () => {
  const { video, main, close } = launch();
  main.src = 'blob:test';
  Object.defineProperties(main, {
    currentSrc: { value: 'blob:test' },
    duration: { value: 2 },
    readyState: { value: 2 },
  });
  video.currentTime = 0.32076;
  fireEvent.seeked(video);
  const apply = button('Use this position');
  Object.defineProperty(video, 'seeking', { value: true });
  fireEvent.click(apply);
  expect(main.currentTime).toBe(0.14);
  expect(close).not.toHaveBeenCalled();
  Object.defineProperty(video, 'seeking', { value: false });
  main.src = 'blob:changed';
  fireEvent.click(apply);
  expect(screen.getByRole('alert')).toBeVisible();
  expect(close).not.toHaveBeenCalled();
  main.src = 'blob:test';
  fireEvent.click(apply);
  expect(main.currentTime).toBe(0.32076);
  expect(close).toHaveBeenCalledOnce();
});
