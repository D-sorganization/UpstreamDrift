import { afterEach, expect, it, vi } from 'vitest';
import { startCapture } from './capture';
import { limit, rows } from './strip';

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});
function setup() {
  const player = document.createElement('video');
  const image = { width: 320, height: 180 };
  const pause = vi.spyOn(player, 'pause').mockImplementation(() => {});
  vi.spyOn(player, 'play').mockResolvedValue();
  const drawImage = vi.fn();
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
    setTransform: vi.fn(),
    drawImage,
    getImageData: () => ({ data: new Uint8ClampedArray(4 * rows) }),
  } as unknown as CanvasRenderingContext2D);
  Object.defineProperties(player, {
    videoWidth: { value: 320, configurable: true },
    videoHeight: { value: 180 },
    readyState: { value: 4 },
  });
  let callback!: VideoFrameRequestCallback;
  let ticket = 0;
  player.requestVideoFrameCallback = (cb) => {
    callback = cb;
    return ++ticket;
  };
  player.cancelVideoFrameCallback = vi.fn();
  let stamp = 0;
  const close = vi.fn();
  vi.stubGlobal(
    'VideoFrame',
    class {
      timestamp = stamp;
      displayWidth = image.width;
      displayHeight = image.height;
      close = close;
    },
  );
  const present = (n: number, actual = n) => {
    stamp = Math.round((1e6 * actual) / 60);
    callback(0, { mediaTime: n / 60, presentedFrames: n } as VideoFrameCallbackMetadata);
  };
  const done = vi.fn(),
    error = vi.fn();
  const start = () =>
    startCapture(
      player,
      image,
      [
        [10, 20],
        [90, 20],
      ],
      { done, error },
    );
  return { player, drawImage, pause, start, done, error, present, close };
}

it('records only presented pictures and stops at the end of the selected run', () => {
  const { player, start, present, done, error, pause, drawImage } = setup();
  const active = start();
  present(3);
  present(4);
  present(8);
  active.stop();
  expect(done).toHaveBeenCalledOnce();
  expect(done.mock.calls[0][0].missed).toBe(3);
  expect(done.mock.calls[0][0].frames.map((s: { seconds: number }) => s.seconds)).toEqual([
    3 / 60,
    4 / 60,
    8 / 60,
  ]);
  expect(pause).toHaveBeenCalledOnce();
  expect(player.cancelVideoFrameCallback).toHaveBeenCalled();
  present(9);
  expect(drawImage).toHaveBeenCalledTimes(3);
  expect(error).not.toHaveBeenCalled();
});
it('stops at a seek, and discards history if the pixel grid changes', () => {
  const { start, player, present, done, error } = setup();
  start();
  present(1);
  present(2);
  player.dispatchEvent(new Event('seeking'));
  expect(done.mock.calls[0][0].frames).toHaveLength(2);
  present(3);
  start();
  present(4);
  present(5);
  Object.defineProperty(player, 'videoWidth', { value: 300 });
  present(6);
  expect(error).toHaveBeenCalledOnce();
  expect(done).toHaveBeenCalledOnce();
});
it('caps memory and ignores a late playback rejection after disposal', async () => {
  const { player, start, present, done, error } = setup();
  start();
  for (let i = 1; i <= limit + 1; i++) present(i);
  expect(done.mock.calls[0][0].frames).toHaveLength(limit);
  vi.mocked(player.play).mockRejectedValueOnce(new Error('denied'));
  const second = start();
  second.dispose();
  await Promise.resolve();
  expect(error).not.toHaveBeenCalled();
  expect(done).toHaveBeenCalledOnce();
});
it('reports unavailable playback and cannot publish a single frame', async () => {
  const { player, start, present, error, done } = setup();
  vi.mocked(player.play).mockRejectedValueOnce(new Error('denied'));
  start();
  await Promise.resolve();
  expect(error).toHaveBeenCalledOnce();
  start();
  present(1);
  player.dispatchEvent(new Event('pause'));
  expect(error).toHaveBeenCalledTimes(2);
  expect(done).not.toHaveBeenCalled();
});

it('withholds a frame whose timestamp has moved ahead of the presentation callback', () => {
  const { start, present, done, close, drawImage } = setup();
  const session = start();
  present(1);
  present(2, 5);
  present(5);
  present(6, 8);
  session.stop();
  expect(done.mock.calls[0][0]).toMatchObject({ missed: 3, unverified: 2, positions: [0, 2] });
  expect(close).toHaveBeenCalledTimes(4);
  expect(drawImage).toHaveBeenCalledTimes(2);
  expect(drawImage.mock.calls[0][0]).toBeInstanceOf(VideoFrame);
});

it('requires access to timestamped pictures and closes a frame even when a draw fails', () => {
  const { start, present, close, error, drawImage } = setup();
  drawImage.mockImplementation(() => {
    throw new Error('Cannot draw');
  });
  start();
  present(1);
  expect(close).toHaveBeenCalledOnce();
  expect(error).toHaveBeenCalledWith('Cannot draw');
  vi.stubGlobal('VideoFrame', undefined);
  expect(start).toThrow(/timestamp/i);
});
