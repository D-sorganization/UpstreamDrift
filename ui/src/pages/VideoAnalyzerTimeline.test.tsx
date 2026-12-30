import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { VideoAnalyzerPage, type VideoAnalysisResult } from './VideoAnalyzer';

vi.mock('@/utils/nativeDialogRef', () => ({
  nativeDialogRef: (dialog: HTMLDialogElement | null) => {
    if (dialog) dialog.open = true;
  },
}));

const upload = vi.hoisted(() => vi.fn());
vi.mock('@/api/fetch', async (original) => ({
  ...(await original<typeof import('@/api/fetch')>()),
  apiFetchForm: upload,
}));
vi.mock('../api/launcherFetch', () => ({ launcherFetch: async () => ({ ok: false }) }));

const result = (times = [0, 0.04, 0.2, 0.56]): VideoAnalysisResult => ({
  filename: 'first.mp4',
  total_frames: 36,
  valid_frames: 12,
  average_confidence: 0.88,
  quality_metrics: {},
  pose_data: times.map((timestamp, i) => ({
    timestamp,
    confidence: 0.8 + i * 0.05,
    keypoints: {},
    joint_angles: { elbow: 100 + i },
  })),
});

function select(name: string) {
  fireEvent.change(screen.getByTestId('video-file-input'), {
    target: { files: [new File(['x'], name, { type: 'video/mp4' })] },
  });
}
function start() {
  vi.stubGlobal(
    'URL',
    class extends URL {
      static createObjectURL(file: File) {
        return 'blob:' + file.name;
      }
      static revokeObjectURL = vi.fn();
    },
  );
  render(<VideoAnalyzerPage />);
  select('first.mp4');
  const video = screen.getByTestId('video-player') as HTMLVideoElement;
  vi.spyOn(video, 'pause').mockImplementation(() => undefined);
  return video;
}
const analyze = () => fireEvent.click(screen.getByTestId('analyze-btn'));
const step = (name: string) => fireEvent.click(screen.getByRole('button', { name }));
const slider = () => screen.getByRole('slider', { name: 'Frame scrubber' });
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  upload.mockReset();
});

it('inspects the current position, then pauses and seeks by actual timestamps', async () => {
  upload.mockResolvedValue(result());
  const video = start();
  video.currentTime = 0.2;
  analyze();
  await screen.findByText('102.0');
  expect(upload.mock.calls[0][0]).toContain('pose_preview=spread');
  expect(screen.getByText(/4 of 12 valid poses/)).toBeTruthy();
  fireEvent.change(slider(), { target: { value: '0.05' } });
  expect(video.currentTime).toBe(0.04);
  expect(video.pause).toHaveBeenCalled();
  expect(screen.getByText('101.0')).toBeTruthy();
  fireEvent.keyDown(slider(), { key: 'End' });
  expect(video.currentTime).toBe(0.56);
  fireEvent.keyDown(slider(), { key: 'ArrowLeft' });
  expect(video.currentTime).toBe(0.2);
  step('Prev');
  expect(video.currentTime).toBe(0.04);
  step('Next');
  expect(video.currentTime).toBe(0.2);
});

it('withholds readings before, between and after samples and recovers in both directions', async () => {
  upload.mockResolvedValue(result([0.2, 0.8]));
  const video = start();
  analyze();
  await screen.findByText(/No pose nearby/);
  expect(screen.queryByTestId('joint-angle-chart')).toBeNull();
  step('Next');
  expect(video.currentTime).toBe(0.2);
  video.currentTime = 0.46;
  fireEvent.timeUpdate(video);
  expect(screen.queryByTestId('joint-angle-chart')).toBeNull();
  step('Next');
  expect(video.currentTime).toBe(0.8);
  video.currentTime = 1.04;
  fireEvent.seeked(video);
  expect(screen.queryByTestId('joint-angle-chart')).toBeNull();
  step('Prev');
  expect(video.currentTime).toBe(0.8);
});

it('lets a coach narrow the time tolerance without seeking or changing the observations', async () => {
  upload.mockResolvedValue(result());
  const video = start();
  video.currentTime = 0.22;
  analyze();
  await screen.findByText('102.0');
  fireEvent.change(screen.getByLabelText('Pose tolerance'), { target: { value: '8' } });
  expect(screen.queryByTestId('joint-angle-chart')).toBeNull();
  expect(video.currentTime).toBe(0.22);
});

it.each([
  [0.2, 0.2],
  [-1, 0],
  [0.3, 0.1],
  [NaN, 0.2],
])('rejects an invalid clock (%s, %s)', async (a, b) => {
  upload.mockResolvedValue(result([a, b]));
  start();
  analyze();
  expect(await screen.findByText(/increasing pose timestamps/i)).toBeTruthy();
  expect(screen.queryByTestId('joint-angle-chart')).toBeNull();
});

it('keeps a zero-pose summary with no seek controls', async () => {
  upload.mockResolvedValue({ ...result([]), valid_frames: 0 });
  start();
  analyze();
  expect(await screen.findByText(/No valid poses/)).toBeTruthy();
  expect(screen.queryByRole('slider', { name: 'Frame scrubber' })).toBeNull();
});

it('ignores the old clip while a replacement is being analyzed', async () => {
  let finish: (value: VideoAnalysisResult) => void = () => undefined;
  upload
    .mockReturnValueOnce(
      new Promise((resolve) => {
        finish = resolve;
      }),
    )
    .mockResolvedValueOnce({ ...result(), filename: 'second.mp4' });
  start();
  analyze();
  select('second.mp4');
  expect(screen.getByTestId('analyze-btn')).toBeEnabled();
  analyze();
  await screen.findByText('100.0');
  await act(async () => finish(result([1])));
  expect(screen.getByText('100.0')).toBeTruthy();
  expect(screen.queryByText('first.mp4')).toBeNull();
});

it('keeps the pose timeline on the player time selected in Detail Lens', async () => {
  upload.mockResolvedValue(result());
  const video = start();
  Object.defineProperty(video, 'duration', { value: 1 });
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
  analyze();
  await screen.findByText('100.0');
  step('Detail Lens');
  fireEvent.change(screen.getByRole('slider', { name: 'Player time in seconds' }), {
    target: { value: '0.2' },
  });
  fireEvent.seeked(video);
  step('Close Lens');
  expect(screen.getByText('102.0')).toBeTruthy();
  step('Next');
  expect(video.currentTime).toBe(0.56);
  expect(upload).toHaveBeenCalledTimes(1);
});
