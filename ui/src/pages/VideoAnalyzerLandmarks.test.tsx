import { installDialogMethods } from '@/test/dialog';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { VideoAnalyzerPage } from './VideoAnalyzer';

const upload = vi.hoisted(() => vi.fn());
vi.mock('@/api/fetch', async (original) => ({
  ...(await original<typeof import('@/api/fetch')>()),
  apiFetchForm: upload,
}));
vi.mock('../api/launcherFetch', () => ({ launcherFetch: async () => ({ ok: false }) }));
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  upload.mockReset();
});

async function show(fields: Record<string, unknown>) {
  vi.stubGlobal(
    'URL',
    class extends URL {
      static createObjectURL() {
        return 'blob:landmarks';
      }
      static revokeObjectURL = vi.fn();
    },
  );
  upload.mockResolvedValue({
    filename: 'view.mp4',
    total_frames: 1,
    valid_frames: 1,
    average_confidence: 0.87,
    quality_metrics: {},
    pose_data: [{ timestamp: 0, joint_angles: {}, confidence: 0.87, ...fields }],
  });
  render(<VideoAnalyzerPage />);
  fireEvent.change(screen.getByTestId('video-file-input'), {
    target: { files: [new File(['fixture'], 'view.mp4', { type: 'video/mp4' })] },
  });
  const video = screen.getByTestId('video-player');
  Object.defineProperties(video, { videoWidth: { value: 1280 }, videoHeight: { value: 720 } });
  fireEvent.loadedMetadata(video);
  fireEvent.click(screen.getByTestId('analyze-btn'));
  await waitFor(() => expect(screen.getByTestId('analyze-btn')).toBeEnabled());
}

function circles() {
  return Array.from(screen.getByTestId('pose-overlay').querySelectorAll('circle'));
}

it('maps normalized observations onto decoded pixels and never uses depth as a score', async () => {
  await show({
    coordinate_system: 'normalized_image_xy',
    keypoints: { elbow: [0.25, 0.75, -0.1], nose: [0.75, 0.5, 0.95], wrist: [0.3, 0.25, 0.1] },
    keypoint_confidence: { elbow: 0.9, wrist: 0.34 },
  });
  const [elbow, nose] = circles();
  expect(elbow).toHaveAttribute('cx', '320');
  expect(elbow).toHaveAttribute('cy', '540');
  expect(nose.textContent).toMatch(/unknown/i);
  expect(screen.getByText(/3 of 3 shown/)).toBeTruthy();
  const threshold = screen.getByRole('slider', { name: 'Landmark score floor' });
  fireEvent.change(threshold, { target: { value: '0.5' } });
  expect(circles()).toHaveLength(1);
  expect(circles()[0].textContent).toMatch(/elbow/);
  fireEvent.change(threshold, { target: { value: '0' } });
  expect(circles()).toHaveLength(3);
});

it.each(['image_pixels', undefined])(
  'keeps pixel and legacy coordinates unchanged (%s)',
  async (space) => {
    await show({
      coordinate_system: space,
      keypoints: {
        knee: [0.4, 0.8],
        wrist: [380, 313],
        hip: [10],
        bad: [null, 2],
        z: [Infinity, 1],
      },
    });
    expect(circles()).toHaveLength(2);
    expect(circles()[0]).toHaveAttribute('cx', '0.4');
    expect(circles()[1]).toHaveAttribute('cy', '313');
  },
);

it.each([null, 'camera_world'])(
  'withholds an explicitly unknown coordinate system (%s)',
  async (space) => {
    await show({ coordinate_system: space, keypoints: { elbow: [0.25, 0.5] } });
    expect(screen.queryByTestId('pose-overlay')).toBeNull();
    expect(screen.getByText(/Unsupported image coordinates/)).toBeTruthy();
  },
);

it('shows a valid zero score, marks invalid scores unknown, and can hide every point', async () => {
  await show({
    coordinate_system: 'image_pixels',
    keypoints: { knee: [211, 278], toe: [280, 530] },
    keypoint_confidence: { knee: 0, toe: 1.1 },
  });
  expect(circles()[0].textContent).toContain('0.00');
  expect(circles()[1].textContent).toMatch(/unknown/i);
  fireEvent.change(screen.getByRole('slider', { name: 'Landmark score floor' }), {
    target: { value: '0.05' },
  });
  expect(screen.queryByTestId('pose-overlay')).toBeNull();
  expect(screen.getByText(/0 of 2 shown/)).toBeTruthy();
});

it('keeps the analysis and landmark filter when returning from still alignment', async () => {
  await show({
    coordinate_system: 'image_pixels',
    keypoints: { knee: [211, 278], toe: [280, 530] },
    keypoint_confidence: { knee: 0.8, toe: 0.2 },
  });
  const threshold = () => screen.getByRole('slider', { name: 'Landmark score floor' });
  fireEvent.change(threshold(), { target: { value: '0.5' } });
  const pause = vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
  const restore = installDialogMethods();
  try {
    fireEvent.click(screen.getByRole('button', { name: 'Align Swing Stills' }));
    expect(pause).toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Close' }));
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(threshold()).toHaveValue('0.5');
    expect(circles()).toHaveLength(1);
    expect(circles()[0].textContent).toMatch(/knee/);
    expect(upload).toHaveBeenCalledTimes(1);
  } finally {
    restore();
  }
});
