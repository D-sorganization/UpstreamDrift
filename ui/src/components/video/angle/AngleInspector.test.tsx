import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterAll, afterEach, expect, it, vi } from 'vitest';
import { AngleInspector } from './AngleInspector';
import type { Reading } from './series';

const proto = HTMLDialogElement.prototype;
const native = Object.getOwnPropertyDescriptors(proto);
Object.assign(proto, {
  showModal(this: HTMLDialogElement) {
    this.open = true;
  },
  close(this: HTMLDialogElement) {
    this.open = false;
  },
});
afterAll(() => {
  for (const name of ['showModal', 'close'] as const) {
    if (native[name]) Object.defineProperty(proto, name, native[name]);
    else Reflect.deleteProperty(proto, name);
  }
});
const rows: Reading[] = [0, 0.04, 0.08, 0.31].map((timestamp, i) => ({
  timestamp,
  confidence: 0.875,
  joint_angles: { right_elbow_flexion: (i * Math.PI) / 4, left_elbow_flexion: Math.PI / 2 },
}));
const show = () => {
  const main = document.createElement('video');
  main.currentTime = 0.04;
  main.pause = vi.fn();
  const download = vi.fn();
  render(
    <AngleInspector
      poses={rows}
      source="blob:swing"
      videoRef={{ current: main }}
      download={download}
    />,
  );
  fireEvent.click(screen.getByRole('button', { name: 'Inspect angles' }));
  return { main, download };
};
const button = (name: string) => screen.getByRole('button', { name });
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

it('opens at the active pose and compares from a pin without moving the main video', () => {
  const { main } = show();
  const video = screen.getByLabelText('Selected video pose') as HTMLVideoElement;
  Object.defineProperty(video, 'readyState', { value: 2 });
  fireEvent.loadedMetadata(video);
  expect(video.currentTime).toBeCloseTo(0.04);
  expect(main.pause).toHaveBeenCalledTimes(1);
  fireEvent.click(button('Pin pose'));
  fireEvent.click(button('Next pose'));
  expect(video.currentTime).toBeCloseTo(0.08);
  expect(screen.getByText('+45.0°')).toBeInTheDocument();
  expect(main.currentTime).toBe(0.04);
  fireEvent.change(screen.getByLabelText('Angle units'), { target: { value: 'rad' } });
  expect(screen.getByText('+0.785 rad')).toBeInTheDocument();
  fireEvent.click(button('Use this pose'));
  expect(main.currentTime).toBeCloseTo(0.08);
  expect(screen.queryByRole('dialog')).toBeNull();
});

it('holds an invalid guide off the chart and exports only selected observations', () => {
  const { download } = show();
  fireEvent.click(screen.getByLabelText('Coach range'));
  expect(screen.getByTestId('guide-band')).toBeInTheDocument();
  fireEvent.change(screen.getByLabelText('Lower bound in degrees'), { target: { value: '179' } });
  expect(screen.queryByTestId('guide-band')).toBeNull();
  expect(screen.getByRole('alert')).toHaveTextContent(/lower/);
  fireEvent.change(screen.getByLabelText('Comparison angle'), { target: { value: '' } });
  fireEvent.click(button('Export CSV'));
  const [file, name] = download.mock.calls[0];
  expect(name).toBe('swing-angles.csv');
  expect(file.type).toMatch(/text\/csv/);
});

it('uses time to seek, handles the endpoints and leaves the main position alone on cancel', () => {
  const { main } = show();
  const slider = screen.getByRole('slider', { name: 'Angle sample' });
  fireEvent.keyDown(slider, { key: 'End' });
  expect(button('Next pose')).toBeDisabled();
  fireEvent.change(slider, { target: { value: '.07' } });
  expect(screen.getByText(/Pose 3 of 4/)).toBeInTheDocument();
  fireEvent.keyDown(slider, { key: 'Home' });
  expect(button('Previous pose')).toBeDisabled();
  fireEvent.click(button('Close inspector'));
  expect(main.currentTime).toBe(0.04);
});

it('does not offer inspection with an ambiguous clock', () => {
  render(
    <AngleInspector
      poses={[rows[1], rows[1]]}
      source="blob:swing"
      videoRef={{ current: null }}
    />,
  );
  expect(screen.queryByRole('button', { name: 'Inspect angles' })).toBeNull();
});

it('starts on the nearest observation when the player is paused in a gap', () => {
  const main = document.createElement('video');
  main.currentTime = 0.28;
  main.pause = vi.fn();
  render(<AngleInspector poses={rows} source="blob:swing" videoRef={{ current: main }} />);
  fireEvent.click(button('Inspect angles'));
  expect(screen.getByText(/Pose 4 of 4/)).toBeInTheDocument();
  fireEvent.click(button('Close inspector'));
  expect(main.currentTime).toBe(0.28);
});

it('keeps the inspected poses when a shorter analysis arrives while it is open', () => {
  const main = document.createElement('video');
  main.currentTime = 0.31;
  main.pause = vi.fn();
  const inspector = (poses: Reading[]) => (
    <AngleInspector poses={poses} source="blob:swing" videoRef={{ current: main }} />
  );
  const view = render(inspector(rows));
  fireEvent.click(button('Inspect angles'));
  expect(screen.queryByRole('status')).toBeNull();
  view.rerender(inspector(rows.slice(0, 1)));
  expect(screen.getByText(/Pose 4 of 4/)).toBeInTheDocument();
  expect(screen.getByRole('status')).toHaveTextContent(/newer analysis/i);
  view.rerender(inspector([]));
  expect(screen.getByText(/Pose 4 of 4/)).toBeInTheDocument();
  view.rerender(inspector(rows.slice(0, 1)));
  fireEvent.click(button('Close inspector'));
  fireEvent.click(button('Inspect angles'));
  expect(screen.getByText(/Pose 1 of 1/)).toBeInTheDocument();
});

it('mounts outside the controls panel, which is hidden across the layout breakpoint', () => {
  const main = document.createElement('video');
  main.pause = vi.fn();
  render(
    <aside>
      <AngleInspector poses={rows} source="blob:swing" videoRef={{ current: main }} />
    </aside>,
  );
  fireEvent.click(button('Inspect angles'));
  expect(screen.getByRole('dialog').closest('aside')).toBeNull();
  fireEvent(screen.getByRole('dialog'), new Event('cancel', { cancelable: true }));
  expect(screen.queryByRole('dialog')).toBeNull();
});

it('opens on the paused frame after an analysis, not on its first pose', async () => {
  const { VideoAnalyzerPage } = await import('@/pages/VideoAnalyzer');
  const { createObjectURL } = URL;
  URL.createObjectURL = () => 'blob:clip';
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
  vi.spyOn(globalThis, 'fetch').mockImplementation((url) =>
    Promise.resolve(
      String(url).includes('/api/analyze/video')
        ? Response.json({
            filename: 'clip.mp4',
            total_frames: 4,
            valid_frames: 4,
            average_confidence: 0.875,
            quality_metrics: {},
            pose_data: rows.map((row) => ({ ...row, keypoints: {} })),
          })
        : new Response(null, { status: 404 }),
    ),
  );
  try {
    render(<VideoAnalyzerPage />);
    fireEvent.change(screen.getByTestId('video-file-input'), {
      target: { files: [new File(['a'], 'clip.mp4', { type: 'video/mp4' })] },
    });
    (screen.getByTestId('video-player') as HTMLVideoElement).currentTime = 0.3;
    fireEvent.click(screen.getByTestId('analyze-btn'));
    fireEvent.click(await screen.findByRole('button', { name: 'Inspect angles' }));
    expect(screen.getByText(/Pose 4 of 4/)).toBeInTheDocument();
  } finally {
    URL.createObjectURL = createObjectURL;
  }
});
