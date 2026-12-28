import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, it, expect, vi } from 'vitest';
import { apiFetch } from '@/api/fetch';
import { MotionCapturePage } from '@/pages/MotionCapture';

vi.mock('@/api/fetch', () => ({ apiFetch: vi.fn(), apiFetchForm: vi.fn() }));
vi.mock('@/hooks/useRealtimeChannel', () => ({
  useRealtimeChannel: () => ({
    message: {
      joints: [{ name: 'Live sample', position: [0, 1, 0], confidence: 1, parent: null }],
    },
  }),
}));
vi.mock('@/components/visualization/MocapSkeleton3D', () => ({ default: () => null }));
afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

function fixture() {
  vi.mocked(apiFetch).mockImplementation(async (path, init) => {
    if (path.endsWith('/sources')) return [];
    if (path.endsWith('/recordings'))
      return ['Swing A', 'B', 'Empty'].map((name) => ({
        name,
        total_frames: name === 'Empty' ? 0 : 12,
        frame_rate: 360,
        duration_seconds: 12 / 360,
        source_type: 'c3d',
        joint_names: ['Head'],
      }));
    if (path.endsWith('/playback')) {
      const body = JSON.parse(String(init?.body));
      return {
        recording_name: body.recording_name,
        current_frame: 0,
        total_frames: 12,
        status: body.action === 'play' ? 'playing' : 'paused',
      };
    }
    if (path.includes('/frames/'))
      return Array.from({ length: 12 }, (_, frame_index) => ({
        frame_index,
        timestamp: frame_index / 360,
        joints: [
          { name: 'Observed ' + frame_index, position: [1, 2, 3], confidence: 1, parent: null },
        ],
      }));
    throw new Error('Unexpected ' + path);
  });
  render(<MotionCapturePage />);
}
it('moves the rendered pose, time and counter together and isolates live results', async () => {
  fixture();
  await screen.findByTestId('live-pose-indicator');
  fireEvent.click(await screen.findByText('Swing A'));
  await screen.findByText('Observed 0');
  expect(screen.queryByTestId('live-pose-indicator')).toBeNull();
  const slider = screen.getByTestId('playback-seek');
  fireEvent.change(slider, { target: { value: '5' } });
  await screen.findByText('Observed 5');
  expect(slider).toHaveValue('5');
  expect(screen.getByText(/13\.89 ms/)).toBeVisible();
  fireEvent.click(screen.getByRole('button', { name: 'Next recording sample' }));
  await screen.findByText('Observed 6');
  fireEvent.click(screen.getByRole('button', { name: 'Previous recording sample' }));
  await screen.findByText('Observed 5');
  expect(
    vi.mocked(apiFetch).mock.calls.filter(([p]) => p.includes('/frames/Swing%20A?')),
  ).toHaveLength(1);
  fireEvent.click(screen.getByRole('button', { name: 'Return to source' }));
  await screen.findByTestId('live-pose-indicator');
  expect(screen.queryByTestId('playback-seek')).toBeNull();
});
it('reports an empty recording instead of showing live joints or requesting a placeholder', async () => {
  fixture();
  fireEvent.click(await screen.findByText('Empty'));
  await screen.findByText(/recording is empty/i);
  await waitFor(() => expect(screen.queryByTestId('live-pose-indicator')).toBeNull());
  expect(screen.getByRole('button', { name: 'Play' })).toBeDisabled();
  expect(vi.mocked(apiFetch).mock.calls.some(([p]) => p.includes('/frames/'))).toBe(false);
});

it('pauses if the tab is already hidden when play is acknowledged', async () => {
  fixture();
  fireEvent.click(await screen.findByText('Swing A'));
  await screen.findByText('Observed 0');
  const visible = vi.spyOn(document, 'hidden', 'get').mockReturnValue(true);
  try {
    fireEvent.click(screen.getByRole('button', { name: 'Play' }));
    await screen.findByText(/360 Hz · paused/);
    expect(screen.getByTestId('playback-seek')).toHaveValue('0');
    await waitFor(() => expect(screen.getByRole('button', { name: 'Play' })).toBeEnabled());
    expect(vi.mocked(apiFetch).mock.calls.filter(([p]) => p.endsWith('/playback'))).toHaveLength(2);
  } finally {
    visible.mockRestore();
  }
});
