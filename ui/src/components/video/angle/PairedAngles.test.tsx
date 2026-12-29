import { fireEvent, render, screen, within } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { useAngleLayout } from './useAngleLayout';
import { FrameAngleModes } from './PairedAngles';

const radians = (degrees: number) => (Math.PI * degrees) / 180;
const pair = (left: number, right: number) => ({
  left_elbow_flexion: left,
  right_elbow_flexion: right,
  left_knee_flexion: 0,
  right_knee_flexion: Math.PI,
  trunk_rotation: Math.PI / 6,
});

interface TestClip {
  source: string;
  angles: Record<string, number> | null;
  open: boolean;
}

function review(angles: Record<string, number> | null, source = 'one', open = true) {
  return <Drawer source={source} angles={angles} open={open} />;
}

function Drawer({ source, angles, open }: TestClip) {
  const layout = useAngleLayout(source);
  if (!open) return null;
  return (
    <FrameAngleModes
      layout={layout}
      frame={
        angles
          ? {
              joint_angles: angles,
              timestamp: 1.75,
              confidence: 0.91,
            }
          : null
      }
    >
      <p>Original bars</p>
    </FrameAngleModes>
  );
}
const compare = () => fireEvent.click(screen.getByRole('button', { name: 'Paired angles' }));
const row = (name: string) => within(screen.getByRole('group', { name }));
const select = (name: string, value: string) =>
  fireEvent.change(screen.getByLabelText(name), { target: { value } });

it('preserves the compact chart and holds the scale fixed when unrelated angles change', () => {
  const screenView = render(review(pair(Math.PI / 2, 1)));
  expect(screen.getByText('Original bars')).toBeVisible();
  compare();
  expect(screen.queryByText('Original bars')).toBeNull();
  const elbow = row('Elbow');
  const x = () => elbow.getByRole('img').querySelector('circle')?.getAttribute('cx');
  expect(Number(x())).toBe(90);
  expect(elbow.getByText('90.0°')).toBeInTheDocument();
  expect(elbow.getByText('57.3°')).toBeInTheDocument();
  expect(elbow.getByText('−32.7°')).toBeInTheDocument();
  expect(row('Knee').getByRole('img')).toHaveAccessibleName(/0.0°.*180.0°/);
  screenView.rerender(review({ left_elbow_flexion: Math.PI / 2 }));
  expect(Number(x())).toBe(90);
  expect(elbow.getByRole('img').querySelector('polygon')).toBeNull();
  expect(elbow.getAllByText('—')).toHaveLength(2);
  fireEvent.click(screen.getByRole('button', { name: 'Frame bars' }));
  expect(screen.getByText('Original bars')).toBeVisible();
});

it('assigns lead explicitly and subtracts the unrounded readings in the named order', () => {
  render(review(pair(radians(80.04), radians(102.06))));
  compare();
  expect(screen.getByText('Right − left')).toBeVisible();
  expect(row('Elbow').getByText('+22.0°')).toBeVisible();
  select('Lead side', 'right');
  expect(screen.getByText('Trail − lead')).toBeVisible();
  expect(screen.getByText('Lead · R')).toBeVisible();
  expect(row('Elbow').getByText('−22.0°')).toBeVisible();
  select('Units', 'rad');
  expect(row('Elbow').getByText('−0.384 rad')).toBeVisible();
  expect(screen.getByText('0.524 rad')).toBeVisible();
  expect(screen.getByText(/Shoulder–hip line angle/)).toBeVisible();
  select('Lead side', 'left');
  expect(row('Elbow').getByText('+0.384 rad')).toBeVisible();
});

it('keeps the same rows for invalid, unpaired and missing observations', () => {
  const view = render(
    review({
      left_elbow_flexion: -0.1,
      right_knee_flexion: Infinity,
      left_hip_flexion: NaN,
      right_hip_flexion: 3.2,
      left_shoulder_flexion: 0,
      trunk_rotation: 4,
    }),
  );
  compare();
  for (const joint of ['Elbow', 'Knee', 'Hip', 'Shoulder'])
    expect(row(joint).getByRole('img')).toBeVisible();
  expect(row('Hip').getAllByText('—')).toHaveLength(3);
  expect(row('Knee').getAllByText('—')).toHaveLength(3);
  expect(row('Shoulder').getByText('0.0°')).toBeVisible();
  select('Lead side', 'right');
  view.rerender(review(null));
  expect(screen.getByText(/no measured angles/i)).toBeVisible();
  expect(screen.queryByText('0.0°')).toBeNull();
  view.rerender(review(pair(1, 2)));
  expect(screen.getByText('Lead · R')).toBeVisible();
  view.rerender(review(pair(1, 2), 'replacement'));
  expect(screen.getByText('Original bars')).toBeVisible();
  compare();
  expect(screen.getByText('Right − left')).toBeVisible();
});

it('is offered after Video Analyzer receives a result', async () => {
  const api = await import('@/api/fetch');
  const mock = vi.spyOn(api, 'apiFetchForm').mockResolvedValue({
    filename: 'example',
    pose_data: [{ timestamp: 0, joint_angles: pair(1, 2), keypoints: {}, confidence: 0.92 }],
    total_frames: 1,
    valid_frames: 1,
    quality_metrics: {},
    average_confidence: 0.92,
  });
  const { VideoAnalyzerPage } = await import('@/pages/VideoAnalyzer');
  const original = URL.createObjectURL;
  URL.createObjectURL = () => 'blob:example';
  try {
    render(<VideoAnalyzerPage />);
    expect(screen.queryByRole('button', { name: 'Paired angles' })).toBeNull();
    fireEvent.change(screen.getByTestId('video-file-input'), {
      target: { files: [new File(['test'], 'clip.mp4', { type: 'video/mp4' })] },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Analyze Video' }));
    await screen.findByTestId('joint-angle-chart');
    compare();
    expect(row('Elbow').getByText('114.6°')).toBeVisible();
  } finally {
    mock.mockRestore();
    URL.createObjectURL = original;
  }
});

it('remembers layout, side and units across a mobile drawer close for one clip', () => {
  const angles = pair(1, 2);
  const view = render(review(angles));
  compare();
  select('Lead side', 'right');
  select('Units', 'rad');
  view.rerender(review(angles, 'one', false));
  expect(screen.queryByText('Lead · R')).toBeNull();
  view.rerender(review(angles));
  expect(screen.getByText('Lead · R')).toBeVisible();
  expect(row('Elbow').getByText('−1.000 rad')).toBeVisible();
});
