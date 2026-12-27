import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { KinematicsViewer } from '../KinematicsViewer';
import type { KinematicsDocument } from '../kinematicsDocument';
import { PairedView } from './PairedView';

vi.mock('@/components/visualization/MocapSkeleton3D', () => ({ default: () => null }));

const data: KinematicsDocument = {
  schema_version: 'kinematics-3d/1', frame_rate_hz: 50, up_axis: 'z',
  joints: [{ name: 'Hip', parent: null }, { name: 'Grip', parent: 'Hip' }],
  frames: [
    [[0, 0, 0], [1, 1, 1]],
    [[0, 0, 1], [1.2, 0.9, 1.3]],
    [[0, 0, 2], [1.4, 0.8, 1.6]],
  ],
};
const click = (name: string) => fireEvent.click(screen.getByRole('button', { name }));
const joint = () => screen.getByLabelText('Focus Joint');
const selectGrip = () => fireEvent.change(joint(), { target: { value: '1' } });

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

it('uses one frame control, pins a recorded pose and returns to the existing table', async () => {
  vi.spyOn(window, 'matchMedia').mockImplementation(() => ({
    addEventListener: vi.fn(), removeEventListener: vi.fn(), matches: false,
  }) as never);
  render(<KinematicsViewer document={data} />);
  click('Paired Views');
  selectGrip();
  click('Pin Pose');
  fireEvent.change(screen.getByRole('slider', { name: 'Frame' }), { target: { value: '2' } });
  expect(screen.getByRole('img', { name: /Face-On.*Frame 3/ })).toBeVisible();
  expect(screen.getByRole('img', { name: /Down the Line.*Frame 3/ })).toBeVisible();
  expect(screen.getByText('+0.400 m')).toBeVisible();
  expect(screen.getByText('+0.200 m')).toBeVisible();
  expect(screen.getByText('+0.600 m')).toBeVisible();
  fireEvent.change(screen.getByLabelText('Target Direction'), { target: { value: '90' } });
  expect(screen.getByText('−0.200 m')).toBeVisible();
  click('Clear Reference');
  expect(screen.queryByText('−0.200 m')).toBeNull();
  click('Scene and Data');
  expect(screen.getByRole('table', { name: 'Joint Positions' })).toBeVisible();
  expect(screen.getByRole('slider', { name: 'Frame' })).toHaveValue('2');
});

it('draws fractional motion but reads from the preceding sample and resets on replacement', () => {
  const tree = render(<PairedView data={data} frame={0} position={0} />);
  selectGrip();
  click('Pin Pose');
  tree.rerender(<PairedView data={data} frame={1} position={1.5} />);
  expect(screen.getAllByRole('img', { name: /Between Frames 2 and 3/ })).toHaveLength(2);
  expect(screen.getByText(/Recorded Frame 2/)).toBeVisible();
  expect(screen.getByText('+0.300 m')).toBeVisible();
  expect(screen.queryByText('+0.450 m')).toBeNull();
  expect(screen.getByRole('button', { name: 'Replace Pin' })).toBeDisabled();
  const replacement = { ...data, joints: [data.joints[0]], frames: data.frames.map(([hip]) => [hip]) };
  tree.rerender(<PairedView data={replacement} frame={0} position={0} />);
  expect(joint()).toHaveValue('0');
  expect(screen.getByRole('button', { name: 'Pin Pose' })).toBeEnabled();
  expect(screen.queryByRole('button', { name: 'Clear Reference' })).toBeNull();
});

it('adds the paired mobile tab after Data and cycles keyboard focus in both directions', () => {
  vi.spyOn(window, 'matchMedia').mockImplementation((query) => ({
    addEventListener: vi.fn(), removeEventListener: vi.fn(), matches: query.includes('max-width'),
  }) as never);
  render(<KinematicsViewer document={data} />);
  const scene = screen.getByRole('tab', { name: 'Scene' });
  const paired = screen.getByRole('tab', { name: 'Paired Views' });
  fireEvent.keyDown(scene, { key: 'ArrowLeft' });
  expect(paired).toHaveFocus();
  expect(screen.getByRole('tabpanel', { name: 'Paired Views' })).toBeVisible();
  fireEvent.keyDown(paired, { key: 'ArrowRight' });
  expect(scene).toHaveFocus();
});
