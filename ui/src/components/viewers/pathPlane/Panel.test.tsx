import { fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import type { KinematicsDocument, Point } from '../kinematicsDocument';
import { PathPlane } from './Panel';

const arc: Point[] = [
  [-1.1, 0.3, 0.7],
  [-0.7, 0.1, 0.4],
  [-0.4, -0.12, 0.1],
  [0, -0.43, -0.1],
  [0.35, -0.3, -0.04],
  [0.64, -0.15, 0.08],
  [0.87, 0.11, 0.31],
  [1.07, 0.49, 0.66],
];
const data: KinematicsDocument = {
  schema_version: 'kinematics-3d/1',
  frame_rate_hz: 100,
  up_axis: 'z',
  joints: [
    { name: 'Wrist', parent: null },
    { name: 'Grip', parent: 'Wrist' },
    { name: 'Fixed', parent: null },
  ],
  frames: arc.map(([x, y, z]) => [
    [x, y, z],
    [x, y, 1],
    [1, 1, 1],
  ]),
};
const button = (name: string) => screen.getByRole('button', { name });
const props = { data, frame: 0, start: 0, end: 7, seek: vi.fn() };
function select(i: number) {
  fireEvent.change(screen.getByLabelText('Tracked point'), { target: { value: String(i) } });
}

it('keeps measurement opt-in and uses the original frame for all plot cursors', () => {
  const view = render(<PathPlane {...props} />);
  expect(screen.queryByLabelText('Tracked point')).toBeNull();
  fireEvent.click(button('Inspect path plane'));
  expect(screen.getByText('44.5°')).toBeVisible();
  expect(screen.getByText('28.6 mm')).toBeVisible();
  expect(screen.getByRole('img', { name: /Wrist.*plane/i })).toBeVisible();
  expect(screen.getByRole('img', { name: /signed distance/i })).toBeVisible();
  expect(screen.getByText(/Frame 1 · \+34.2 mm/)).toBeVisible();
  fireEvent.click(button('Largest deviation'));
  expect(props.seek).toHaveBeenCalledWith(2);
  view.rerender(<PathPlane {...props} frame={2} />);
  expect(screen.getByText(/Frame 3 · −60.8 mm/)).toBeVisible();
  fireEvent.change(screen.getByLabelText('Distance plot frame'), { target: { value: '5' } });
  expect(props.seek).toHaveBeenLastCalledWith(4);
  fireEvent.click(button('Edge-on'));
  expect(screen.getByLabelText('Plane view tilt')).toHaveValue('90');
  fireEvent.click(button('Face-on'));
  expect(screen.getByLabelText('Plane view tilt')).toHaveValue('0');
  fireEvent.click(button('Close path plane'));
  expect(screen.queryByRole('img')).toBeNull();
});

it('pins the measured plane and holds its marker and frame interval through selection changes', () => {
  const view = render(<PathPlane {...props} />);
  fireEvent.click(button('Inspect path plane'));
  fireEvent.click(button('Pin plane'));
  select(1);
  expect(screen.getByText(/Wrist · Frames 1–8/)).toBeVisible();
  expect(screen.getByText(/Plane separation · 44.5°/)).toBeVisible();
  view.rerender(<PathPlane {...props} start={1} frame={3} end={5} />);
  expect(screen.getByText(/Wrist · Frames 1–8/)).toBeVisible();
  expect(screen.getByText(/Grip · Frames 2–6/)).toBeVisible();
  select(2);
  expect(screen.getByRole('status')).toHaveTextContent(/stationary/);
  expect(screen.queryByText(/Plane separation/)).toBeNull();
  select(1);
  fireEvent.click(button('Clear pin'));
  expect(screen.queryByText(/Plane separation/)).toBeNull();
  view.rerender(<PathPlane {...props} end={1} />);
  expect(screen.getByRole('status')).toHaveTextContent(/at least three/i);
  expect(screen.queryByRole('img')).toBeNull();
});

it('drops a pinned fit and prior selection when a new clip arrives', () => {
  const view = render(<PathPlane {...props} />);
  fireEvent.click(button('Inspect path plane'));
  select(1);
  fireEvent.click(button('Pin plane'));
  view.rerender(<PathPlane {...props} data={{ ...data }} />);
  expect(screen.queryByText(/Plane separation/)).toBeNull();
  expect(screen.getByLabelText('Tracked point')).toHaveValue('0');
});

it('identifies the finite display grid and guards computation on very large ranges', () => {
  const view = render(<PathPlane {...props} />);
  fireEvent.click(button('Inspect path plane'));
  expect(screen.getByText(/Grid diameter/)).toBeVisible();
  const long = { ...data, frames: Array.from({ length: 16385 }, (_, i) => data.frames[i % 8]) };
  view.rerender(<PathPlane {...props} end={16384} data={long} />);
  expect(screen.getByRole('status')).toHaveTextContent(/16,384/);
  expect(screen.queryByRole('img')).toBeNull();
});
