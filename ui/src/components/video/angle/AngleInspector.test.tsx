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
  main.pause = vi.fn();
  const download = vi.fn();
  render(
    <AngleInspector
      poses={rows}
      index={1}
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
  expect(main.currentTime).toBe(0);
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
  expect(main.currentTime).toBe(0);
});

it('does not offer inspection with an ambiguous clock', () => {
  render(
    <AngleInspector
      poses={[rows[1], rows[1]]}
      index={0}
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
  render(
    <AngleInspector poses={rows} index={-1} source="blob:swing" videoRef={{ current: main }} />,
  );
  fireEvent.click(button('Inspect angles'));
  expect(screen.getByText(/Pose 4 of 4/)).toBeInTheDocument();
  fireEvent.click(button('Close inspector'));
  expect(main.currentTime).toBe(0.28);
});
