import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterAll, afterEach, beforeAll, expect, it, vi } from 'vitest';
import { TraceReview } from '../TraceReview';

const proto = HTMLDialogElement.prototype;
const added = (['showModal', 'close'] as const).filter((k) => typeof proto[k] !== 'function');
beforeAll(() => {
  for (const k of added)
    proto[k] = function () {
      this.open = k === 'showModal';
      if (!this.open) this.dispatchEvent(new Event('close'));
    };
});
afterAll(() => {
  for (const k of added) Reflect.deleteProperty(proto, k);
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});
const press = (name: string) => fireEvent.click(screen.getByRole('button', { name }));
const enter = (name: string, value: string) =>
  fireEvent.change(screen.getByLabelText(name), { target: { value } });
function load(label: string, options: { mixed?: boolean; world?: string } = {}) {
  const ref = label === 'Reference Clip';
  const data = {
    provenance: {
      world_frame: options.world ?? 'Y up',
      calibration_id: label,
      convention: 'SI',
      source: 'test',
    },
    times: ref ? [1, 1.01, 1.02, 1.03] : [0, 0.005, 0.012, 0.021],
    events: { impact: 1, gap: 2 },
    channels: {
      wrist: {
        definition: 'Wrist midpoint',
        unit: 'm',
        frame: 'world',
        values: [[2, 1, 1], [1, 1, 1], ref ? [null, 1, 1] : [1.1, 1, 2], [1.3, 0.9, 2]],
      },
      ...(options.mixed
        ? { angle: { definition: 'Turn', unit: 'rad', frame: 'lab', values: [1, 2, 3, 4] } }
        : {}),
    },
  };
  fireEvent.change(screen.getByLabelText(label), {
    target: { files: [new File([JSON.stringify(data)], 'test.json')] },
  });
}
async function setup(mixed = false) {
  render(<TraceReview />);
  fireEvent.click(screen.getByText('Compare Two Swings'));
  load('Reference Clip', { mixed });
  load('Player Clip', { mixed });
  fireEvent.click(await screen.findByRole('button', { name: 'Compare Paths' }));
}
it('reviews two position-only clips and never fills the gap on the other clock', async () => {
  await setup();
  expect(screen.queryByRole('alert')).toBeNull();
  const plot = () => screen.getByRole('img', { name: /XY paths/ });
  expect(plot()).toBeVisible();
  const slider = screen.getByLabelText('Path time');
  expect(slider).toHaveValue('0');
  fireEvent.keyDown(slider, { key: 'ArrowRight' });
  expect(slider).toHaveValue('10');
  expect(screen.getByText(/Gap at sample 2/)).toBeVisible();
  expect(screen.getByText(/Sample 2 · 7 ms/)).toBeVisible();
  expect(screen.getByText('X 0.1 · Y 0 · Z 1 m')).toBeVisible();
  expect(screen.getByText('From event · 1.005 m')).toBeVisible();
  enter('Maximum gap', '2');
  expect(screen.getByText(/No recent sample/)).toBeVisible();
  enter('Projection', 'XZ');
  expect(screen.getByRole('img', { name: /XZ paths/ })).toBeVisible();
  enter('Path event', 'gap');
  expect(screen.getByRole('alert')).toHaveTextContent('Missing event position');
  expect(screen.queryByLabelText('Path time')).toBeNull();
  enter('Path event', 'impact');
  expect(screen.getByLabelText('Path time')).toHaveValue('0');
});
it('keeps scalar plots available, rejects incompatible paths and clears on replacement', async () => {
  await setup(true);
  press('Close');
  expect(screen.getByLabelText('Review Time')).toBeVisible();
  press('Compare Paths');
  load('Player Clip', { world: 'Z up', mixed: true });
  expect(screen.queryByLabelText('Path time')).toBeNull();
  expect(await screen.findByText(/No matching world position/)).toBeVisible();
  expect(screen.queryByRole('button', { name: 'Compare Paths' })).toBeNull();
  press('Clear Clips');
  expect(screen.queryByText(/No matching world position/)).toBeNull();
});
it('advances by elapsed time, pauses on step and disposes the clock on close', async () => {
  await setup();
  let frame: FrameRequestCallback = () => {
    throw new Error('No scheduled frame');
  };
  vi.spyOn(window, 'requestAnimationFrame').mockImplementation((callback) => {
    frame = callback;
    return 77;
  });
  const cancel = vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(() => {});
  vi.spyOn(performance, 'now').mockReturnValue(100);
  press('Start');
  press('Play');
  act(() => frame(160));
  expect(screen.getByLabelText('Path time')).toHaveValue('5');
  press('Previous A');
  expect(screen.getByLabelText('Path time')).toHaveValue('0');
  expect(cancel).toHaveBeenCalledWith(77);
  press('Play');
  act(() => frame(350));
  expect(screen.getByLabelText('Path time')).toHaveValue('20');
  press('Play');
  cancel.mockClear();
  press('Close');
  expect(cancel).toHaveBeenCalledWith(77);
  expect(screen.queryByRole('dialog')).toBeNull();
});

it('shows the recent sample trail on demand and keeps playback controls next to the plot', async () => {
  await setup();
  const svg = screen.getByRole('img', { name: /XY paths/ });
  const reading = screen.getByText(/A · Reference/);
  const slider = screen.getByLabelText('Path time');
  expect(slider.compareDocumentPosition(reading) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(svg.querySelectorAll('[data-trail]').length).toBeGreaterThan(0);
  enter('Recent samples', '0');
  expect(svg.querySelectorAll('[data-trail]')).toHaveLength(0);
});
