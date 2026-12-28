import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { SignalStrips } from './SignalStrips';
const channel = {
  definition: '<script>fake()</script>',
  frame: 'world',
  unit: 'deg',
  values: [1.2, 2.4, 4.6, null, 5.4],
};
const trial = {
  times: [0, 0.1, 0.23, 0.35, 0.4],
  channels: { left: channel, right: { ...channel, values: [null, null, null, null, null] } },
  events: { top: 0.1, strike: 0.35 },
};
const props = {
  trial,
  selected: ['left', 'right'],
  colors: { left: '#990044', right: 'url(evil)' },
  download: vi.fn(),
};
const click = (name: string) => fireEvent.click(screen.getByRole('button', { name }));
const slide = () => screen.getByRole('slider', { name: 'Recorded sample' });
beforeEach(() => {
  Object.defineProperties(HTMLDialogElement.prototype, {
    showModal: {
      configurable: true,
      value: function (this: HTMLDialogElement) {
        this.open = true;
      },
    },
    close: {
      configurable: true,
      value: function (this: HTMLDialogElement) {
        this.open = false;
      },
    },
  });
});
afterEach(() => {
  cleanup();
  vi.clearAllMocks();
  Reflect.deleteProperty(HTMLDialogElement.prototype, 'showModal');
  Reflect.deleteProperty(HTMLDialogElement.prototype, 'close');
});
it('jumps to recorded events and steps through a missing observation without filling it', () => {
  render(<SignalStrips {...props} />);
  click('Signal strips');
  fireEvent.change(screen.getByLabelText('Time origin'), { target: { value: 'top' } });
  expect(slide()).toHaveValue('1');
  click('Pin sample');
  click('Next sample');
  expect(slide()).toHaveValue('2');
  expect(screen.getByText(/Δ \+2\.2/)).toBeTruthy();
  click('Next sample');
  expect(screen.getByText(/Gap.*Δ —/)).toBeTruthy();
  expect(screen.getByText(/No samples in this window/)).toBeTruthy();
  fireEvent.change(screen.getByLabelText('Time window'), { target: { value: '100' } });
  expect(slide()).toHaveAttribute('max', '1');
  expect(slide()).toHaveValue('1');
  expect(screen.getByRole('button', { name: 'Next sample' })).toBeDisabled();
  click('Close strips');
  expect(screen.queryByRole('dialog')).toBeNull();
});
it('exports both strips in one vector image without scripts or external dependencies', async () => {
  render(<SignalStrips {...props} />);
  click('Signal strips');
  click('Save figure');
  expect(props.download).toHaveBeenCalledTimes(1);
  const [blob, file] = props.download.mock.calls[0];
  expect(file).toBe('signal-strips.svg');
  const xml = await new Promise<string>((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.readAsText(blob);
  });
  const vector = new DOMParser().parseFromString(xml, 'image/svg+xml');
  expect(vector.documentElement.nodeName).toBe('svg');
  expect(vector.querySelectorAll('[data-signal]')).toHaveLength(2);
  expect(vector.querySelector('parsererror, script, [href], foreignObject')).toBeNull();
  expect(xml).not.toContain('url(evil)');
  expect(xml).toContain('#990044');
  expect(xml).toContain('deg');
});
it('reports malformed recordings and leaves the chart controls available', async () => {
  render(<SignalStrips {...props} trial={{ ...trial, times: [0, 0.1, 0.1] }} />);
  click('Signal strips');
  await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('increasing'));
  click('Close strips');
});
it('prevents inspection without selected data', () => {
  render(<SignalStrips {...props} selected={[]} />);
  expect(screen.getByRole('button', { name: 'Signal strips' })).toBeDisabled();
});

it('opens the explorer selection with its chosen color and excludes hidden channels', async () => {
  const { BiomechanicsExplorer } = await import('../BiomechanicsExplorer');
  const { apiFetch } = await import('@/api/fetch');
  vi.mocked(apiFetch).mockResolvedValue({ ...trial, source: 'local' });
  render(<BiomechanicsExplorer />);
  fireEvent.click(screen.getByText('Load Recorded Biomechanics'));
  await screen.findByLabelText('Select left');
  fireEvent.click(screen.getByLabelText('Select right'));
  fireEvent.change(screen.getByLabelText('Color for left'), { target: { value: '#098765' } });
  click('Signal strips');
  const chart = screen.getByRole('img', { name: 'Selected channels on one time axis' });
  expect(chart.querySelectorAll('[data-signal]')).toHaveLength(1);
  expect(chart.querySelector('path[stroke="#098765"]')).toBeTruthy();
});
vi.mock('@/api/fetch', () => ({ apiFetch: vi.fn() }));

it('reserves the empty origin for the first sample and ignores blank events', () => {
  render(<SignalStrips {...props} trial={{ ...trial, events: { '': 0.35, ' ': 0.1 } }} />);
  click('Signal strips');
  expect(screen.getByRole('option', { name: 'First sample' })).toBeTruthy();
  expect(screen.getByLabelText('Time origin').children).toHaveLength(1);
  expect(slide()).toHaveAttribute('aria-valuetext', '0 ms');
});
it('retains units in the visible heading when long channel names are abbreviated', () => {
  const key = 'down_the_line_'.repeat(12);
  render(
    <SignalStrips {...props} trial={{ ...trial, channels: { [key]: channel } }} selected={[key]} />,
  );
  click('Signal strips');
  expect(screen.getByText(/… \(deg\)/)).toBeTruthy();
});
