import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { PositionStudio } from './PositionStudio';

const pause = vi.fn();
const props = {
  open: true,
  source: 'blob:first',
  player: { current: { currentTime: 0.15, pause } as unknown as HTMLVideoElement },
  close: vi.fn(),
  download: vi.fn(),
};
const click = (name: string) => fireEvent.click(screen.getByRole('button', { name }));
const ready = (time: number) => {
  const video = screen.getByLabelText('Choose a position');
  Object.defineProperties(video, {
    videoWidth: { value: 1920, configurable: true },
    videoHeight: { value: 1080, configurable: true },
    duration: { value: 3, configurable: true },
    readyState: { value: 2, configurable: true },
    currentTime: { value: time, writable: true, configurable: true },
  });
  fireEvent.loadedData(video);
  fireEvent.seeked(video);
  return video;
};
function pinPair() {
  ready(0.3);
  click('Pin A');
  ready(0.625);
  click('Pin B');
}

beforeEach(() => {
  Object.defineProperty(HTMLDialogElement.prototype, 'showModal', {
    configurable: true,
    value: function (this: HTMLDialogElement) {
      this.open = true;
    },
  });
  Object.defineProperty(HTMLDialogElement.prototype, 'close', {
    configurable: true,
    value: function (this: HTMLDialogElement) {
      this.open = false;
    },
  });
  const ctx = {
    drawImage: vi.fn(),
    fillRect: vi.fn(),
    fillText: vi.fn(),
    restore: vi.fn(),
    save: vi.fn(),
  };
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(
    ctx as unknown as CanvasRenderingContext2D,
  );
  vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation((cb) =>
    cb(new Blob(['test'], { type: 'image/png' })),
  );
});
afterEach(() => {
  cleanup();
  Reflect.deleteProperty(HTMLDialogElement.prototype, 'showModal');
  Reflect.deleteProperty(HTMLDialogElement.prototype, 'close');
  vi.restoreAllMocks();
  vi.clearAllMocks();
});

it('preserves two paused positions across close and clears them for another clip', () => {
  const { rerender } = render(<PositionStudio key="one" {...props} />);
  expect(pause).toHaveBeenCalled();
  pinPair();
  expect(screen.getByText('+325 ms')).toBeTruthy();
  fireEvent.change(screen.getByLabelText('A label'), { target: { value: 'Lead arm parallel' } });
  click('Blend');
  fireEvent.change(screen.getByLabelText('B opacity'), { target: { value: '36' } });
  click('Swap A and B');
  expect(screen.getByText('−325 ms')).toBeTruthy();
  expect(screen.getByDisplayValue('Lead arm parallel')).toBe(screen.getByLabelText('B label'));
  rerender(<PositionStudio key="one" {...props} open={false} />);
  expect(screen.queryByRole('dialog')).toBeNull();
  rerender(<PositionStudio key="one" {...props} />);
  expect(screen.getByText('−325 ms')).toBeTruthy();
  expect(screen.getByText('B opacity 36%')).toBeTruthy();
  rerender(<PositionStudio {...props} key="two" source="blob:second" />);
  expect(screen.queryByDisplayValue('Lead arm parallel')).toBeNull();
  expect(screen.getByRole('button', { name: 'Pin A' })).toBeTruthy();
});

it('prevents capture during a seek and reports duplicate player times', () => {
  render(<PositionStudio {...props} />);
  const video = ready(0.35);
  fireEvent.seeking(video);
  expect(screen.getByRole('button', { name: 'Pin A' }).hasAttribute('disabled')).toBe(true);
  fireEvent.seeked(video);
  click('Pin A');
  ready(0.35);
  click('Pin B');
  expect(screen.getByRole('alert').textContent).toMatch(/different/i);
});

it('allows a cancelled edit and saves the chosen blend as a single PNG', async () => {
  render(<PositionStudio {...props} />);
  pinPair();
  click('Change A');
  click('Cancel edit');
  click('Blend');
  fireEvent.change(screen.getByLabelText('B opacity'), { target: { value: '30' } });
  click('Save PNG');
  await waitFor(() =>
    expect(props.download).toHaveBeenCalledWith(expect.any(Blob), 'swing-positions.png'),
  );
  expect(screen.getByText('B opacity 30%')).toBeTruthy();
  expect(screen.getByText('+325 ms')).toBeTruthy();
});

it('returns the selected position after a swap and keeps the pair on a failed seek', () => {
  const main = document.createElement('video');
  main.src = 'blob:first';
  main.pause = vi.fn();
  Object.defineProperties(main, {
    currentSrc: { value: 'blob:first' },
    duration: { value: 3 },
    readyState: { value: 2 },
  });
  const close = vi.fn();
  render(<PositionStudio {...props} player={{ current: main }} close={close} />);
  pinPair();
  click('Swap A and B');
  main.src = 'blob:second';
  click('Use position A');
  expect(close).not.toHaveBeenCalled();
  expect(screen.getByRole('alert')).toBeVisible();
  main.src = 'blob:first';
  click('Use position A');
  expect(main.currentTime).toBe(0.625);
  expect(close).toHaveBeenCalledOnce();
});
