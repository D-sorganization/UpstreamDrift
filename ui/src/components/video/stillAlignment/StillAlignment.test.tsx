import { installDialogMethods } from '@/test/dialog';
import { fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { StillAlignment } from './StillAlignment';

let serial = 0;
const revoke = vi.fn();
const draw = vi.fn();
const clip = (side: string) => {
  const input = screen.getByLabelText('Video ' + side);
  fireEvent.change(input, { target: { files: [new File(['sample'], 'local.webm')] } });
  return screen.getByLabelText('Playback ' + side);
};
const button = (name: string) => screen.getByRole('button', { name });
beforeEach(() => {
  vi.stubGlobal(
    'URL',
    class extends URL {
      static createObjectURL = () => 'blob:' + serial++;
      static revokeObjectURL = revoke;
    },
  );
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
    drawImage: draw,
  } as unknown as CanvasRenderingContext2D);
  vi.spyOn(HTMLCanvasElement.prototype, 'toDataURL').mockReturnValue('data:image/png;base64,AA==');
  return installDialogMethods();
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.clearAllMocks();
});

function freeze(side: string) {
  const video = clip(side);
  Object.defineProperties(video, {
    videoWidth: { value: 1920 },
    videoHeight: { value: 1080 },
    readyState: { value: 2 },
  });
  fireEvent.loadedData(video);
  fireEvent.click(button('Pin ' + side));
  return button('Place Landmarks ' + side);
}

function mark(side: string) {
  const target = freeze(side);
  const move = (key: string) => fireEvent.keyDown(target, { key });
  fireEvent.click(target);
  move('ArrowRight');
  move('ArrowRight');
  move('ArrowRight');
  fireEvent.click(target);
  move('ArrowDown');
  move('ArrowDown');
  fireEvent.click(target);
}

it('keeps a paused, local comparison, then invalidates it immediately on file change', () => {
  const net = vi.spyOn(globalThis, 'fetch');
  const { unmount } = render(<StillAlignment onDismiss={vi.fn()} />);
  mark('A');
  expect(screen.queryByLabelText('B Opacity')).toBeNull();
  mark('B');
  expect(screen.getByText(/0.0 px/)).toBeVisible();
  expect(draw).toHaveBeenCalledTimes(2);
  expect(draw).toHaveBeenLastCalledWith(expect.any(HTMLVideoElement), 0, 0, 1440, 810);
  fireEvent.change(screen.getByLabelText('B Opacity'), { target: { value: '67' } });
  expect(screen.getByLabelText('B Opacity')).toHaveValue('67');
  clip('A');
  expect(screen.queryByLabelText('B Opacity')).toBeNull();
  expect(revoke).toHaveBeenCalledTimes(1);
  expect(button('Place Landmarks B')).toBeVisible();
  unmount();
  expect(revoke).toHaveBeenCalledTimes(3);
  expect(net).not.toHaveBeenCalled();
});

it('refuses undecoded frames and reports an unreadable replacement', () => {
  render(<StillAlignment onDismiss={vi.fn()} />);
  const video = clip('A');
  expect(button('Pin A')).toBeDisabled();
  fireEvent.error(video);
  expect(screen.getByRole('alert')).toHaveTextContent(/decode/);
  freeze('A');
  expect(screen.queryByRole('alert')).toBeNull();
  fireEvent.click(button('Change A'));
  expect(screen.queryByRole('button', { name: 'Place Landmarks A' })).toBeNull();
});

it('explains unstable anchors and lets the coach select a point again', () => {
  render(<StillAlignment onDismiss={vi.fn()} />);
  const target = freeze('A');
  fireEvent.click(target);
  fireEvent.click(target);
  expect(screen.getByRole('alert')).toHaveTextContent(/12 px/);
  fireEvent.click(button('A Anchor 2'));
  fireEvent.keyDown(target, { key: 'ArrowUp' });
  fireEvent.keyDown(target, { key: 'ArrowUp' });
  fireEvent.click(target);
  expect(screen.queryByRole('alert')).toBeNull();
});

it('withdraws the result when an anchor is reused as the check', () => {
  render(<StillAlignment onDismiss={vi.fn()} />);
  mark('A');
  mark('B');
  fireEvent.click(button('B Anchor 1'));
  fireEvent.click(button('B Check'));
  const target = button('Place Landmarks B');
  fireEvent.keyDown(target, { key: 'ArrowUp' });
  fireEvent.keyDown(target, { key: 'ArrowUp' });
  fireEvent.click(target);
  expect(screen.queryByLabelText('B Opacity')).toBeNull();
  expect(screen.getByRole('alert')).toHaveTextContent(/different/);
});

it('survives a file-picker cancel but dismisses on a dialog cancel', () => {
  const onDismiss = vi.fn();
  const { container } = render(<StillAlignment onDismiss={onDismiss} />);
  const input = screen.getByLabelText('Video A');
  fireEvent(input, new Event('cancel', { bubbles: true }));
  expect(onDismiss).not.toHaveBeenCalled();
  const dialog = container.querySelector('dialog');
  expect(dialog).not.toBeNull();
  fireEvent(dialog as HTMLElement, new Event('cancel', { bubbles: true }));
  expect(onDismiss).toHaveBeenCalledTimes(1);
});

it('does not claim a still while a seek is pending', () => {
  render(<StillAlignment onDismiss={vi.fn()} />);
  const video = clip('A');
  Object.defineProperties(video, {
    videoWidth: { value: 500 },
    videoHeight: { value: 300 },
    readyState: { value: 3 },
    seeking: { value: true },
  });
  fireEvent.loadedData(video);
  fireEvent.click(button('Pin A'));
  expect(screen.getByRole('alert')).toHaveTextContent(/Wait/);
  expect(draw).not.toHaveBeenCalled();
});
