import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { decode, type Exposure } from './exposure';
import { ExposureReview } from './ExposureReview';
import { saveBlob } from '@/utils/saveBlob';

vi.mock('./exposure', async (importActual) => ({
  ...(await importActual<typeof import('./exposure')>()),
  decode: vi.fn(),
}));
vi.mock('@/utils/saveBlob', () => ({ saveBlob: vi.fn() }));
const read = vi.mocked(decode);
const button = (name: string) => screen.getByRole('button', { name });
const rows = (times: number[]) =>
  times.map((ms) => {
    const image = document.createElement('canvas');
    image.width = 320;
    image.height = 180;
    return { ms, image };
  });
const open = () =>
  render(<ExposureReview source="blob:sample" duration={2} end={950} onDismiss={vi.fn()} />);

beforeEach(() => {
  read.mockImplementation(async (_, times) => rows(times));
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
    drawImage: vi.fn(),
    save: vi.fn(),
    restore: vi.fn(),
    fillRect: vi.fn(),
    fillText: vi.fn(),
  } as unknown as CanvasRenderingContext2D);
  const proto = HTMLDialogElement.prototype;
  const added = (['showModal', 'close'] as const).filter((k) => typeof proto[k] !== 'function');
  for (const k of added)
    proto[k] = function () {
      this.open = k === 'showModal';
    };
  return () => {
    cleanup();
    for (const k of added) Reflect.deleteProperty(proto, k);
  };
});
afterEach(() => {
  vi.restoreAllMocks();
  vi.clearAllMocks();
});

it('reblends the original stills without seeking and saves a labeled PNG', async () => {
  vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation((cb) =>
    cb(new Blob(['x'], { type: 'image/png' })),
  );
  open();
  await screen.findByRole('button', { name: 'View 950 ms' });
  expect(read.mock.calls[0][1]).toEqual([790, 830, 870, 910, 950]);
  fireEvent.change(screen.getByLabelText('History Strength'), { target: { value: '20' } });
  fireEvent.change(screen.getByLabelText('Blend Mode'), { target: { value: 'darken' } });
  fireEvent.click(button('View 830 ms'));
  expect(screen.getByRole('img', { name: 'Requested still at 830 ms' })).toBeInTheDocument();
  fireEvent.click(button('Composite'));
  expect(read).toHaveBeenCalledTimes(1);
  fireEvent.click(button('Save Sheet PNG'));
  expect(saveBlob).toHaveBeenCalledWith(expect.any(Blob), 'swing-exposures.png');
});

it('cancels stale decodes, withholds output after invalid input, and ignores late work', async () => {
  let finish!: (rows: Exposure[]) => void;
  read.mockImplementationOnce(
    () =>
      new Promise((resolve) => {
        finish = resolve;
      }),
  );
  open();
  const signal = read.mock.calls[0][2];
  fireEvent.change(screen.getByLabelText('Exposure Count'), { target: { value: '3' } });
  expect(signal.aborted).toBe(true);
  await screen.findByRole('button', { name: 'View 950 ms' });
  await act(async () => finish(rows([1, 2])));
  expect(screen.queryByRole('button', { name: 'View 1 ms' })).toBeNull();
  fireEvent.change(screen.getByLabelText('End Time (ms)'), { target: { value: '10' } });
  expect(screen.getByRole('alert')).toHaveTextContent(/later end/);
  expect(screen.queryByRole('button', { name: 'Save Sheet PNG' })).toBeNull();
});

it('discards a pending export after closing and reports decode failures', async () => {
  let done!: BlobCallback;
  vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation((cb) => {
    done = cb;
  });
  const { unmount } = open();
  fireEvent.click(await screen.findByRole('button', { name: 'Save Sheet PNG' }));
  unmount();
  await act(async () => done(new Blob(['x'])));
  expect(saveBlob).not.toHaveBeenCalled();
  read.mockRejectedValueOnce(new Error('Video unavailable'));
  open();
  expect(await screen.findByRole('alert')).toHaveTextContent('Video unavailable');
});

it.each([
  [2, [0, 40, 80, 120, 160]],
  [0.067, [0, 10, 20, 30, 40]],
  [0.011, [0, 5, 10]],
] as const)(
  'starts with a complete interval at the beginning of a %s s video',
  async (duration, times) => {
    render(<ExposureReview source="blob:clip" duration={duration} end={0} onDismiss={vi.fn()} />);
    await screen.findByRole('button', { name: 'View 0 ms' });
    expect(read.mock.calls[0][1]).toEqual(times);
    expect(screen.getByLabelText('End Time (ms)')).toHaveValue(times[times.length - 1]);
    expect(screen.getByText(/first complete interval/i)).toBeInTheDocument();
  },
);

it('explains the minimum duration without seeking', () => {
  render(<ExposureReview source="blob:clip" duration={0.005} end={0} onDismiss={vi.fn()} />);
  expect(screen.getByRole('alert')).toHaveTextContent(/longer than 5 ms/);
  expect(read).not.toHaveBeenCalled();
});

it('keeps the coach’s blend settings when the capture interval changes', async () => {
  open();
  await screen.findByRole('button', { name: 'View 950 ms' });
  fireEvent.change(screen.getByLabelText('Blend Mode'), { target: { value: 'darken' } });
  fireEvent.change(screen.getByLabelText('History Strength'), { target: { value: '37' } });
  fireEvent.change(screen.getByLabelText('Spacing'), { target: { value: '100' } });
  await screen.findByRole('button', { name: 'View 550 ms' });
  expect(screen.getByLabelText('Blend Mode')).toHaveValue('darken');
  expect(screen.getByLabelText('History Strength')).toHaveValue('37');
});
