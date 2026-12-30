import { afterEach, describe, expect, it, vi } from 'vitest';
import { compose, decode, plan, size, type Exposure } from './exposure';

describe('Local exposure time requests', () => {
  it('uses exact millisecond spacing and retains the final requested instant', () => {
    expect(plan(2.35, 1043, 20, 5)).toEqual([963, 983, 1003, 1023, 1043]);
    expect(plan(0.201, 200, 100, 3)).toEqual([0, 100, 200]);
  });
  it('rejects unsupported intervals rather than clipping frames onto one another', () => {
    for (const values of [
      [2, 39, 20, 3],
      [1, 1000, 10, 3],
      [NaN, 100, 10, 3],
      [2, 200, 0, 2],
      [1, 500, 5, 9],
      [2, 240, 20.5, 4],
      [2, 240, 20, 3.5],
    ]) {
      const [duration, end, step, count] = values;
      expect(() => plan(duration, end, step, count)).toThrow(RangeError);
    }
  });
  it('never stretches or enlarges a frame and caps either long edge', () => {
    expect(size(200, 120)).toEqual([200, 120]);
    expect(size(2160, 3840)).toEqual([720, 1280]);
    expect(size(3840, 2160)).toEqual([1280, 720]);
    expect(() => size(0, 600)).toThrow();
  });
});

function exposures(): Exposure[] {
  return [10, 20, 30, 40].map((ms) => ({ ms, image: document.createElement('canvas') }));
}

it('gives earlier stills equal total weight and leaves the newest at the requested strength', () => {
  const rows = exposures();
  const op: [number, string, number][] = [];
  const ctx = {
    globalAlpha: 1,
    globalCompositeOperation: 'source-over',
    save: vi.fn(),
    restore: vi.fn(),
    drawImage(img: HTMLCanvasElement) {
      op.push([
        rows.findIndex((r) => r.image === img),
        this.globalCompositeOperation,
        this.globalAlpha,
      ]);
    },
  };
  compose(ctx as unknown as CanvasRenderingContext2D, rows, 'blend', 30);
  expect(op).toEqual([
    [0, 'source-over', 1],
    [1, 'source-over', 0.5],
    [2, 'source-over', 1 / 3],
    [3, 'source-over', 0.7],
  ]);
  expect(ctx.restore).toHaveBeenCalledOnce();
});

it('compares light or dark detail against the final frame and rejects invalid controls', () => {
  const rows = exposures();
  const ctx = {
    save: vi.fn(),
    restore: vi.fn(),
    drawImage: vi.fn(),
    globalCompositeOperation: 'source-over',
    globalAlpha: 1,
  };
  const canvas = ctx as unknown as CanvasRenderingContext2D;
  compose(canvas, rows, 'lighten', 60);
  expect(ctx.drawImage).toHaveBeenNthCalledWith(1, rows[3].image, 0, 0);
  expect(ctx.globalCompositeOperation).toBe('lighten');
  expect(ctx.globalAlpha).toBe(0.6);
  expect(() => compose(canvas, [], 'blend', 20)).toThrow();
  expect(() => compose(canvas, rows, 'darken', 101)).toThrow();
});

describe('Private media lifetime', () => {
  afterEach(() => vi.restoreAllMocks());
  it('rejects remote URLs and cancels an in-flight decode without retaining media', async () => {
    const signal = new AbortController();
    const movie = document.createElement('video');
    vi.spyOn(movie, 'load').mockImplementation(() => {});
    vi.spyOn(document, 'createElement').mockReturnValue(movie);
    await expect(decode('https://example.invalid/a.webm', [0, 10], signal.signal)).rejects.toThrow(
      /local/i,
    );
    const pending = decode('blob:local', [20, 40], signal.signal);
    signal.abort();
    await expect(pending).rejects.toMatchObject({ name: 'AbortError' });
    expect(movie.hasAttribute('src')).toBe(false);
    expect(movie.load).toHaveBeenCalled();
  });
  it('propagates a failed seek and drops a partial result', async () => {
    const movie = document.createElement('video');
    vi.spyOn(movie, 'load').mockImplementation(() => {});
    vi.spyOn(document, 'createElement').mockReturnValue(movie);
    const pending = decode('blob:local', [10, 20], new AbortController().signal);
    movie.dispatchEvent(new Event('error'));
    await expect(pending).rejects.toThrow(/decode/i);
    expect(movie.hasAttribute('src')).toBe(false);
  });
});
