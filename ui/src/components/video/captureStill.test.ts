import { describe, expect, it, vi, afterEach } from 'vitest';
import { captureStill, type Still } from './captureStill';
import { sequenceSheet } from './sequenceSheet';

const jpeg = 'data:image/jpeg;base64,YWJj';
const still: Still = { time: 1.025, jpeg, label: 'Top', cue: 'Hold' };

function player(changes: Partial<HTMLVideoElement> = {}) {
  const video = document.createElement('video');
  const state = {
    currentTime: 0.456789,
    videoWidth: 1080,
    videoHeight: 1920,
    paused: true,
    seeking: false,
    readyState: 2,
    ...changes,
  };
  for (const [key, value] of Object.entries(state)) Object.defineProperty(video, key, { value });
  return video;
}

afterEach(() => vi.restoreAllMocks());

describe('paused video stills', () => {
  it.each([
    [{ paused: false }, /pause/i],
    [{ seeking: true }, /seek/i],
    [{ readyState: 1 }, /decoded/i],
    [{ videoWidth: 0 }, /decoded/i],
    [{ videoHeight: 0 }, /decoded/i],
    [{ currentTime: NaN }, /time/i],
    [{ currentTime: -1 }, /time/i],
    [{ error: { code: 3 } as MediaError }, /decoded/i],
  ] as const)('rejects %j before copying pixels', (changes, message) => {
    expect(() => captureStill(player(changes), [])).toThrow(message);
  });
  it.each([
    [1080, 1920, 648, 1152],
    [3840, 2160, 1152, 648],
    [320, 180, 320, 180],
  ])(
    'fits the entire %i by %i frame without stretching or enlargement',
    (videoWidth, videoHeight, width, height) => {
      const video = player({ videoWidth, videoHeight });
      const drawImage = vi.fn();
      vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
        drawImage,
      } as unknown as CanvasRenderingContext2D);
      vi.spyOn(HTMLCanvasElement.prototype, 'toDataURL').mockReturnValue(jpeg);
      const next = captureStill(video, [still]);
      expect(drawImage).toHaveBeenCalledWith(video, 0, 0, width, height);
      expect(next).toEqual([{ time: video.currentTime, jpeg, label: '', cue: '' }, still]);
    },
  );
  it('rejects repeated player times at visible precision and enforces a memory budget', () => {
    expect(() => captureStill(player({ currentTime: 1.0253 }), [still])).toThrow(/already/i);
    expect(() => captureStill(player(), Array(8).fill(still))).toThrow(/eight/i);
  });
  it('fails closed if frame export is unavailable', () => {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
    expect(() => captureStill(player(), [])).toThrow(/canvas/i);
  });
});

describe('offline handout', () => {
  it('keeps arbitrary annotations as text, groups four per printed page and labels time', () => {
    const input = '<img src=x onerror=alert(1)> & "cue"';
    const frames = Array.from({ length: 5 }, (_, i) => ({
      ...still,
      time: still.time + i,
      label: input,
      cue: input,
    }));
    const html = sequenceSheet(input, frames);
    const doc = new DOMParser().parseFromString(html, 'text/html');
    expect(doc.querySelectorAll('section')).toHaveLength(2);
    expect(doc.querySelectorAll('section:first-of-type figure')).toHaveLength(4);
    expect(doc.querySelectorAll('img')).toHaveLength(5);
    expect(doc.querySelector('img')?.getAttribute('src')).toBe(jpeg);
    expect(doc.querySelector('[onerror],script,link')).toBeNull();
    expect(doc.querySelector('h1')?.textContent).toBe(input);
    expect(doc.querySelector('figcaption')?.textContent).toContain(input);
    expect(doc.body.textContent).toMatch(/player time/i);
    expect(doc.body.textContent).toContain('1.025 s');
    expect(html).toContain("default-src 'none'");
  });
  it('does not embed external images or export an empty sheet', () => {
    expect(() => sequenceSheet('', [])).toThrow();
    expect(() => sequenceSheet('', [{ ...still, jpeg: 'https://example.org/image' }])).toThrow();
  });
});
