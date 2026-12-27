import { act, renderHook, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { launcherFetch } from '@/api/launcherFetch';
import { useTimedForces } from './useTimedForces';

vi.mock('@/api/launcherFetch', () => ({ launcherFetch: vi.fn() }));
const request = vi.mocked(launcherFetch);
const source = { filename: 'my swing.mp4', pose_data: [{ timestamp: 0 }, { timestamp: 0.075 }] };
const settings = { analysis: source, index: 0, enabled: true, scale: 1 };

function row(time_s: number) {
  return {
    time_s,
    image_size_px: [640, 480],
    arrows: [
      {
        label: 'contact',
        units: 'N',
        magnitude: 80,
        kind: 'contact',
        rgba: [0, 0, 0, 1],
        start_px: [10, 20],
        end_px: [30, 40],
        polyline_px: [
          [10, 20],
          [30, 40],
        ],
        head_poly_px: [
          [30, 40],
          [29, 39],
          [28, 38],
        ],
        color_hex: '#112233',
        shaft_width_px: 2,
        halo_width_px: 4,
      },
    ],
    torque_arcs: [],
    legend: {
      engine: 'fixture',
      kinds_present: ['contact'],
      unavailable_labels: [],
      source_labels: [],
    },
    receipt: {
      drawn: 1,
      skipped_behind_camera: 0,
      skipped_out_of_frame: 0,
      unavailable_labels: [],
    },
  };
}
const ok = () => Response.json([row(0), row(0.075)]);
afterEach(() => vi.resetAllMocks());

describe('video force clock', () => {
  it('uses a single timestamp batch, including a dropped video observation', async () => {
    request.mockResolvedValueOnce(ok());
    const { result, rerender } = renderHook(useTimedForces, { initialProps: settings });
    await waitFor(() => expect(result.current.glyphs?.time_s).toBe(0));
    const [url, init] = request.mock.calls[0];
    expect(String(url)).toContain('/overlays/video/my%20swing.mp4/timed-glyphs?scale=1');
    expect(init?.method).toBe('POST');
    expect(JSON.parse(String(init?.body))).toEqual({ times_s: [0, 0.075] });
    rerender({ ...settings, index: 1 });
    expect(result.current.glyphs?.time_s).toBe(0.075);
    expect(request).toHaveBeenCalledTimes(1);
    rerender({ ...settings, enabled: false });
    expect(result.current.glyphs).toBeNull();
  });
  it('reuses a validated preview after crossing a gap with no current pose', async () => {
    request.mockResolvedValueOnce(ok());
    const { result, rerender } = renderHook(useTimedForces, { initialProps: settings });
    await waitFor(() => expect(result.current.glyphs?.time_s).toBe(0));
    rerender({ ...settings, enabled: false, index: -1 });
    expect(result.current.glyphs).toBeNull();
    rerender({ ...settings, index: 1 });
    expect(result.current.glyphs?.time_s).toBe(0.075);
    expect(request).toHaveBeenCalledTimes(1);
  });
  it('loads during playback although sparse poses put a gap between every two samples', async () => {
    vi.useFakeTimers();
    try {
      request.mockResolvedValue(ok());
      const { result, rerender } = renderHook(useTimedForces, { initialProps: settings });
      // The page disables the overlay at each gap. One gap always falls inside the 120 ms delay.
      for (let i = 0; i < 6; i++) {
        await act(() => vi.advanceTimersByTimeAsync(50));
        rerender({ ...settings, enabled: false, index: -1 });
        expect(result.current.glyphs).toBeNull();
        await act(() => vi.advanceTimersByTimeAsync(50));
        rerender({ ...settings, index: i % 2 });
      }
      expect(request).toHaveBeenCalledTimes(1);
      expect(result.current.glyphs?.time_s).toBe(0.075);
    } finally {
      vi.useRealTimers();
    }
  });
  it('sends nothing while the coach has forces off, including across gaps', async () => {
    vi.useFakeTimers();
    try {
      const off = { ...settings, enabled: false };
      const { result, rerender } = renderHook(useTimedForces, { initialProps: off });
      rerender({ ...off, index: -1 });
      await act(() => vi.advanceTimersByTimeAsync(500));
      expect(request).not.toHaveBeenCalled();
      expect(result.current.message).toBe('');
      rerender(settings);
      await act(() => vi.advanceTimersByTimeAsync(50));
      rerender(off);
      await act(() => vi.advanceTimersByTimeAsync(500));
      expect(request).not.toHaveBeenCalled();
    } finally {
      vi.useRealTimers();
    }
  });
  it('drops the old scale immediately and never revives a previous response', async () => {
    let finish!: (response: Response) => void;
    request
      .mockResolvedValueOnce(ok())
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            finish = resolve;
          }),
      )
      .mockResolvedValueOnce(Response.json({ detail: 'unregistered' }, { status: 404 }));
    const { result, rerender } = renderHook(useTimedForces, { initialProps: settings });
    await waitFor(() => expect(result.current.glyphs).not.toBeNull());
    rerender({ ...settings, scale: 2 });
    expect(result.current.glyphs).toBeNull();
    await waitFor(() => expect(request).toHaveBeenCalledTimes(2));
    rerender({ ...settings, analysis: { ...source }, scale: 2 });
    await waitFor(() => expect(result.current.message).toMatch(/registered/i));
    expect(request.mock.calls[1][1]?.signal?.aborted).toBe(true);
    await act(async () => finish(ok()));
    expect(result.current.glyphs).toBeNull();
  });
  it('leaves an unsupported timestamp blank without hiding supported poses', async () => {
    request.mockResolvedValueOnce(
      Response.json([
        row(0),
        {
          ...row(0.075),
          arrows: [],
          legend: { ...row(0.075).legend, unavailable_labels: ['no_frame_at_time'] },
        },
      ]),
    );
    const { result, rerender } = renderHook(useTimedForces, { initialProps: settings });
    await waitFor(() => expect(result.current.glyphs).not.toBeNull());
    rerender({ ...settings, index: 1 });
    expect(result.current.glyphs).toBeNull();
    expect(result.current.message).toMatch(/no force/i);
  });
  it.each([
    [],
    [row(0), row(0.033)],
    [row(0), { ...row(0.075), arrows: [{}] }],
    [row(0), { ...row(0.075), legend: { force_reference_n: 'bad' } }],
  ])('rejects incomplete, misaligned or malformed batches %j', async (...rows) => {
    request.mockResolvedValueOnce(Response.json(rows));
    const { result } = renderHook(() => useTimedForces(settings));
    await waitFor(() => expect(result.current.message).toMatch(/unavailable/i));
    expect(result.current.glyphs).toBeNull();
  });
  it('explains missing calibration', async () => {
    request.mockResolvedValueOnce(Response.json({ detail: 'no camera' }, { status: 409 }));
    const { result } = renderHook(() => useTimedForces(settings));
    await waitFor(() => expect(result.current.message).toMatch(/calibration/i));
  });
  it('skips invalid pose clocks before dispatch', () => {
    const { result } = renderHook(() =>
      useTimedForces({
        ...settings,
        analysis: { ...source, pose_data: [{ timestamp: 0.04 }, { timestamp: 0.04 }] },
      }),
    );
    expect(result.current.message).toMatch(/timestamp/i);
    expect(request).not.toHaveBeenCalled();
  });
});
