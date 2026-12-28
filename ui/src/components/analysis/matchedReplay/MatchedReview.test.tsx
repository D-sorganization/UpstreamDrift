import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { MatchedSwingGifPlayer } from '../MatchedSwingGifPlayer';
import * as api from '@/api/matchedSwings';

const info = {
  schema_version: 'matched-swing-animation/1',
  frame_count: 4,
  durations_ms: [40, 100, 120, 20],
  width: 640,
  height: 360,
};
const click = (name: string) => fireEvent.click(screen.getByRole('button', { name }));
const seek = (frame: number) =>
  fireEvent.change(screen.getByRole('slider', { name: 'Animation frame' }), {
    target: { value: frame },
  });
const advance = (ms: number) =>
  act(() => {
    vi.advanceTimersByTime(ms);
  });
const at = (frame: number) => expect(screen.getByText(`Frame ${frame} / 4`)).toBeInTheDocument();

async function mount(patch: Partial<typeof info> = {}) {
  vi.spyOn(api, 'fetchMatchedSwingAnimationInfo').mockResolvedValue({ ...info, ...patch });
  const view = render(<MatchedSwingGifPlayer runId="example" hasAnimation />);
  await act(async () => {
    await Promise.resolve();
  });
  return view;
}

describe('matched swing review', () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => {
    cleanup();
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('scrubs to an exact PNG, reports GIF time and pauses for single stepping', async () => {
    await mount();
    seek(3);
    advance(400);
    at(3);
    expect(screen.getByRole('img')).toHaveAttribute('src', expect.stringMatching(/frames\/2$/));
    expect(screen.getByText(/GIF time.*140 ms/)).toBeInTheDocument();
    click('Previous frame');
    at(2);
    click('Next frame');
    click('Next frame');
    at(4);
    expect(screen.getByRole('button', { name: 'Next frame' })).toBeDisabled();
  });

  it('respects a bounded inclusive loop at half speed and can restart the entire animation', async () => {
    await mount();
    seek(2);
    click('Set start');
    seek(3);
    click('Set end');
    expect(screen.getByText(/2–3.*220 ms/)).toBeInTheDocument();
    fireEvent.change(screen.getByRole('combobox', { name: 'Playback speed' }), {
      target: { value: '0.5' },
    });
    click('Play');
    advance(239);
    at(3);
    advance(1);
    at(2);
    advance(200);
    at(3);
    click('Restart');
    at(1);
    advance(80);
    at(2);
    advance(440);
    at(4);
  });

  it('lets coaches inspect outside a loop and re-enters it on play', async () => {
    await mount();
    seek(3);
    click('Set start');
    seek(1);
    expect(screen.getByRole('button', { name: 'Set end' })).toBeDisabled();
    click('Play');
    at(3);
    advance(120);
    at(4);
    advance(20);
    at(3);
    click('Clear loop');
    advance(1000);
    at(3);
    click('Play');
    advance(140);
    at(1);
  });

  it('bounds image requests for a long run and removes lookahead on pause', async () => {
    const spy = vi.spyOn(api, 'matchedSwingAnimationFrameUrl');
    const { container } = await mount({ frame_count: 10000, durations_ms: Array(10000).fill(40) });
    expect(spy.mock.calls.length).toBeLessThanOrEqual(6);
    expect(container.querySelectorAll('img')).toHaveLength(6);
    click('Pause');
    expect(container.querySelectorAll('img')).toHaveLength(1);
  });

  it('stops if a visible frame fails and supports retry', async () => {
    await mount();
    const image = screen.getByRole('img');
    fireEvent.error(image);
    advance(100);
    at(1);
    expect(screen.getByRole('alert')).toHaveTextContent(/frame 1/i);
    click('Retry frame');
    expect(screen.getByRole('img')).not.toBe(image);
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('respects reduced motion on load and releases pending timers', async () => {
    vi.stubGlobal('matchMedia', () => ({ matches: true }));
    const view = await mount();
    advance(120);
    at(1);
    click('Play');
    advance(40);
    at(2);
    view.unmount();
    expect(vi.getTimerCount()).toBe(0);
  });

  it('rejects corrupt animation timing before creating frame requests', async () => {
    await mount({ durations_ms: [0] });
    expect(screen.queryByRole('img')).toBeNull();
    expect(screen.getByText(/Invalid animation/)).toBeInTheDocument();
  });

  it('shows the selected frame interval under the full scrubber', async () => {
    await mount();
    seek(2);
    click('Set start');
    seek(3);
    click('Set end');
    const span = screen.getByRole('img', { name: 'Loop from frame 2 through frame 3' });
    expect(parseFloat(span.style.left)).toBeCloseTo(100 / 3);
    expect(parseFloat(span.style.width)).toBeCloseTo(100 / 3);
    click('Clear loop');
    expect(screen.queryByRole('img', { name: /Loop from/ })).toBeNull();
  });

  it('discards old playback as soon as a new run is selected', async () => {
    const view = await mount();
    seek(4);
    let complete!: (value: typeof info) => void;
    const response = new Promise<typeof info>((resolve) => {
      complete = resolve;
    });
    vi.mocked(api.fetchMatchedSwingAnimationInfo).mockReturnValueOnce(response);
    view.rerender(<MatchedSwingGifPlayer runId="other" hasAnimation />);
    expect(screen.queryByRole('img')).toBeNull();
    expect(screen.getByText('Loading animation…')).toBeInTheDocument();
    await act(async () => complete(info));
    at(1);
    expect(screen.getByRole('img')).toHaveAttribute(
      'src',
      expect.stringContaining('/other/animation/frames/0'),
    );
  });

  it('retains successfully prefetched nodes and pauses when a failed one is reached', async () => {
    const { container } = await mount();
    const nodes = container.querySelectorAll('img');
    fireEvent.error(nodes[2]);
    expect(screen.queryByRole('alert')).toBeNull();
    advance(40);
    at(2);
    expect(screen.getByRole('img')).toBe(nodes[1]);
    advance(100);
    at(3);
    expect(screen.getByRole('alert')).toHaveTextContent(/frame 3/i);
    advance(100);
    at(3);
    advance(40);
    at(3);
  });
});
