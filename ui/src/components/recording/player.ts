import type { SkeletonFrame } from '@/pages/MotionCapture';
import { framePosition } from '@/components/viewers/playback';
import type { FramePages } from './pages';

export type Command = 'play' | 'pause' | 'stop' | 'seek';
type Notify = (action: Command, index: number, signal: AbortSignal) => Promise<void>;
export interface PlaybackView {
  frame: SkeletonFrame | null;
  status: 'playing' | 'paused' | 'stopped';
  waiting: boolean;
  speed: number;
  error: string;
}
export const idle: PlaybackView = {
  frame: null,
  status: 'stopped',
  waiting: false,
  speed: 1,
  error: '',
};

/**
 * Drive a uniform-rate recording from elapsed time. The stateless control
 * endpoint acknowledges intent. Only recorded observations move the counter. A
 * seek shows its sample at once, so a slider drag stays live, and a refused
 * seek returns to the last acknowledged pose.
 */
export class RecordedPlayer {
  private readonly pages: FramePages;
  private readonly size: number;
  private readonly hz: number;
  private readonly notify: Notify;
  private readonly show: (state: PlaybackView) => void;
  private readonly now: () => number;
  private readonly empty: string;
  private action = new AbortController();
  private anchor = 0;
  private epoch = 0;
  private disposed = false;
  private ahead = -1;
  /** Pose to restore if an unacknowledged seek fails. */
  private held: SkeletonFrame | null = null;
  private snapshot = idle;
  constructor(
    pages: FramePages,
    size: number,
    hz: number,
    notify: Notify,
    show: (state: PlaybackView) => void,
    now = () => performance.now(),
  ) {
    this.pages = pages;
    this.size = size;
    this.hz = hz;
    this.notify = notify;
    this.show = show;
    this.now = now;
    this.empty = !size
      ? 'The recording is empty.'
      : !Number.isFinite(hz) || hz <= 0
        ? 'Recording has no valid frame rate.'
        : '';
  }
  get view() {
    return this.snapshot;
  }
  private update(changes: Partial<PlaybackView>) {
    if (this.disposed) return;
    this.snapshot = { ...this.snapshot, ...changes };
    this.show(this.snapshot);
  }
  private restart(index: number) {
    this.anchor = index;
    this.epoch = this.now();
  }
  private fail(error: unknown) {
    this.update({
      waiting: false,
      status: 'paused',
      error: error instanceof Error ? error.message : 'Cannot load recording.',
    });
  }
  async open() {
    if (this.empty) {
      this.fail(new Error(this.empty));
      return;
    }
    await this.waitFor(0, this.action.signal, 'stopped');
  }

  private prefetch(index: number) {
    const next = this.pages.next(index);
    if (this.ahead === next || this.pages.get(next)) return;
    this.ahead = next;
    // A speculative failure is retried and reported when the frame is needed.
    void this.pages.load(next).catch(() => {
      if (this.ahead === next) this.ahead = -1;
    });
  }
  private async waitFor(index: number, signal: AbortSignal, status: PlaybackView['status']) {
    this.update({ waiting: true });
    try {
      const frame = await this.pages.load(index);
      if (signal.aborted) return;
      this.restart(index);
      this.update({ frame, waiting: false, status, error: '' });
      if (status === 'playing') this.prefetch(index);
    } catch (e) {
      if (!signal.aborted) this.fail(e);
    }
  }
  /**
   * Show the sample before the server replies. A cached one appears in the same
   * call, so a controlled slider never snaps back between drag events.
   */
  private preview(index: number, signal: AbortSignal) {
    this.held ??= this.view.frame;
    const hit = this.pages.get(index);
    if (hit) {
      this.update({ frame: hit });
      return;
    }
    // The acknowledged read below shares this request and reports its failure.
    void this.pages.load(index).then(
      (frame) => {
        if (!signal.aborted) this.update({ frame });
      },
      () => {},
    );
  }
  async command(action: Command, index?: number) {
    if (this.disposed || this.empty) return;
    const at =
      action === 'stop' ? 0 : action === 'seek' ? index : (this.view.frame?.frame_index ?? 0);
    if (at === undefined || !Number.isSafeInteger(at) || at < 0 || at >= this.size)
      throw new RangeError('Frame outside recording.');
    this.action.abort();
    this.action = new AbortController();
    const { signal } = this.action;
    this.update({ waiting: true, status: 'paused', error: '' });
    try {
      if (action === 'seek') this.preview(at, signal);
      await this.notify(action, at, signal);
      if (signal.aborted) return;
      this.held = null;
      const next = action === 'play' ? 'playing' : action === 'stop' ? 'stopped' : 'paused';
      await this.waitFor(at, signal, next);
    } catch (e) {
      if (signal.aborted) return;
      this.action.abort();
      if (this.held) this.update({ frame: this.held });
      this.held = null;
      this.fail(e);
    }
  }
  rate(speed: number) {
    if (!Number.isFinite(speed) || speed <= 0 || speed > 1)
      throw new RangeError('Speed must be between zero and one.');
    this.restart(this.view.frame?.frame_index ?? 0);
    this.update({ speed });
  }
  tick() {
    const { status, waiting, speed, frame } = this.view;
    if (this.disposed || status !== 'playing' || waiting) return;
    const elapsed = (Math.max(0, this.now() - this.epoch) * this.hz * speed) / 1000;
    const position = framePosition(
      { start: 0, end: this.size - 1, repeat: true },
      this.anchor,
      elapsed,
    );
    const index = Math.floor(position);
    if (frame?.frame_index === index) return;
    const hit = this.pages.get(index);
    if (!hit) {
      void this.waitFor(index, this.action.signal, 'playing');
      return;
    }
    this.update({ frame: hit });
    this.prefetch(index);
  }
  dispose() {
    this.disposed = true;
    this.action.abort();
    this.pages.dispose();
  }
}
