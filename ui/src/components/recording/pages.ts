import { isRecord } from '@/api/schemas';
import type { JointData, SkeletonFrame } from '@/pages/MotionCapture';

export const windowSize = 120;
const maxWindows = 6;
type Fetch = (start: number, count: number, signal: AbortSignal) => Promise<unknown>;
interface Pending {
  start: number;
  controller: AbortController;
  promise: Promise<SkeletonFrame[]>;
}
function joint(v: unknown): v is JointData {
  return (
    isRecord(v) &&
    typeof v.name === 'string' &&
    (v.parent === null || typeof v.parent === 'string') &&
    Array.isArray(v.position) &&
    v.position.length >= 2 &&
    v.position.every(Number.isFinite) &&
    typeof v.confidence === 'number' &&
    v.confidence >= 0 &&
    v.confidence <= 1
  );
}
function valid(raw: unknown, start: number, count: number): raw is SkeletonFrame[] {
  return (
    Array.isArray(raw) &&
    raw.length === count &&
    raw.every(
      (frame: unknown, i) =>
        isRecord(frame) &&
        frame.frame_index === start + i &&
        Number.isFinite(frame.timestamp) &&
        Array.isArray(frame.joints) &&
        frame.joints.every(joint),
    )
  );
}
const first = (index: number) => index - (index % windowSize);

/** One in-flight request per recording. A seek can supersede a speculative read. */
export class FramePages {
  private readonly pages = new Map<number, SkeletonFrame[]>();
  private pending: Pending | null = null;
  private disposed = false;
  private readonly size: number;
  private readonly read: Fetch;
  constructor(size: number, read: Fetch) {
    if (!Number.isSafeInteger(size) || size < 0) throw new RangeError('Invalid recording length');
    this.size = size;
    this.read = read;
  }
  get(index: number) {
    const start = first(index);
    return this.pages.get(start)?.[index - start];
  }
  next(index: number) {
    const start = first(index) + windowSize;
    return start < this.size ? start : 0;
  }
  async load(index: number) {
    if (this.disposed || !Number.isSafeInteger(index) || index < 0 || index >= this.size)
      throw new RangeError('Recording frame is unavailable.');
    const hit = this.get(index);
    if (hit) return hit;
    const start = first(index);
    if (!this.pending || this.pending.start !== start) {
      this.pending?.controller.abort();
      const controller = new AbortController();
      const promise = this.fill(start, controller.signal);
      this.pending = { start, controller, promise };
    }
    const task = this.pending;
    try {
      const page = await task.promise;
      return page[index - start];
    } finally {
      if (task === this.pending) this.pending = null;
    }
  }
  private async fill(start: number, signal: AbortSignal) {
    const count = Math.min(this.size - start, windowSize);
    const raw = await this.read(start, count, signal);
    signal.throwIfAborted();
    if (!valid(raw, start, count))
      throw new Error('Incomplete or invalid recording window. Reload the recording.');
    if (this.pages.size >= maxWindows) {
      const oldest = this.pages.keys().next();
      if (!oldest.done) this.pages.delete(oldest.value);
    }
    this.pages.set(start, raw);
    return raw;
  }
  dispose() {
    this.disposed = true;
    this.pending?.controller.abort();
    this.pending = null;
    this.pages.clear();
  }
}
