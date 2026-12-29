/** Manual observations in intrinsic video pixels and player milliseconds. */
export const TRACKS = { club: 'Clubhead', hands: 'Hands', head: 'Head' } as const;
export const MAX_MARKS = 300;
export const GAP_MS = 100;
const UNDO_DEPTH = 50;
export type Track = keyof typeof TRACKS;
export interface Grid {
  width: number;
  height: number;
}
export interface Point {
  x: number;
  y: number;
}
export interface Mark extends Point {
  track: Track;
  ms: number;
}
type List = readonly Mark[];
export interface Draft extends Grid {
  marks: List;
  past: readonly List[];
}

function valid({ width, height }: Grid) {
  return Number.isSafeInteger(width) && width > 0 && Number.isSafeInteger(height) && height > 0;
}

export function emptyDraft(grid: Grid): Draft {
  if (!valid(grid)) throw new RangeError('Expected a decoded video size');
  return { width: grid.width, height: grid.height, marks: [], past: [] };
}

export function onGrid(draft: Draft | null, grid: Grid) {
  return draft?.width === grid.width && draft.height === grid.height ? draft : emptyDraft(grid);
}

/** Match a centered object-fit: contain video. Never snap a margin click to an edge. */
export function gridPoint(
  box: Grid & { left: number; top: number },
  grid: Grid,
  clientX: number,
  clientY: number,
): Point | null {
  if (!valid(grid)) return null;
  const scale = Math.min(box.width / grid.width, box.height / grid.height);
  if (!Number.isFinite(scale) || scale <= 0) return null;
  const x = (clientX - box.left - box.width / 2) / scale + grid.width / 2;
  const y = (clientY - box.top - box.height / 2) / scale + grid.height / 2;
  return x >= 0 && x <= grid.width && y >= 0 && y <= grid.height ? { x, y } : null;
}

export function markAt(draft: Draft, track: Track, ms: number) {
  return draft.marks.find((m) => m.track === track && m.ms === ms);
}

function commit(draft: Draft, marks: List): Draft {
  return { ...draft, marks, past: [...draft.past, draft.marks].slice(-UNDO_DEPTH) };
}

export function edit(draft: Draft, mark: Mark): Draft {
  const { track, ms, x, y } = mark;
  if (
    !Number.isSafeInteger(ms) ||
    ms < 0 ||
    !(x >= 0 && x <= draft.width && y >= 0 && y <= draft.height)
  )
    throw new RangeError('Expected an observed time and a point inside the image');
  const old = markAt(draft, track, ms);
  if (!old && draft.marks.length >= MAX_MARKS) return draft;
  if (old?.x === x && old.y === y) return draft;
  const updated = old
    ? draft.marks.map((m) => (m === old ? mark : m))
    : [...draft.marks, mark].sort((a, b) => a.ms - b.ms);
  return commit(draft, updated);
}

export function removeMark(draft: Draft, track: Track, ms: number) {
  const old = markAt(draft, track, ms);
  return old
    ? commit(
        draft,
        draft.marks.filter((m) => m !== old),
      )
    : draft;
}

export function undo(draft: Draft): Draft {
  const prev = draft.past[draft.past.length - 1];
  return prev ? { ...draft, marks: prev, past: draft.past.slice(0, -1) } : draft;
}

/** Clip at the playhead before constructing runs. Order comes from edit(). */
export function trail(marks: List, track: Track, now: number, span: number) {
  const runs: Mark[][] = [];
  for (const mark of marks) {
    if (mark.ms > now) break;
    if (mark.track !== track || mark.ms < now - span) continue;
    const last = runs[runs.length - 1];
    if (!last || mark.ms - last[last.length - 1].ms > GAP_MS) runs.push([]);
    runs[runs.length - 1].push(mark);
  }
  return runs;
}

export function traceCsv({ marks, width, height }: Draft) {
  const rows = marks.map(({ track, ms, x, y }) => [track, ms, x, y, width, height].join(','));
  return ['track,player_time_ms,x_px,y_px,width_px,height_px', ...rows].join('\r\n') + '\r\n';
}
