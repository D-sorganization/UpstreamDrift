import { describe, it, expect } from 'vitest';
import {
  emptyDraft,
  gridPoint,
  edit,
  undo,
  removeMark,
  trail,
  traceCsv,
  onGrid,
  MAX_MARKS,
  markAt,
  type Mark,
} from './motion';

const grid = { width: 720, height: 1280 };
const dot = (ms: number, x = 20): Mark => ({ track: 'club', x, y: 30, ms });

describe('manual observations', () => {
  it('uses intrinsic coordinates and rejects taps in a centered margin', () => {
    const box = { left: 10, top: 15, width: 640, height: 360 };
    expect(gridPoint(box, grid, 330, 195)).toEqual({ x: 360, y: 640 });
    expect(gridPoint(box, grid, 40, 195)).toBeNull();
    expect(gridPoint(box, grid, 550, 195)).toBeNull();
    expect(gridPoint(box, grid, 228.75, 15)).toEqual({ x: 0, y: 0 });
    const landscape = { width: 1920, height: 1080 };
    expect(gridPoint({ ...box, width: 320 }, landscape, 90, 150)).toEqual({ x: 480, y: 270 });
    expect(gridPoint({ ...box, width: 320 }, landscape, 90, 104)).toBeNull();
    expect(gridPoint({ ...box, height: 0 }, landscape, 30, 40)).toBeNull();
  });
  it('keeps time order, separate tracks and a reversible correction at the same millisecond', () => {
    let draft = edit(emptyDraft(grid), dot(380));
    draft = edit(draft, dot(100));
    const hands = { ...dot(100), track: 'hands' as const };
    draft = edit(draft, hands);
    expect(draft.marks.map((m) => m.ms)).toEqual([100, 100, 380]);
    const correction = edit(draft, dot(100, 70));
    expect(correction.marks).toHaveLength(3);
    expect(markAt(correction, 'club', 100)).toEqual(dot(100, 70));
    expect(markAt(correction, 'hands', 100)).toEqual(hands);
    expect(undo(correction)).toEqual(draft);
    const fewer = removeMark(correction, 'club', 100);
    expect(fewer.marks).toEqual([hands, dot(380)]);
    expect(undo(fewer)).toEqual(correction);
    expect(removeMark(draft, 'club', 110)).toBe(draft);
  });
  it('forgets the prior grid only when the actual image dimensions change', () => {
    const draft = edit(emptyDraft(grid), dot(10));
    expect(onGrid(draft, { ...grid })).toBe(draft);
    expect(onGrid(draft, { width: 1280, height: 720 })).toEqual(
      emptyDraft({ width: 1280, height: 720 }),
    );
  });
  it('refuses invalid images and observations', () => {
    expect(() => emptyDraft({ width: 0, height: 5 })).toThrow();
    for (const m of [dot(-5), dot(0.5), dot(22, 721), dot(1, NaN), { ...dot(0), y: Infinity }]) {
      expect(() => edit(emptyDraft(grid), m)).toThrow();
    }
  });
  it('bounds history and growth while permitting corrections at the limit', () => {
    let draft = emptyDraft(grid);
    for (let i = 0; i < MAX_MARKS; i++) draft = edit(draft, dot(i));
    expect(draft.past.length).toBeLessThanOrEqual(50);
    expect(edit(draft, dot(MAX_MARKS))).toBe(draft);
    expect(markAt(edit(draft, dot(1, 9)), 'club', 1)?.x).toBe(9);
  });
  it('limits elapsed history, excludes future observations and breaks long gaps', () => {
    const marks = [
      dot(10),
      dot(100),
      dot(200),
      { ...dot(208), track: 'head' as const },
      dot(305),
      dot(370),
    ];
    const runs = (t: number, span: number) =>
      trail(marks, 'club', t, span).map((r) => r.map((m) => m.ms));
    expect(runs(305, 205)).toEqual([[100, 200], [305]]);
    expect(runs(110, 250)).toEqual([[10, 100]]);
    expect(runs(0, 250)).toEqual([]);
    expect(runs(500, 100)).toEqual([]);
    expect(runs(500, Infinity)).toEqual([
      [10, 100, 200],
      [305, 370],
    ]);
  });
  it('exports all marks in native units without embedding the clip name or frame data', () => {
    const draft = edit(edit(emptyDraft(grid), dot(150)), { ...dot(15, 20.25), track: 'head' });
    expect(traceCsv(draft)).toBe(
      'track,player_time_ms,x_px,y_px,width_px,height_px\r\nhead,15,20.25,30,720,1280\r\nclub,150,20,30,720,1280\r\n',
    );
  });
});
