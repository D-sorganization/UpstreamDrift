import { fitToScene, type KinematicsDocument, type Point } from "../kinematicsDocument";

// Names follow docs/development/capture-o-video/comparison-protocol.md.
// Assignments are always manual, never derived from normalized phase bins.
export const PHASES = [
  "Address", "Takeaway", "Mid-Backswing", "Top of Backswing", "Early Downswing",
  "Shaft Horizontal Down", "Impact", "Shaft Horizontal Follow-Through", "Mid-Follow-Through", "Finish",
] as const;

export type Marks = ReadonlyMap<number, number>;

export function assign(marks: Marks, phase: number, frame: number | null, count: number) {
  if (!Number.isInteger(phase) || phase < 1 || phase > PHASES.length)
    throw new RangeError("Select P1 through P10");
  const next = new Map(marks);
  if (frame === null) {
    next.delete(phase);
    return next;
  }
  if (!Number.isInteger(frame) || frame < 0 || frame >= count)
    throw new RangeError("Choose a recorded frame");
  for (const [p, index] of marks) {
    if (p === phase) continue;
    if (p < phase && index >= frame)
      throw new RangeError("Choose a frame after P" + p + " or remove its mark.");
    if (p > phase && index <= frame)
      throw new RangeError("Choose a frame before P" + p + " or remove its mark.");
  }
  next.set(phase, frame);
  return next;
}

export type Card = { frame: number; ms: number; offset: number | null; points: Point[] };

export function buildSheet(data: KinematicsDocument, marks: Marks, place = fitToScene(data)) {
  const names = new Map(data.joints.map(({ name }, i) => [name, i]));
  const links: [number, number][] = [];
  data.joints.forEach(({ parent }, i) => {
    if (parent !== null) links.push([names.get(parent)!, i]);
  });
  const impact = marks.get(7);
  const ms = (n: number) => n * 1000 / data.frame_rate_hz;
  const cards = PHASES.map((_, i): Card | null => {
    const frame = marks.get(i + 1);
    if (frame === undefined) return null;
    const points = data.frames[frame].map((point): Point => {
      const [x, up, side] = place(point);
      return [114 + 144 * x, 188 - 144 * up, 114 + 144 * side];
    });
    return { frame, ms: ms(frame), offset: impact === undefined ? null : ms(frame - impact), points };
  });
  return { links, cards };
}
