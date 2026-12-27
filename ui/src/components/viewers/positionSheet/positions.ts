import { fitToScene, type KinematicsDocument, type Point } from "../kinematicsDocument";

// Names follow docs/development/capture-o-video/comparison-protocol.md.
// Assignments are always manual, never derived from normalized phase bins.
export const PHASES = [
  "Address", "Takeaway", "Mid-Backswing", "Top of Backswing", "Early Downswing",
  "Shaft Horizontal Down", "Impact", "Shaft Horizontal Follow-Through", "Mid-Follow-Through", "Finish",
] as const;

/** What a coach looks for. Lead and trail read the same for either hand. */
export const CUES = [
  "Set up and still, before the club moves",
  "Shaft parallel to the ground going back",
  "Lead arm parallel to the ground going back",
  "End of the backswing",
  "Lead arm parallel to the ground coming down",
  "Shaft parallel to the ground before impact",
  "Club meets ball",
  "Shaft parallel to the ground after impact",
  "Trail arm parallel to the ground after impact",
  "End of the swing",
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

/** One side of the capture. `flip` looks from the opposite side; it never mirrors the pose. */
export type Side = { label: string; axis: 0 | 2; flip: boolean };

export function sides(up: KinematicsDocument["up_axis"]): Side[] {
  const [across, back] = up === "z" ? ["−Y", "+Y"] : ["+Z", "−Z"];
  return [
    { label: "+X", axis: 0, flip: false },
    { label: "−X", axis: 0, flip: true },
    { label: across, axis: 2, flip: false },
    { label: back, axis: 2, flip: true },
  ];
}

export const CARD_WIDTH = 228;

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
      return [CARD_WIDTH / 2 + 144 * x, 188 - 144 * up, CARD_WIDTH / 2 + 144 * side];
    });
    return { frame, ms: ms(frame), offset: impact === undefined ? null : ms(frame - impact), points };
  });
  return { links, cards };
}
