import { BufferAttribute, BufferGeometry, Color, DynamicDrawUsage } from "three";
import { COLORS, MAX_STEPS, type Sweep } from "./range";

/** The two rails share vertices with the illustrative mesh. Only their indices differ. */
export function createSweep() {
  const capacity = (MAX_STEPS + 1) * 2;
  const positions = new BufferAttribute(new Float32Array(capacity * 3), 3).setUsage(
    DynamicDrawUsage,
  );
  const colors = new BufferAttribute(new Float32Array(capacity * 4), 4).setUsage(DynamicDrawUsage);
  const tint = COLORS.map((hex) => new Color(hex));
  function geometry(indices: number[]) {
    const result = new BufferGeometry();
    result.setAttribute("position", positions);
    result.setAttribute("color", colors);
    result.setIndex(indices);
    result.setDrawRange(0, 0);
    return result;
  }
  const triangles = [];
  const edges = [];
  for (let j = 0; j < MAX_STEPS * 2; j += 2) {
    triangles.push(j, j + 1, j + 2, j + 2, j + 1, j + 3);
    edges.push(j, j + 2, j + 1, j + 3);
  }
  const face = geometry(triangles);
  const rails = geometry(edges);
  const bars = geometry(new Array<number>(capacity).fill(0));
  const barIndices = bars.getIndex()!;
  barIndices.setUsage(DynamicDrawUsage);

  function update({ data, range, a, b, every = 0, place }: Sweep) {
    const { first, last } = range;
    const steps = last - first;
    if (a === b || ![a, b].every((v) => Number.isInteger(v) && v >= 0 && v < data.joints.length))
      throw new RangeError("Select two different markers.");
    if (
      ![first, last].every(Number.isInteger) ||
      first < 0 ||
      last >= data.frames.length ||
      steps < 0 ||
      steps > MAX_STEPS
    )
      throw new RangeError("Invalid sweep history.");
    if (!Number.isSafeInteger(every) || every < 0) throw new RangeError("Invalid frame spacing.");
    const pair = [a, b];
    for (let i = 0; i <= steps; i++) {
      const alpha = 0.28 + 0.72 * (steps ? i / steps : 1);
      for (let j = 0; j < 2; j++) {
        const [x, y, z] = place(data.frames[first + i][pair[j]]);
        const { r, g, b: blue } = tint[j];
        positions.setXYZ(2 * i + j, x, y, z);
        colors.setXYZW(2 * i + j, r, g, blue, alpha);
      }
    }
    let count = 0;
    if (every > 0) {
      for (let i = steps; i >= 0; i -= every) {
        barIndices.setX(count++, 2 * i);
        barIndices.setX(count++, 2 * i + 1);
      }
      barIndices.needsUpdate = true;
    }
    bars.setDrawRange(0, count);
    positions.needsUpdate = true;
    colors.needsUpdate = true;
    face.setDrawRange(0, steps * 6);
    rails.setDrawRange(0, steps * 4);
  }
  function dispose() {
    face.dispose();
    rails.dispose();
    bars.dispose();
  }
  return { face, rails, bars, update, dispose };
}
