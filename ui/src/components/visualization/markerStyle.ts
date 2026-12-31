/** Display settings never modify the capture, its graph or confidence. */
interface Label {
  name: string;
  parent: string | null;
}

export interface MarkerStyle {
  size: number;
  width: number;
  focus: string | null;
  dim: boolean;
  grid: boolean;
  accent: string;
}

export const ACCENTS = {
  Amber: '#ffb84c',
  Mint: '#52f6c6',
  Rose: '#ff88bf',
};
export const SIZES = [0.25, 0.4, 0.65, 1, 1.3];
export const WEIGHTS = [1, 2, 3, 4, 6];
export const DEFAULT_MARKERS: MarkerStyle = {
  size: 1,
  width: 2,
  focus: null,
  dim: true,
  grid: true,
  accent: ACCENTS.Amber,
};

export function appearance(
  joints: readonly Label[],
  { size, width, focus, dim, accent, grid }: MarkerStyle,
) {
  if (!SIZES.includes(size) || !WEIGHTS.includes(width) || !Object.values(ACCENTS).includes(accent))
    throw new RangeError('Unknown marker style');
  const neighbors = new Set<string>();
  // Edges in the renderer are keyed by the child. Do not include a grandparent edge.
  const edges = new Set<string>();
  if (focus !== null) {
    const selected = joints.find((joint) => joint.name === focus);
    if (!selected) throw new RangeError('Select a marker in this recording');
    if (selected.parent) {
      neighbors.add(selected.parent);
      edges.add(focus);
    }
    for (const joint of joints)
      if (joint.parent === focus) {
        neighbors.add(joint.name);
        edges.add(joint.name);
      }
  }

  function marker(name: string, confidence: number, base = '#60a5fa') {
    const active = name === focus;
    const connected = neighbors.has(name);
    const muted = dim && focus !== null && !active && !connected;
    return {
      color: active ? accent : connected ? '#e5f4ff' : base,
      radius: (0.02 + confidence * 0.02) * size * (active ? 1.6 : 1),
      opacity: (0.4 + confidence * 0.6) * (muted ? 0.22 : 1),
      depthWrite: !muted,
    };
  }

  function link(child: string, confidence: number, base = '#3b82f6') {
    const active = edges.has(child);
    const muted = dim && focus !== null && !active;
    return {
      color: active ? accent : base,
      width: width + (active ? 1 : 0),
      opacity: (0.3 + confidence * 0.7) * (muted ? 0.28 : 1),
      depthWrite: !muted,
    };
  }
  return { marker, link, neighbors, grid };
}

export type Appearance = ReturnType<typeof appearance>;
