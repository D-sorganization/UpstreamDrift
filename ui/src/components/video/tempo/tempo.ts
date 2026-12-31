/** Ordered clock values and the coach's one-step perturbation in the same unit. */
export type Marks = Readonly<{ address: number; top: number; contact: number; step: number }>;
export const clubs = ['driver', 'iron', 'fairway', 'hybrid', 'wedge'] as const;
export const modes = ['real-time', 'uniform-slow'] as const;
export type Club = (typeof clubs)[number];
export type Mode = (typeof modes)[number];
export type Observation = Marks &
  Readonly<{
    player: string;
    source: string;
    club: Club;
    mode: Mode;
  }>;
export type Library = Readonly<{
  schema: 'tempo-library/1';
  title: string;
  rows: readonly Observation[];
}>;
type Range = readonly [number, number];
type Estimate = Readonly<{ ratio: number; range: Range | null }>;
export type Group = Estimate &
  Readonly<{
    clips: number;
    sources: number;
    players: readonly Estimate[];
    middle: Range | null;
  }>;

function ratio(address: number, top: number, contact: number) {
  return (top - address) / (contact - top);
}

/**
 * The ratio increases with top time and decreases with either endpoint.
 * Use those exact corners of the independently perturbed timestamps. If a
 * phase can disappear, withhold both extremes. This is sensitivity, not a CI.
 */
export function measure(marks: Marks, duration?: number): Estimate & { topFraction: number } {
  const { address: a, top: t, contact: c, step: d } = marks;
  if (
    ![a, t, c, d].every(Number.isFinite) ||
    !(0 <= a && a < t && t < c) ||
    !(d > 0) ||
    !Number.isFinite(c + d) ||
    c + d === c ||
    (duration !== undefined && (!Number.isFinite(duration) || c > duration))
  ) {
    throw new RangeError('Use ordered marks and a positive step on one clock.');
  }
  const value = ratio(a, t, c);
  if (!Number.isFinite(value) || value <= 0) throw new RangeError('Unsupported tempo.');
  const limit = 8 * Number.EPSILON * c;
  const separated = Math.min(t - a, c - t) - 2 * d > limit;
  const first = Math.max(0, a - d);
  const end = Math.min(duration ?? c + d, c + d);
  return {
    ratio: value,
    topFraction: (t - a) / (c - a),
    range: separated ? [ratio(a + d, t - d, end), ratio(first, t + d, c - d)] : null,
  };
}

export const byteLimit = 2_000_000;
function record(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value);
}
function validText(value: unknown): value is string {
  return (
    typeof value === 'string' &&
    value.length > 0 &&
    value.length <= 100 &&
    value === value.trim() &&
    !/\p{C}/u.test(value)
  );
}
function observation(item: unknown): Observation {
  if (
    !record(item) ||
    Object.keys(item).length !== 8 ||
    !validText(item.player) ||
    !validText(item.source)
  )
    throw new Error('Invalid identity.');
  const club = clubs.find((x) => x === item.club);
  const mode = modes.find((x) => x === item.mode);
  const { address, top, contact, step } = item;
  if (
    !club ||
    !mode ||
    typeof address !== 'number' ||
    typeof top !== 'number' ||
    typeof contact !== 'number' ||
    typeof step !== 'number'
  )
    throw new Error('Invalid observation.');
  const row = { player: item.player, source: item.source, club, mode, address, top, contact, step };
  measure(row);
  return row;
}

/** All-or-nothing import to avoid silently changing the selected cohort. */
export function parseLibrary(raw: string): Library {
  if (new TextEncoder().encode(raw).length > byteLimit)
    throw new RangeError('Use a file up to 2 MB.');
  let doc: unknown;
  try {
    doc = JSON.parse(raw);
  } catch {
    throw new Error('Choose a JSON timing library.');
  }
  if (
    !record(doc) ||
    doc.schema !== 'tempo-library/1' ||
    !validText(doc.title) ||
    Object.keys(doc).length !== 3 ||
    !Array.isArray(doc.rows) ||
    !doc.rows.length ||
    doc.rows.length > 10_000
  ) {
    throw new Error('Use tempo-library/1 with a title and 1 to 10,000 rows.');
  }
  const rows = doc.rows.map((item: unknown, i: number) => {
    try {
      return observation(item);
    } catch {
      throw new Error('Check row ' + (i + 1) + ' for labels, timing mode and event order.');
    }
  });
  return { schema: doc.schema, title: doc.title, rows };
}

/** Inclusive linear-interpolated quantiles. Internal callers supply nonempty lists. */
function quantile(values: number[], fraction = 0.5) {
  values.sort((a, b) => a - b);
  const index = (values.length - 1) * fraction;
  const lower = Math.floor(index);
  const weight = index - lower;
  return (1 - weight) * values[lower] + weight * values[Math.ceil(index)];
}

function median(points: Estimate[]): Estimate {
  const ranges = points.flatMap((point) => (point.range ? [point.range] : []));
  return {
    ratio: quantile(points.map((point) => point.ratio)),
    range:
      ranges.length === points.length
        ? [quantile(ranges.map((pair) => pair[0])), quantile(ranges.map((pair) => pair[1]))]
        : null,
  };
}

/** One median per source and then per player. Labels never enter the result. */
export function cohort(library: Library, club: Club, mode: Mode): Group | null {
  const players = new Map<string, Map<string, Estimate[]>>();
  const sources = new Set<string>();
  let clips = 0;
  for (const row of library.rows) {
    if (row.club !== club || row.mode !== mode) continue;
    const videos = players.get(row.player) ?? new Map<string, Estimate[]>();
    const observations = videos.get(row.source) ?? [];
    observations.push(measure(row));
    videos.set(row.source, observations);
    players.set(row.player, videos);
    sources.add(row.source);
    clips++;
  }
  if (!clips) return null;
  const points = Array.from(players.values(), (videos) =>
    median(Array.from(videos.values(), median)),
  );
  points.sort((a, b) => a.ratio - b.ratio);
  const ratios = points.map((p) => p.ratio);
  return {
    ...median(points),
    clips,
    sources: sources.size,
    players: points,
    middle: points.length >= 4 ? [quantile(ratios, 0.25), quantile(ratios, 0.75)] : null,
  };
}

export function contrast(
  mark: Estimate,
  group: Group,
): {
  difference: number;
  direction: 'unavailable' | 'higher' | 'lower' | 'overlap';
} {
  const difference = mark.ratio - group.ratio;
  if (!mark.range || !group.range) return { difference, direction: 'unavailable' };
  if (mark.range[0] > group.range[1]) return { difference, direction: 'higher' };
  if (mark.range[1] < group.range[0]) return { difference, direction: 'lower' };
  return { difference, direction: 'overlap' };
}
