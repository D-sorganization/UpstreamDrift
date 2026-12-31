/** Offline cohort v1. Only named scalar metrics are selectable. */
export function readCohort(text) {
  const data = JSON.parse(text);
  const label = s => typeof s === 'string' && s.trim();
  if (data?.version !== 1 || !Array.isArray(data.captures) || !data.captures.length) throw Error('Invalid cohort');
  for (const row of data.captures) {
    const m = row?.metrics;
    if (![row?.player, row?.club, row?.group].every(label) || !['rw3', 'c3d'].includes(row.source) ||
        Object.keys(row).length !== 5 || !m || typeof m !== 'object' || Array.isArray(m) ||
        Object.entries(m).some(([k, v]) => !label(k) || !(v === null || Number.isFinite(v)))) throw Error('Invalid capture');
  }
  return data.captures;
}

export const writeCohort = captures => JSON.stringify({ version: 1, captures });

function cohortRanks(values) {
  const order = values.map((_, i) => i).sort((i, j) => values[i] - values[j]);
  const result = [];
  for (let start = 0, end; start < order.length; start = end) {
    end = start + 1;
    while (end < order.length && values[order[end]] === values[order[start]]) end++;
    for (let i = start; i < end; i++) result[order[i]] = (start + end + 1) / 2;
  }
  return result;
}

// Center first so repeated decimals have exactly zero variance.
const cohortMean = a => a[0] + a.reduce((s, v) => s + (v - a[0]), 0) / a.length;
function cohortFit(x, y) {
  if (!x.length) return { r: null, slope: null, intercept: null };
  const mx = cohortMean(x), my = cohortMean(y);
  const scale = (a, mean) => a.reduce((m, v) => Math.max(m, Math.abs(v - mean)), 0) || 1;
  const sx = scale(x, mx), sy = scale(y, my);
  let xx = 0, xy = 0, yy = 0;
  for (let i = 0; i < x.length; i++) {
    const dx = (x[i] - mx) / sx, dy = (y[i] - my) / sy;
    xx += dx * dx; xy += dx * dy; yy += dy * dy;
  }
  const slope = xx ? xy / xx * sy / sx : null;
  const r = xx && yy ? Math.min(1, Math.max(-1, xy / Math.sqrt(xx * yy))) : null;
  return { r, slope, intercept: slope === null ? null : my - slope * mx };
}

function cohortSummary(values) {
  const a = [...values].sort((x, y) => x - y), n = a.length, mean = cohortMean(a);
  const q = p => {
    const i = p * (n - 1), j = Math.floor(i);
    return a[j] + (a[Math.ceil(i)] - a[j]) * (i - j);
  };
  const sd = n > 1 ? Math.sqrt(a.reduce((s, v) => s + (v - mean) ** 2, 0) / (n - 1)) : null;
  const q1 = q(.25), q3 = q(.75), iqr = q3 - q1;
  return { stats: { n, mean, median: q(.5), iqr, sd },
    outside: v => n >= 4 && (v < q1 - 1.5 * iqr || v > q3 + 1.5 * iqr) };
}

/** Both the trend and group summaries use the same complete pairs. Never discard flagged points. */
export function analyzeCohort(rows, xKey, yKey) {
  const pairs = rows.map(row => ({ row, x: row.metrics[xKey], y: row.metrics[yKey] }))
    .filter(p => Number.isFinite(p.x) && Number.isFinite(p.y));
  const x = pairs.map(p => p.x), y = pairs.map(p => p.y);
  const groups = new Map(), buckets = new Map();
  if (pairs.length) {
    const sx = cohortSummary(x), sy = cohortSummary(y);
    for (const p of pairs) {
      p.flag = sx.outside(p.x) || sy.outside(p.y);
      if (!buckets.has(p.row.group)) buckets.set(p.row.group, []);
      buckets.get(p.row.group).push(p.y);
    }
    for (const [key, values] of buckets) groups.set(key, cohortSummary(values).stats);
  }
  return { pairs, groups, ...cohortFit(x, y), rho: cohortFit(cohortRanks(x), cohortRanks(y)).r };
}
