import { plot, type Row, type Group, type Target, type inspect } from './window';

interface Selection {
  axes: readonly [string, string];
  source: string;
  group: Group | null;
  target: Target | null;
  central: boolean;
}

/** Bind the receipt to the ordered browser table, without exporting source values. */
export async function receipt(
  records: Row[],
  study: ReturnType<typeof inspect>,
  options: Selection,
  layout = plot(study.points, options.central),
) {
  const input = new TextEncoder().encode(JSON.stringify(records));
  const bytes = new Uint8Array(await crypto.subtle.digest('SHA-256', input));
  const tableSha256 = Array.from(bytes, (value) => value.toString(16).padStart(2, '0')).join('');
  return {
    schema: 'coaching-window/1',
    source: options.source,
    tableSha256,
    axes: options.axes,
    groupField: options.group?.field ?? null,
    target: options.target,
    central: options.central,
    total: study.total,
    hits: study.hits,
    scored: study.points.map(({ row, hit }, i) => ({ row, hit, offScale: layout.dots[i].off })),
    skipped: study.skipped,
  };
}
