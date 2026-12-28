import type { Method, Track } from './trajectory';

/** Export observations only. Keep numeric zero distinct from an absent angle. */
export function exportRows(track: Track, method: Method): string {
  const header =
    'sample_index,time_s,from_top_ms,downswing_percent,pelvis_deg,' +
    method +
    '_deg,separation_deg,club_markers';
  const rows = track.rows.map((row) => {
    const delta = row.time - track.rows[0].time;
    return [
      row.index,
      row.time,
      Number((delta * 1000).toFixed(6)),
      Number(((100 * delta) / track.duration).toFixed(6)),
      row.pelvis,
      row.upper,
      row.separation,
      row.club,
    ].join(',');
  });
  return [header, ...rows, ''].join('\r\n');
}
