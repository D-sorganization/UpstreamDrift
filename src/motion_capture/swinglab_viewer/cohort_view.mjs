/** Offline comparison view, independent of the playback loop. */
import { analyzeCohort, readCohort, writeCohort } from './cohort.mjs';

const cohortNumber = n => Number.isFinite(n) ? String(+n.toPrecision(4)) : '—';

function scatterPlot(canvas, result, colors, output) {
  const { pairs, slope, intercept } = result;
  const w = canvas.clientWidth, h = canvas.clientHeight, d = window.devicePixelRatio;
  canvas.width = w * d; canvas.height = h * d;
  const ctx = canvas.getContext('2d');
  ctx.scale(d, d);
  canvas.onclick = null;
  output.textContent = pairs.length ? 'Select a point to inspect the capture.' : 'No complete pairs for these axes.';
  if (!pairs.length) return;
  const axis = (key, start, end) => {
    let min = Infinity, max = -Infinity;
    for (const p of pairs) { min = Math.min(min, p[key]); max = Math.max(max, p[key]); }
    if (min === max) { min -= .5; max += .5; }
    return { min, max, pos: v => start + (v - min) / (max - min) * (end - start) };
  };
  const x = axis('x', 50, w - 28), y = axis('y', h - 30, 18);
  ctx.font = '12px system-ui'; ctx.fillStyle = '#afc8d5'; ctx.strokeStyle = '#304654';
  for (let i = 0; i <= 4; i++) {
    const vx = x.min + (x.max - x.min) * i / 4, vy = y.min + (y.max - y.min) * i / 4;
    ctx.beginPath(); ctx.moveTo(44, y.pos(vy)); ctx.lineTo(w - 20, y.pos(vy)); ctx.stroke();
    ctx.textAlign = 'right'; ctx.fillText(cohortNumber(vy), 39, y.pos(vy) + 4, 38);
    ctx.textAlign = 'center'; ctx.fillText(cohortNumber(vx), x.pos(vx), h - 7, 48);
  }
  if (slope !== null) {
    ctx.save(); ctx.beginPath(); ctx.rect(44, 12, w - 64, h - 36); ctx.clip();
    ctx.beginPath(); ctx.strokeStyle = '#c4d7e4'; ctx.setLineDash([6, 4]);
    ctx.moveTo(x.pos(x.min), y.pos(slope * x.min + intercept));
    ctx.lineTo(x.pos(x.max), y.pos(slope * x.max + intercept)); ctx.stroke(); ctx.restore();
  }
  for (const p of pairs) {
    ctx.fillStyle = colors.get(p.row.group);
    ctx.beginPath(); ctx.arc(x.pos(p.x), y.pos(p.y), 5, 0, 2 * Math.PI); ctx.fill();
    if (p.flag) { ctx.strokeStyle = '#ffca80'; ctx.beginPath(); ctx.arc(x.pos(p.x), y.pos(p.y), 8, 0, 2 * Math.PI); ctx.stroke(); }
  }
  canvas.onclick = e => {
    const distance = p => Math.hypot(e.offsetX - x.pos(p.x), e.offsetY - y.pos(p.y));
    const p = pairs.reduce((a, b) => distance(a) < distance(b) ? a : b);
    output.textContent = [p.row.player, p.row.group, p.row.club, p.row.source.toUpperCase(),
      'X ' + cohortNumber(p.x), 'Y ' + cohortNumber(p.y), ...(p.flag ? ['IQR flag'] : [])].join(' · ');
  };
}

export function setupCohort(get, pause) {
  const modal = get('cohort'), file = get('cohortFile'), save = get('saveCohort');
  const x = get('xMetric'), y = get('yMetric');
  let rows = [];
  function refresh() {
    if (!rows.length || !modal.open) return;
    const result = analyzeCohort(rows, x.value, y.value);
    const { r, rho, pairs, groups } = result;
    get('stats').replaceChildren();
    for (const [label, value] of [['Paired N', pairs.length], ['Pearson r', r], ['Spearman ρ', rho], ['R²', r === null ? null : r * r]]) {
      const item = document.createElement('div'), number = document.createElement('strong');
      number.textContent = cohortNumber(value); item.append(label, number); get('stats').append(item);
    }
    const colors = new Map();
    get('distribution').textContent = 'By group · ' + y.value;
    get('groupRows').replaceChildren();
    for (const [group, { n, mean, median, iqr, sd }] of groups) {
      colors.set(group, `hsl(${(166 + colors.size * 137) % 360} 78% 72%)`);
      const tr = get('groupRows').insertRow();
      const name = tr.insertCell(); name.style.color = colors.get(group);
      name.textContent = '● ' + group + (n < 5 ? ' · Small N' : '');
      for (const v of [n, mean, median, iqr, sd]) tr.insertCell().textContent = cohortNumber(v);
    }
    const flags = pairs.filter(p => p.flag).length, players = new Set(pairs.map(p => p.row.player)).size;
    get('cohortInfo').textContent = [players + ' players', (rows.length - pairs.length) + ' incomplete',
      flags + (flags === 1 ? ' IQR flag retained' : ' IQR flags retained'), ...(players < 5 ? ['Small sample'] : []), ...(players < pairs.length ? ['Repeated players'] : [])].join(' · ');
    get('provenance').textContent = 'Derived from ' + [...new Set(rows.map(p => p.source.toUpperCase()))].join(' + ') +
      '. Reported values come from the index. Each point is one capture. The dashed line shows the pooled fit.';
    scatterPlot(get('scatter'), result, colors, get('point'));
  }
  get('explore').onclick = () => { pause(); modal.showModal(); refresh(); };
  get('closeCohort').onclick = () => modal.close();
  get('importCohort').onclick = () => file.click();
  file.onchange = async () => {
    const files = [...file.files];
    if (!files.length) return;
    get('importCohort').disabled = true;
    try {
      const next = [];
      if (files.reduce((sum, f) => sum + f.size, 0) > 16 * 1024 * 1024) throw Error('Batch too large');
      for (const f of files) {
        for (const row of readCohort(await f.text())) next.push(row);
      }
      const keys = [...new Set(next.flatMap(row => Object.keys(row.metrics)))];
      if (keys.length < 2) throw Error('Missing metrics');
      for (const select of [x, y]) select.replaceChildren(...keys.map(k => new Option(k, k)));
      y.selectedIndex = 1; rows = next;
      get('cohortHelp').hidden = true; get('analysis').hidden = false;
      save.disabled = false; get('cohortError').textContent = ''; refresh();
    } catch {
      get('cohortError').textContent = 'Invalid cohort. Use v1 JSON with at least two metrics, up to 16 MiB total.';
    } finally { file.value = ''; get('importCohort').disabled = false; }
  };
  save.onclick = () => {
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([writeCohort(rows)], { type: 'application/json' }));
    link.download = 'cohort.json'; link.click(); setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  x.onchange = y.onchange = refresh;
  new ResizeObserver(refresh).observe(get('scatter'));
}
