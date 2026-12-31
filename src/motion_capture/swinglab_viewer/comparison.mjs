/** Read only anonymous aggregate data. No file content becomes markup. */
const comparison = $('comparison'), phase = $('phase'), metric = $('metric');
const displayValue = v => v == null ? '—' : Number(v.toPrecision(3)).toString();
const finiteOrGap = v => v === null || Number.isFinite(v);
function checkProfile({ trials, metrics, hotspots }) {
  const names = Object.keys(metrics);
  const samples = series => Array.isArray(series) && series.length === 91 && series.every(finiteOrGap);
  if (!Number.isSafeInteger(trials) || trials < 2 || !names.length || names.length > 100 ||
      !names.every(name => {
        const { mean, sd, noise, count } = metrics[name];
        return name.trim() && name.length <= 100 && samples(mean) && samples(sd) && finiteOrGap(noise) && noise >= 0 &&
          sd.every((v, i) => (v === null) === (mean[i] === null) && v >= 0) &&
          samples(count) && count.every((n, i) => Number.isInteger(n) && n >= 0 && n <= trials && (n < 2) === (mean[i] === null));
      }) || !Array.isArray(hotspots) || !hotspots.every(h => names.includes(h.metric) &&
        Number.isInteger(h.pin) && h.pin >= 1 && h.pin <= 10 && Number.isFinite(h.sd) &&
        Number.isFinite(h.range) && finiteOrGap(h.cv))) throw new Error('Invalid comparison');
  return names;
}

function plotComparison({ mean, sd, noise, count }, trials) {
  const canvas = $('bands'), w = canvas.width = Math.round(canvas.clientWidth * 2), h = canvas.height = 380;
  const ctx = canvas.getContext('2d'), x = i => 88 + (w - 114) * i / 90;
  const bounds = mean.flatMap((m, i) => m === null ? [] : [m - 2 * sd[i], m + 2 * sd[i]]);
  const low = Math.min(...bounds), high = Math.max(...bounds);
  const y = v => low === high ? 166 : 310 - 290 * (v - low) / (high - low);
  ctx.font = '22px system-ui'; ctx.textAlign = 'center';
  for (let i = 0; i <= 90; i += 10) {
    ctx.fillStyle = '#38505d'; ctx.fillRect(x(i), 10, 1, 320);
    ctx.fillStyle = '#c7d9e1'; ctx.fillText('P' + (i / 10 + 1), x(i), 365);
  }
  ctx.textAlign = 'right';
  if (!bounds.length) ctx.fillText('No overlapping samples', w - 32, 165);
  else for (const level of new Set([low, (low + high) / 2, high])) {
    ctx.fillStyle = '#c7d9e1'; ctx.fillText(displayValue(level), 72, y(level) + 7, 68);
    ctx.fillStyle = '#38505d'; ctx.fillRect(82, y(level), w - 105, 1);
  }
  for (const [k, color] of [[2, '#214854'], [1, '#33796f'], [0, '#adffde']]) {
    ctx.fillStyle = ctx.strokeStyle = color; ctx.lineWidth = 4;
    mean.forEach((m, i) => {
      if (m === null) return;
      ctx.beginPath(); ctx.moveTo(x(i), y(m + k * sd[i]));
      if (i && mean[i - 1] !== null) {
        for (const sign of [1, -1]) ctx.lineTo(x(i - 1), y(mean[i - 1] + sign * k * sd[i - 1]));
      }
      ctx.lineTo(x(i), y(m - k * sd[i])); ctx.closePath(); ctx.fill(); ctx.stroke();
      if (!k) ctx.fillRect(x(i) - 2, y(m) - 2, 4, 4);
    });
  }
  const i = Number(phase.value);
  ctx.fillStyle = '#ffb454'; ctx.fillRect(x(i), 10, 3, 320);
  $('estimate').textContent = trials + ' swings · Estimated noise (RMS) ' + displayValue(noise);
  $('reading').textContent = Math.round(i / 90 * 100) + '% · ' + count[i] + ' swings · Mean ' + displayValue(mean[i]) + ' · SD ' + displayValue(sd[i]);
}

$('compare').onclick = () => $('profile').click();
$('closeProfile').onclick = () => comparison.close();
$('profile').onchange = async event => {
  const file = event.target.files[0];
  event.target.value = '';
  if (!file) return;
  try {
    if (file.size > 2000000) throw new Error('Too large');
    const data = JSON.parse(await file.text()), names = checkProfile(data);
    phase.value = 0;
    metric.replaceChildren(...names.map(name => new Option(name, name)));
    $('ranking').replaceChildren(...data.hotspots.slice(0, 5).map(h => {
      const item = document.createElement('li');
      item.textContent = 'P' + h.pin + ' · ' + h.metric + ' · SD ' + displayValue(h.sd) + ' · CV ' + displayValue(h.cv) + ' · Range ' + displayValue(h.range);
      return item;
    }));
    stop(); $('error').textContent = ''; comparison.showModal();
    phase.oninput = metric.onchange = () => plotComparison(data.metrics[metric.value], data.trials);
    metric.onchange();
  } catch { $('error').textContent = 'Choose a SwingLab comparison JSON file up to 2 MB.'; }
};
