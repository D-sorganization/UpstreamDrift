/**
 * Draws the report of one swing (#18234). `build.py` inlines this file after
 * `portfolio_parts.mjs`. Every number and verdict comes from the report document.
 */
import { badge, el, isNumber, note, row, table } from '../../../shared/python/reporting/swing_report/portfolio_parts.mjs';

const { report, explanations, enough_references: enough, viewer } = JSON.parse(document.getElementById('data').textContent);
const times = report.time_s, first = times[0], last = times[times.length - 1];
const SEVERITY = { outlier: ['▲', 'Outside the range'], watch: ['◆', 'Worth a look'], info: ['●', 'For information'] };
const CHECK = { pass: ['✓', 'Pass'], warn: ['◆', 'Warning'], fail: ['▲', 'Fail'], unknown: ['?', 'Not known'] };

/** Four significant digits without exponents, and a true minus sign. */
function number(value) {
  if (!isNumber(value)) return '—';
  const digits = value === 0 ? 0 : Math.max(0, 3 - Math.floor(Math.log10(Math.abs(value))));
  return String(Number(value.toFixed(Math.min(digits, 6)))).replace('-', '−');
}

// --------------------------------------------------------------- Shared time
const followers = [];
let now = 0;
function nearest(time) {
  let low = 0, high = times.length - 1;
  while (high - low > 1) { const mid = (low + high) >> 1; if (times[mid] <= time) low = mid; else high = mid; }
  return time - times[low] <= times[high] - time ? low : high;
}
/** Move every chart, video and the 3D model to one instant, except its `origin`. */
function moveTo(time, origin) {
  now = nearest(time);
  for (const [owner, follow] of followers) if (owner !== origin) follow(times[now]);
}
const step = (count) => moveTo(times[Math.min(Math.max(now + count, 0), times.length - 1)]);

// ------------------------------------------------------------------- Charts
const svg = (tag, props, ...children) => {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(props)) node.setAttribute(key, value);
  node.append(...children);
  return node;
};
function ticks(low, high) {
  const rough = (high - low) / 4, power = 10 ** Math.floor(Math.log10(rough));
  const size = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= rough);
  const made = [];
  for (let i = Math.ceil(low / size); i * size <= high; i++) made.push(i * size);
  return made;
}
/** Runs of samples without a gap, as lists of indices. */
function runs(...lines) {
  const made = [[]];
  times.forEach((_, i) => (lines.every((line) => isNumber(line[i])) ? made.at(-1).push(i) : made.push([])));
  return made.filter((run) => run.length > 0);
}
const trace = (indices, values, x, y) => indices.map((i) => `${x(times[i]).toFixed(1)} ${y(values[i]).toFixed(1)}`).join('L');
/** Colour belongs to a series' place in the document. After eight, grey. */
const color = (i) => (i < 8 ? `var(--sr-${i + 1})` : 'var(--sp-axis)');

function chart({ title, unit, series, band }) {
  const readings = series.map(() => el('b', null)), rangeNow = el('b', null), stage = el('div', null);
  const legend = el('ul', { class: 'sr-legend' },
    series.map((line, i) => el('li', null, el('span', { class: 'sr-key', style: `background:${color(i)}` }), line.name, ' ', readings[i])),
    band && el('li', null, el('span', { class: 'sr-key sr-band', style: 'background:var(--sp-ink-2)' }), band.label, ' ', rangeNow));
  const all = [...series.map((line) => line.values), ...(band ? [band.low, band.high] : [])].flat().filter(isNumber);
  let low = all.reduce((a, b) => Math.min(a, b), 0), high = all.reduce((a, b) => Math.max(a, b), 0);
  if (low === high) high = 1;
  [low, high] = [low * 1.05, high * 1.05];
  let place = () => {};
  function draw(width) {
    const height = width < 520 ? 220 : 270, left = 58, right = 12, top = 34, floor = height - 34;
    const x = (t) => left + ((t - first) / (last - first)) * (width - left - right);
    const y = (v) => floor - ((v - low) / (high - low)) * (floor - top);
    const line = (x1, y1, x2, y2, stroke, more = {}) => svg('line', { x1, y1, x2, y2, stroke, ...more });
    const text = (at, height_, anchor, words) => svg('text', { x: at, y: height_, 'text-anchor': anchor }, words);
    const cursor = line(0, top, 0, floor, 'var(--sp-ink)');
    const dots = series.map((_, i) => svg('circle', { r: 4, fill: color(i), stroke: 'var(--sp-surface)', 'stroke-width': 2 }));
    let taken = -Infinity;
    const picture = svg('svg', { viewBox: `0 0 ${width} ${height}`, role: 'img', tabindex: 0, 'aria-label': `${title}, ${unit}. Left and right arrow keys move through time.` },
      ...ticks(low, high).flatMap((v) => [line(left, y(v), width - right, y(v), v === 0 ? 'var(--sp-axis)' : 'var(--sp-grid)'), text(left - 8, y(v) + 4, 'end', number(v))]),
      ...ticks(first, last).map((t) => text(x(t), floor + 18, 'middle', number(t))),
      text(width - right, height - 1, 'end', 'Time (s)'), text(0, 12, 'start', unit),
      ...report.events.flatMap(({ name, time_s: t }) => {
        const half = name.length * 3.6, at = Math.min(Math.max(x(t), left + half), width - half), fits = at - half > taken + 6;
        if (fits) taken = at + half;
        return [line(x(t), top, x(t), floor, 'var(--sp-axis)', { 'stroke-dasharray': '3 4' }), ...(fits ? [text(at, top - 8, 'middle', name)] : [])];
      }),
      ...(band ? runs(band.low, band.high).map((run) => svg('path', { d: `M${trace(run, band.high, x, y)}L${trace(run.toReversed(), band.low, x, y)}Z`, fill: 'var(--sp-ink-2)', 'fill-opacity': 0.18 })) : []),
      ...series.map((s, i) => svg('path', { d: runs(s.values).map((run) => `M${trace(run, s.values, x, y)}`).join(''), fill: 'none', stroke: color(i), 'stroke-width': 2, 'stroke-linejoin': 'round' })).reverse(),
      cursor, ...dots);
    const point = (event) => {
      const box = picture.getBoundingClientRect(), at = ((event.clientX - box.left) / box.width) * width;
      moveTo(first + ((at - left) / (width - left - right)) * (last - first));
    };
    for (const kind of ['pointermove', 'pointerdown']) picture.addEventListener(kind, point);
    picture.addEventListener('keydown', (event) => {
      const count = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      if (count) { event.preventDefault(); step(count); }
    });
    place = () => {
      for (const end of ['x1', 'x2']) cursor.setAttribute(end, x(times[now]));
      series.forEach((s, i) => {
        const value = s.values[now], known = isNumber(value);
        readings[i].textContent = number(value);
        for (const [key, to] of Object.entries({ cx: x(times[now]), cy: known ? y(value) : 0, visibility: known ? 'visible' : 'hidden' })) dots[i].setAttribute(key, to);
      });
      if (band) rangeNow.textContent = `${number(band.low[now])} to ${number(band.high[now])}`;
    };
    place();
    stage.replaceChildren(picture);
  }
  let width = 0;
  new ResizeObserver(() => { if (stage.clientWidth && stage.clientWidth !== width) draw(width = stage.clientWidth); }).observe(stage);
  followers.push([stage, () => place()]);
  const values = el('details', null, el('summary', null, 'Show the numbers'));
  values.addEventListener('toggle', () => {
    if (values.children.length > 1) return;
    values.append(table(`${title} (${unit})`, ['Time (s)', ...series.map((s) => s.name)], times.map((t, i) => row([number(t), ...series.map((s) => number(s.values[i]))]))));
  });
  return el('div', { class: 'sr-chart' }, el('h4', null, title), legend, stage, series.length > 8 && note('Lines after the eighth are grey. The table names them all.'), values);
}

// -------------------------------------------------------------------- Media
/** With `start_s`, playing the video moves the charts, and the charts move it. */
function video({ label, file, start_s: start, speed = 1 }) {
  const player = el('video', { src: file, controls: true, preload: 'metadata', playsinline: true, 'aria-label': label });
  if (isNumber(start)) {
    player.addEventListener('timeupdate', () => { if (!player.paused) moveTo(start + player.currentTime * speed, player); });
    const follow = (time) => {
      const at = (time - start) / speed;
      if (player.paused && at >= 0 && at <= player.duration) player.currentTime = at;
    };
    followers.push([player, follow]);
    player.addEventListener('loadedmetadata', () => follow(times[now]));
  }
  return el('figure', null, player, el('figcaption', null, label));
}
const picture = ({ label, file }) => el('figure', null, el('img', { src: file, alt: label, loading: 'lazy' }), el('figcaption', null, label));

function model() {
  const frame = el('iframe', { title: '3D model of the swing', sandbox: 'allow-scripts' });
  frame.srcdoc = viewer;
  const follow = (time) => frame.contentWindow?.postMessage({ type: 'swing-time', time }, '*');
  followers.push([frame, follow]);
  frame.addEventListener('load', () => follow(times[now]));
  addEventListener('message', (event) => {
    if (event.source === frame.contentWindow && event.data?.type === 'swing-time' && isNumber(event.data.time)) moveTo(event.data.time, frame);
  });
  return [el('h2', { id: 'model' }, '3D Model'), el('p', { class: 'sr-lead sr-screen' }, 'Drag to rotate, scroll or pinch to zoom. The charts and the model stay on the same instant.'), frame];
}

// --------------------------------------------------------------------- Page
const swings = (count) => `${count} reference swing${count === 1 ? '' : 's'}`;
function flag({ title, severity, value, unit, range, reference_count: count, basis, explanation, item }) {
  return el('section', { class: `sp-card sr-flag sr-${severity}` },
    el('div', null, badge('flag', ...SEVERITY[severity]), isNumber(count) && count < enough && badge('flag', '?', `Provisional: only ${swings(count)}`)),
    el('h3', null, title),
    el('p', null, el('span', { class: 'sr-value' }, `${number(value)} ${unit}`), range && ` against ${number(range[0])} to ${number(range[1])} ${unit}`),
    el('p', null, explanation), note(`Basis: ${basis}${isNumber(count) ? ` (${swings(count)})` : ''}.`),
    item && !report.items[item].unavailable && el('a', { href: `#${item}` }, `See ${explanations.items[item].title}`));
}
const hint = (name, text) => el('div', null, el('dt', null, name), el('dd', null, text));
function item(id) {
  const { title, shows, read, caution } = explanations.items[id], { charts = [], videos = [], images = [], note: remark } = report.items[id];
  return el('section', { class: 'sp-card sr-item' }, el('h3', { id }, title), el('p', null, shows),
    videos.length > 0 && el('div', { class: 'sr-media' }, videos.map(video)),
    images.length > 0 && el('div', { class: 'sr-media' }, images.map(picture)),
    charts.map(chart), el('dl', { class: 'sr-hints' }, hint('How to read it', read), hint('Keep in mind', caution)), remark && note(remark));
}
const listed = (title, head, rows, none) => el('section', { class: 'sp-card' }, rows.length ? table(title, head, rows.map(row)) : note(none));
function page() {
  const ids = Object.keys(explanations.items).filter((id) => report.items[id]);
  const absent = ids.filter((id) => report.items[id].unavailable), shown = ids.filter((id) => !report.items[id].unavailable);
  const sections = Object.entries(explanations.sections).map(([key, text]) => [key, text, shown.filter((id) => explanations.items[id].section === key)]).filter(([, , members]) => members.length);
  const links = [['flags', 'Flags'], ...(viewer ? [['model', '3D Model']] : []), ...sections.map(([key, { title }]) => [key, title]), ['quality', 'Data and Assumptions']];
  return el('main', null,
    el('header', { class: 'sp-stack' }, el('h1', null, report.title), report.subtitle && el('p', { class: 'sr-lead' }, report.subtitle),
      report.synthetic && el('p', { class: 'sp-card sr-invented' }, 'This is an example made from invented numbers. It does not describe a real swing.')),
    report.headline?.length > 0 && el('dl', { class: 'sp-kpis' }, report.headline.map(({ label, value, unit, note: remark }) => el('div', { class: 'sp-card' }, el('dt', null, label), el('dd', null, isNumber(value) ? `${number(value)} ${unit}` : 'Not available'), remark && el('dd', { class: 'sp-small' }, remark)))),
    el('nav', { 'aria-label': 'Sections' }, links.map(([id, text]) => el('a', { href: `#${id}` }, text))),
    el('h2', { id: 'flags' }, 'Flags and Outliers'),
    report.flags.length ? el('div', { class: 'sp-tiles' }, report.flags.map(flag)) : note('No flags were raised. That does not mean every value was checked.'),
    viewer && model(),
    sections.map(([key, { title, intro }, members]) => [el('h2', { id: key }, title), el('p', { class: 'sr-lead' }, intro), members.map(item)]),
    el('h2', { id: 'quality' }, 'Data and Assumptions'),
    listed('Checks on the data', ['Check', 'Result', 'Detail'], report.data_quality.map((c) => [c.check, badge('flag', ...CHECK[c.status]), c.detail]), 'No data checks were supplied.'),
    listed('Assumptions behind the numbers', ['Assumption', 'What it affects'], report.assumptions.map((a) => [a.text, a.effect]), 'No assumptions were supplied.'),
    absent.length > 0 && listed('Not in this report', ['Item', 'Reason'], absent.map((id) => [explanations.items[id].title, report.items[id].unavailable])));
}
document.title = report.title;
document.getElementById('app').replaceChildren(page());
moveTo(report.events.find(({ name }) => name === 'Impact')?.time_s ?? first);
