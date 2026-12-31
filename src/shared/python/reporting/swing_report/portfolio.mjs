/**
 * Draws a swing portfolio page (#17826).
 *
 * `portfolio.py` inlines this file and `portfolio_parts.mjs` into the offline page.
 * Every number, verdict and explanation comes from the page data built by
 * `build_portfolio`; nothing here decides what counts as a difference.
 */

import {
  badge,
  card,
  choice,
  el,
  flat,
  isNumber,
  note,
  quantity,
  range,
  row,
  table,
  timeline,
  unitText,
  vector,
  words,
} from './portfolio_parts.mjs';
import { labTiles, labView } from './portfolio_lab.mjs';

const SEGMENTS = {
  pelvis: 'Pelvis',
  thorax: 'Thorax',
  lead_upper_arm: 'Lead Arm',
  club: 'Club',
  lead_forearm: 'Lead Forearm',
};
const CONVENTIONS = {
  norm: {
    letter: 'a',
    title: 'Total Speed',
    caveat: 'Has no direction and includes roll about the segment’s own axis.',
  },
  global_z: {
    letter: 'b',
    title: 'Global Z',
    caveat: 'Turn about the vertical. Understates segments on an inclined plane, most of all the club.',
  },
  axial_roll: {
    letter: 'c',
    title: 'Axial Roll',
    caveat: 'Roll about the segment’s own long axis. Not a sequence measure, so it is left out of the order check.',
  },
  fsp_normal: {
    letter: 'd',
    title: 'Swing Plane (FSP Normal)',
    caveat: 'Turn within the functional swing plane. The default. Depends on the plane fitted to the clubhead path.',
  },
};
const X_FACTOR = {
  horizontal_projection: 'Horizontal Projection',
  cardan_axial: 'Cardan Axial (ISB)',
};
const SHAFT = {
  shaft_lead_lag: 'Shaft Kick · Lead (+) / Lag (−)',
  shaft_toe_up_droop: 'Shaft Droop · Toe Up (+) / Down (−)',
};
const WRIST = ['flexion', 'ulnar_deviation', 'pronation'];
const KPIS = [
  ['sequence_fsp_normal_club_peak_speed', 'Club Peak Speed'],
  ['x_factor_cardan_axial_top', 'X-Factor at Top'],
  ['x_factor_cardan_axial_stretch', 'X-Factor Stretch'],
  ['lead_flexion_impact', 'Lead Wrist at Impact, Bow (+)'],
  ['shaft_lead_lag', 'Shaft Kick at Impact'],
];
const ORDER = {
  consistent: ['✓', 'Consistent', 'All three sequence conventions give the same peak order.'],
  differs: ['≠', 'Differs', 'The peak order depends on the convention.'],
  unresolved: ['?', 'Unresolved', 'Some peaks are closer in time than the timing resolution.'],
};

const sequencePrefix = (id) => id === 'axial_roll' ? 'axial_roll_' : `sequence_${id}_`;

/** Name a metric or curve key for a reader. */
function nameOf(key) {
  if (key in SHAFT) return SHAFT[key];
  for (const [id, convention] of Object.entries(CONVENTIONS)) {
    const prefix = sequencePrefix(id);
    if (!key.startsWith(prefix)) continue;
    const rest = key.slice(prefix.length);
    const segment = Object.keys(SEGMENTS).find((name) => rest === name || rest.startsWith(`${name}_`));
    if (!segment) break;
    return [convention.title, SEGMENTS[segment], words(rest.slice(segment.length + 1))]
      .filter(Boolean)
      .join(' · ');
  }
  for (const [id, title] of Object.entries(X_FACTOR)) {
    const prefix = `x_factor_${id}`;
    if (key.startsWith(prefix)) {
      return ['X-Factor', title, words(key.slice(prefix.length + 1))].filter(Boolean).join(' · ');
    }
  }
  return words(key);
}

// ---------------------------------------------------------------- Report pieces

/** Every metric of a swing, including the shaft deflections. */
function metricsOf({ manifest }) {
  return {
    ...manifest.metrics,
    shaft_lead_lag: manifest.shaft.lead_lag,
    shaft_toe_up_droop: manifest.shaft.toe_up_droop,
  };
}

function sourceBadges(channel) {
  const icon = { measured: '●', fitted: '◆', simulated: '△' }[channel.provenance];
  return [
    badge('source', icon, words(channel.provenance)),
    isNumber(channel.residual) &&
      badge('source', 'ε', `Residual ${channel.residual.toPrecision(2)} ${unitText(channel.units)}`),
  ];
}

function metricTable(caption, metrics) {
  const rows = Object.entries(metrics).map(([key, channel]) => {
    if (!('value' in channel)) {
      return el(
        'tr',
        { class: 'sp-muted' },
        el('th', { scope: 'row' }, nameOf(key)),
        el('td', { colspan: 3 }, `Not available: ${channel.detail}`),
      );
    }
    return row([
      nameOf(key),
      quantity(channel.value, channel.units),
      range(channel.bounds, channel.units),
      sourceBadges(channel),
    ]);
  });
  return table(caption, ['Metric', 'Value', 'Limits', 'Source'], rows);
}

const pick = (metrics, test) => Object.fromEntries(Object.entries(metrics).filter(([key, c]) => test(key, c)));
const starts = (prefix) => (key) => key.startsWith(prefix);

function orderBadge(order) {
  if (!order) return badge('source', '–', 'Peak Order Not Reported', 'The report was saved without a peak order.');
  const [icon, text, title] = ORDER[order.check];
  return badge(`order-${order.check}`, icon, `Peak Order: ${text}`, title);
}

function orderList(order) {
  if (!order) return note('No peak order was reported.');
  return [
    note(ORDER[order.check][2]),
    el(
      'ul',
      { class: 'sp-orders' },
      Object.entries(order.order).map(([id, names]) =>
        el(
          'li',
          null,
          el('b', null, `(${CONVENTIONS[id].letter}) ${CONVENTIONS[id].title}: `),
          names.map((name) => SEGMENTS[name]).join(' → '),
        ),
      ),
    ),
  ];
}

/** The key numbers with their limits and source, or the reason one is missing. */
function kpiStrip(report) {
  const metrics = metricsOf(report);
  return el(
    'dl',
    { class: 'sp-kpis' },
    KPIS.map(([key, label]) => {
      const channel = metrics[key];
      const details =
        channel && 'value' in channel
          ? [quantity(channel.value, channel.units), range(channel.bounds, channel.units), sourceBadges(channel)]
          : ['—', channel?.detail ?? 'Not reported'];
      const [value, ...rest] = details;
      return el(
        'div',
        null,
        el('dt', null, label),
        el('dd', null, value),
        rest.map((detail) => el('dd', { class: 'sp-small' }, detail)),
      );
    }),
  );
}

// ---------------------------------------------------------------- Swing page

function sequencePlot(time, id) {
  if (!time) return null;
  const roll = id === 'axial_roll';
  const { letter, title } = CONVENTIONS[id];
  const parts = roll ? ['lead_upper_arm', 'lead_forearm', 'club'] : ['pelvis', 'thorax', 'lead_upper_arm', 'club'];
  return time.plot(`(${letter}) ${title}`, 'deg/s', parts.map((part) => [sequencePrefix(id) + part, SEGMENTS[part]]));
}

function sequenceTab({ report, time }) {
  const body = el('div', { class: 'sp-stack' });
  const show = (id) => {
    time?.clear();
    body.replaceChildren(
      ...(time ? [sequencePlot(time, id)] : []),
      note(CONVENTIONS[id].caveat),
      metricTable(
        CONVENTIONS[id].title,
        pick(metricsOf(report), starts(sequencePrefix(id))),
      ),
    );
  };
  show('fsp_normal');
  return [
    choice(
      'Angular Velocity Convention',
      Object.entries(CONVENTIONS).map(([id, { letter, title }]) => [id, `(${letter}) ${title}`]),
      'fsp_normal',
      show,
    ),
    body,
    orderList(report.sequence_order),
  ];
}

const labTab = ({ time }) => el('div', { class: 'sp-lab' },
  Object.entries(CONVENTIONS).map(([id, c]) =>
    el('div', { class: 'sp-stack' }, sequencePlot(time, id) ?? el('h3', null, c.title), note(c.caveat)),
  ),
);

const wristTab = ({ page, report, time }) => [
  WRIST.map((name) => {
    const labels = page.wrist_labels[name];
    return [note(`${labels.coaching} · ISB: ${labels.isb}`),
      time?.plot(labels.coaching, 'deg', [[`lead_${name}`, 'Lead'], [`trail_${name}`, 'Trail']])];
  }),
  metricTable('Wrist and Forearm at Events', pick(metricsOf(report), (key) => /^(lead|trail)_/.test(key))),
];

const xFactorTab = ({ report, time }) => [
  time?.plot('X-Factor', 'deg', Object.entries(X_FACTOR).map(([id, label]) => [`x_factor_${id}`, label])),
  note('Stretch is the peak from Top to P6 minus the value at Top. Compare values within one convention only.'),
  metricTable('X-Factor and Stretch', pick(metricsOf(report), starts('x_factor_'))),
];

const shaftTab = ({ report }) => [
  note('Flexible-shaft tip deflection at Impact in the club frame. Positive kick is the head ahead of the hands; positive droop is toe-up. The manifest holds no deflection curve.'),
  metricTable('Shaft Kick and Deflection', pick(metricsOf(report), starts('shaft_'))),
];

const TABS = {
  'Kinematic Sequence': sequenceTab,
  'Convention Lab': labTab,
  Wrists: wristTab,
  'X-Factor Stretch': xFactorTab,
  Shaft: shaftTab,
  'All Metrics': ({ report }) => metricTable('All Metrics', metricsOf(report)),
};

function tabs(context) {
  const names = Object.keys(TABS);
  const id = `sp-${context.id}`;
  const panel = el('div', { id: `${id}-panel`, class: 'sp-stack', role: 'tabpanel', tabindex: '0' });
  const list = el('div', { class: 'sp-tabs', role: 'tablist', 'aria-label': 'Biomechanics' });
  const buttons = names.map((name, i) =>
    el(
      'button',
      {
        type: 'button',
        role: 'tab',
        id: `${id}-tab-${i}`,
        'aria-controls': panel.id,
        onclick: () => open(i),
        onkeydown: (event) => {
          const next = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: names.length - 1 }[event.key];
          if (next === undefined) return;
          event.preventDefault();
          const target = (next + names.length) % names.length;
          open(target);
          buttons[target].focus();
        },
      },
      name,
    ),
  );
  function open(index) {
    buttons.forEach((button, i) => {
      button.setAttribute('aria-selected', String(i === index));
      button.tabIndex = i === index ? 0 : -1;
    });
    context.time?.clear();
    panel.setAttribute('aria-labelledby', buttons[index].id);
    panel.replaceChildren(...flat([TABS[names[index]](context)]));
  }
  list.append(...buttons);
  open(0);
  const missing = context.report.curves
    ? 'Curves need strictly increasing elapsed times and a valid impact offset.'
    : 'No sampled curves in this report.';
  return card('Biomechanics', list, context.time?.controls ?? note(missing), panel);
}

// ---------------------------------------------------------------- Page

const isSwing = (entry) => entry.report.kind === 'swing';
const swingRoute = (entry) => `swing/${entry.id}`;

const comparisonName = ({ baseline, comparison }) => `${comparison.label} minus ${baseline.label}`;
const comparisonRoute = (i) => `compare/${i + 1}`;
const sides = ['baseline', 'comparison'];

function comparisonCard({ result }, i, link) {
  const available = result.metrics.filter((m) => m.status !== 'unavailable');
  const beyond = available.filter((m) => m.status === 'exceeds_uncertainty');
  return link(comparisonRoute(i), 'sp-card sp-tile', [
    el('h3', null, 'Compare · ', comparisonName(result)),
    words(result.pairing),
    note(`${beyond.length} of ${available.length} compared metrics differ beyond uncertainty.`),
    el('strong', { class: 'sp-back' }, 'Open Comparison →'),
  ]);
}

function differences(result, events) {
  const rows = events ? result.events : result.metrics;
  const caption = events ? 'Event Timing (ms)' : 'Metric Differences';
  if (!rows.length) return note(`${caption} unavailable.`);
  return table(
    caption,
    [events ? 'Event' : 'Metric', ...sides.map((s) => result[s].label), 'Change', 'Uncertainty Range', 'Result'],
    rows.map((m) => {
      const units = events ? 'ms' : m.units;
      const bounds = events ? m.bounds_ms : m.bounds;
      const tag = m.status === 'exceeds_uncertainty' ? 'strong' : 'span';
      return row([
        events ? m.name : [nameOf(m.name), m.event && ` · ${m.event}`],
        ...sides.map((s) => [
          quantity(m[events ? s + '_ms' : s], units),
          m[s + '_provenance'] && note(words(m[s + '_provenance'])),
        ]),
        el(tag, { title: m.reason || words(m.status) }, quantity(events ? m.delta_ms : m.delta, units)),
        bounds ? range(bounds, units) + ' ' + unitText(units) : '—',
        m.reason || words(m.status),
      ]);
    }),
  );
}

function extent(values) {
  let min = Infinity,
    max = -Infinity;
  for (const value of values)
    if (isNumber(value)) {
      min = Math.min(min, value);
      max = Math.max(max, value);
    }
  return min <= max ? [min, max] : [0, 0];
}

function overlay(curves, series, index) {
  const times = curves.from_impact_ms;
  const [low, high] = extent([...series.baseline, ...series.comparison]);
  const x = (i) => 12 + (776 * (times[i] - times[0])) / (times.at(-1) - times[0] || 1);
  const y = (v) => 145 - (125 * (v - low)) / (high - low || 1);
  const svg = vector('svg', { viewBox: '0 0 800 160', role: 'img', 'aria-label': 'Impact-Aligned Curves' });
  const line = (i, color) =>
    vector('line', { x1: x(i), x2: x(i), y1: 6, y2: 154, stroke: color, 'stroke-width': 2 });
  for (let i = 1; i < times.length; i++) {
    if (![i - 1, i].every((j) => series.exceeds[j] === true && sides.every((s) => isNumber(series[s][j]))))
      continue;
    const vertices = [i - 1, i]
      .map((j) => [x(j), y(series.baseline[j])])
      .concat([i, i - 1].map((j) => [x(j), y(series.comparison[j])]));
    svg.append(vector('polygon', { points: vertices.join(' '), fill: 'var(--sp-accent)', opacity: 0.18 }));
  }
  const impact = times.indexOf(0);
  if (impact >= 0) svg.append(line(impact, 'var(--sp-axis)'));
  sides.forEach((side, k) => {
    let d = '',
      move = true;
    series[side].forEach((v, i) => {
      if (!isNumber(v)) {
        move = true;
        return;
      }
      d += `${move ? 'M' : 'L'}${x(i)} ${y(v)} `;
      move = false;
    });
    svg.append(
      vector('path', {
        d,
        stroke: k ? 'var(--sp-accent)' : 'currentColor',
        fill: 'none',
        'stroke-width': 3,
        'stroke-dasharray': k ? '9 6' : 'none',
      }),
    );
  });
  svg.append(line(index, 'var(--sp-warning)'));
  return svg;
}

function sharedProjection(playbacks) {
  const bounds = [
    [Infinity, -Infinity],
    [Infinity, -Infinity],
  ];
  for (const playback of playbacks) {
    for (const frames of Object.values(playback?.lines ?? {})) {
      for (const line of frames)
        for (const p of line ?? []) {
          if (!p || !p.every(isNumber)) continue;
          [p[0], p[2]].forEach((v, i) => {
            bounds[i][0] = Math.min(bounds[i][0], v);
            bounds[i][1] = Math.max(bounds[i][1], v);
          });
        }
    }
  }
  const [[left, right], [bottom, top]] = bounds;
  const scale = Math.min(270 / Math.max(right - left, 0.01), 145 / Math.max(top - bottom, 0.01));
  return ([x, , z]) => [150 + scale * (x - (left + right) / 2), 85 - scale * (z - (top + bottom) / 2)];
}

function pose(playback, elapsed, project) {
  if (!playback?.elapsed_ms.length) return note('Playback unavailable.');
  const times = playback.elapsed_ms;
  if (elapsed < times[0] || elapsed > times.at(-1)) return note('Outside playback.');
  const frame = times.reduce((a, t, i) => (Math.abs(t - elapsed) < Math.abs(times[a] - elapsed) ? i : a), 0);
  const svg = vector('svg', { viewBox: '0 0 300 170', role: 'img', 'aria-label': 'Front Projection' });
  for (const [key, frames] of Object.entries(playback.lines)) {
    const points = frames[frame];
    if (!points?.length || points.some((p) => !p || !p.every(isNumber))) continue;
    svg.append(
      vector('polyline', {
        points: points.map(project).join(' '),
        stroke: key === 'club' ? 'var(--sp-accent)' : 'currentColor',
        'stroke-linecap': 'round',
        'stroke-width': key === 'club' ? 3 : 6,
        fill: 'none',
      }),
    );
  }
  return svg.childElementCount
    ? [svg, note(`Nearest Frame · ${quantity(times[frame], 'ms')}`)]
    : note('No pose at this frame.');
}

function curveView(page, pair) {
  const { result } = pair;
  const c = result.curves;
  if (result.pairing === 'averaged_reference') return note('Event values only for averaged references.');
  if (!c?.from_impact_ms.length || !Object.keys(c.series).length) return note('No shared curves available.');
  const times = c.from_impact_ms;
  const nearest = (t) => times.reduce((a, v, i) => (Math.abs(v - t) < Math.abs(times[a] - t) ? i : a), 0);
  const plots = el('div', { class: 'sp-stack' });
  const output = el('output');
  const slider = el('input', {
    type: 'range',
    min: 0,
    max: times.length - 1,
    value: nearest(0),
    'aria-label': 'Time From Impact',
    oninput: draw,
  });
  const select = el(
    'select',
    { 'aria-label': 'Channel', onchange: draw },
    Object.keys(c.series).map((key) => el('option', { value: key }, nameOf(key))),
  );
  const playbacks = sides.map((s) => page.reports.find((r) => r.id === pair[s])?.report.playback);
  const project = sharedProjection(playbacks);
  let timer;
  const play = el(
    'button',
    {
      type: 'button',
      onclick: () => {
        if (timer) {
          stop();
          return;
        }
        if (Number(slider.value) === times.length - 1) slider.value = 0;
        play.textContent = 'Pause';
        tick();
      },
    },
    'Play',
  );
  function stop() {
    clearTimeout(timer);
    timer = null;
    play.textContent = 'Play';
  }
  function tick() {
    if (!slider.isConnected) return stop();
    draw();
    const i = Number(slider.value);
    if (i === times.length - 1) return stop();
    timer = setTimeout(
      () => {
        slider.value = i + 1;
        tick();
      },
      times[i + 1] - times[i],
    );
  }
  slider.addEventListener('input', stop);
  function draw() {
    const i = Number(slider.value),
      series = c.series[select.value];
    const status =
      series.exceeds[i] == null ? 'Unavailable' : series.exceeds[i] ? 'Exceeds Uncertainty' : 'Within Uncertainty';
    slider.setAttribute('aria-valuetext', times[i] + ' ms from impact');
    output.replaceChildren(
      times[i] + ' ms from impact · Δ ' + quantity(series.delta[i], series.units) + ' · ',
      el(
        'span',
        {
          class: series.exceeds[i] ? '' : 'sp-note',
          title: 'Noise limit ±' + quantity(series.limit[i], series.units),
        },
        status,
      ),
    );
    plots.replaceChildren(
      el(
        'div',
        { class: 'sp-pair' },
        sides.map((s, k) => {
          const elapsed = c[s + '_elapsed_ms'][i];
          return el(
            'div',
            null,
            el('strong', null, result[s].label),
            note(quantity(elapsed, 'ms') + ' elapsed'),
            pose(playbacks[k], elapsed, project),
            quantity(series[s][i], series.units),
          );
        }),
      ),
      overlay(c, series, i),
    );
  }
  draw();
  const jumps = result.events.filter((e) => times[0] <= e.baseline_ms && e.baseline_ms <= times.at(-1));
  return card(
    'Impact-Aligned Comparison',
    select,
    plots,
    note(
      `Solid · ${result.baseline.label}   /   Dashed · ${result.comparison.label}. Shading marks differences beyond uncertainty.`,
    ),
    el('div', { class: 'sp-time-range' }, note(times[0] + ' ms'), note('From Impact'), note(times.at(-1) + ' ms')),
    slider,
    output,
    el(
      'div',
      { class: 'sp-choice' },
      play,
      jumps.map((e) =>
        el(
          'button',
          {
            type: 'button',
            title: 'Nearest sample to baseline ' + e.name,
            onclick: () => {
              stop();
              slider.value = nearest(e.baseline_ms);
              draw();
            },
          },
          e.name,
        ),
      ),
    ),
  );
}

function comparisonView(page, pair) {
  const { result } = pair;
  return [
    note('All changes are comparison minus baseline. Impact is 0 ms.'),
    curveView(page, pair),
    result.notes.map((text) => note(text)),
    card('Events', differences(result, true)),
    card('Metrics', differences(result, false)),
  ];
}
function hubView(page, link) {
  const references = page.reports.filter((entry) => !isSwing(entry)).map((entry) => entry.report);
  return [
    el('h2', null, 'Swing Cards'),
    page.reports
      .filter(isSwing)
      .map((entry) =>
        link(swingRoute(entry), 'sp-card sp-tile', [
          el('h3', null, entry.report.label),
          orderBadge(entry.report.sequence_order),
          kpiStrip(entry.report),
        ]),
      ),
    page.comparisons.length > 0 && [
      el('h2', null, 'Comparisons'),
      el(
        'div',
        { class: 'sp-tiles' },
        page.comparisons.map((pair, i) => comparisonCard(pair, i, link)),
      ),
    ],
    references.map((r) => note(`Averaged reference: ${r.label}, ${r.sample_count} swings, event values only.`)),
    labTiles(page.labs, link),
  ];
}

function swingTimeline(report) {
  const project = sharedProjection([report.playback]);
  return timeline(report, (playback, t) => pose(playback, t, project));
}

const swingView = (page, { id, report }) => [
  el(
    'p',
    null,
    orderBadge(report.sequence_order),
    badge('source', null, `${words(report.manifest.handedness)}-Handed`),
  ),
  card('Key Numbers', kpiStrip(report)),
  tabs({ page, id, report, time: swingTimeline(report) }),
];

/**
 * Draw `page` into `root`. With `links`, views live in the address, so a view can be
 * bookmarked; without it, the host keeps its own address and title.
 *
 * Returns a function that removes everything it added.
 */
export function mountPortfolio(root, page, { links = false } = {}) {
  const main = el('main', { tabindex: '-1' });
  const link = (route, style, children) =>
    el(
      'a',
      {
        href: `#${route}`,
        class: style,
        onclick: (event) => {
          if (links) return;
          event.preventDefault();
          show(route, true);
        },
      },
      children,
    );
  const swings = new Map(page.reports.filter(isSwing).map((entry) => [swingRoute(entry), entry]));

  const pairs = new Map(page.comparisons.map((pair, i) => [comparisonRoute(i), pair]));
  const labs = new Map((page.labs ?? []).map((lab) => [`lab/${lab.id}`, lab]));
  function show(route, focus) {
    const pair = pairs.get(route);
    const entry = swings.get(route);
    const lab = labs.get(route);
    main.replaceChildren(
      ...flat([
        (entry || pair || lab) && link('', 'sp-back', ['← Portfolio']),
        el(
          'h1',
          null,
          pair ? comparisonName(pair.result) : entry ? entry.report.label : lab ? lab.title : page.title,
        ),
        pair
          ? comparisonView(page, pair)
          : entry
            ? swingView(page, entry)
            : lab
              ? labView(lab)
              : hubView(page, link),
      ]),
    );
    if (focus) {
      main.focus({ preventScroll: true });
      root.scrollIntoView?.({ block: 'start' });
    }
  }

  const current = () => (links ? location.hash.slice(1) : '');
  const onHash = () => show(current(), true);
  root.replaceChildren(el('div', { class: 'sp' }, main));
  if (links) {
    document.title = page.title;
    window.addEventListener('hashchange', onHash);
  }
  show(current(), false);
  return () => {
    window.removeEventListener('hashchange', onHash);
    root.replaceChildren();
  };
}
