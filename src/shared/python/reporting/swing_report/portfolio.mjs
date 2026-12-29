/**
 * Draws a swing portfolio page (#17826).
 *
 * One renderer, two hosts: `portfolio.py` inlines this file and `portfolio_parts.mjs`
 * into the offline page, and the web app imports it. Every number, verdict and
 * explanation comes from the page data built by `build_portfolio`; nothing here
 * decides what counts as a difference.
 */

import {
  badge,
  card,
  choice,
  color,
  createClock,
  createScope,
  el,
  fill,
  flat,
  format,
  isNumber,
  lineChart,
  note,
  poseViewer,
  quantity,
  range,
  row,
  svg,
  table,
  tickText,
  ticks,
  transport,
  unitText,
  videoViewer,
  words,
} from './portfolio_parts.mjs';

const SEGMENTS = {
  pelvis: 'Pelvis',
  thorax: 'Thorax',
  lead_upper_arm: 'Lead Arm',
  club: 'Club',
  lead_forearm: 'Lead Forearm',
};
// A segment keeps its color in every chart.
const SEGMENT_COLOR = { pelvis: 1, thorax: 2, lead_upper_arm: 3, club: 4, lead_forearm: 5 };
const SEQUENCE = ['pelvis', 'thorax', 'lead_upper_arm', 'club'];
const ROLL = ['lead_upper_arm', 'lead_forearm', 'club'];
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
const LOADS = /^(k?N|k?N[·.*\s]?m)$/;

/** Name a metric or curve key for a reader. */
function nameOf(key) {
  if (key in SHAFT) return SHAFT[key];
  for (const [id, convention] of Object.entries(CONVENTIONS)) {
    const prefix = id === 'axial_roll' ? 'axial_roll_' : `sequence_${id}_`;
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

const impactOf = ({ manifest }) => -manifest.clock.impact_offset_ms;

function eventsOf({ manifest }) {
  return Object.entries(manifest.events)
    .map(([name, event]) => [name, event.elapsed_ms + manifest.clock.impact_offset_ms])
    .sort((a, b) => a[1] - b[1]);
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
  if (!order) return badge('source', '–', 'Order Not Reported', 'The report was saved without a peak order.');
  const [icon, text, title] = ORDER[order.check];
  return badge(`order-${order.check}`, icon, `Order (a)/(b)/(d): ${text}`, title);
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

function kpiStrip(report, count = KPIS.length) {
  const metrics = metricsOf(report);
  return el(
    'dl',
    { class: 'sp-kpis' },
    KPIS.slice(0, count).map(([key, label]) => {
      const channel = metrics[key];
      const present = channel && 'value' in channel;
      return el(
        'div',
        null,
        el('dt', null, label),
        el('dd', null, present ? quantity(channel.value, channel.units) : '—'),
        count === KPIS.length &&
          el('dd', { class: 'sp-small' }, present ? sourceBadges(channel) : (channel?.detail ?? 'Not reported')),
      );
    }),
  );
}

function curveChart(context, title, picks, options) {
  const { report, clock, events, scope } = context;
  const { curves } = report;
  if (!curves) return card(title, note('No curves. The input was a capture manifest, which holds event values only.'));
  const found = picks.filter(([key]) => curves.series[key]);
  const missing = picks.filter(([key]) => !curves.series[key]).map(([, label]) => label);
  const gap = missing.length > 0 && note(`Not captured: ${missing.join(', ')}.`);
  if (!found.length) return card(title, gap);
  const impact = impactOf(report);
  const section = lineChart({
    title,
    units: curves.series[found[0][0]].units,
    times: curves.elapsed_ms.map((t) => t - impact),
    series: found.map(([key, label, slot, dash]) => ({
      label,
      color: color(slot),
      dash,
      values: curves.series[key].values,
      limits: curves.series[key].limits,
    })),
    events,
    clock,
    scope,
    ...options,
  });
  if (gap) section.append(gap);
  return section;
}

const segmentPicks = (prefix, names) =>
  names.map((name) => [`${prefix}_${name}`, SEGMENTS[name], SEGMENT_COLOR[name]]);

// ---------------------------------------------------------------- Biomechanics tabs

function sequenceTab(context) {
  const metrics = metricsOf(context.report);
  const body = el('div', { class: 'sp-stack' });
  const redraw = context.scope.region(body);
  const show = (id) =>
    redraw((scope) => [
      curveChart(
        { ...context, scope },
        `Kinematic Sequence · ${CONVENTIONS[id].title}`,
        segmentPicks(`sequence_${id}`, SEQUENCE),
        { height: 300 },
      ),
      note(CONVENTIONS[id].caveat),
      metricTable('Peak Speeds and Timing', pick(metrics, starts(`sequence_${id}_`))),
    ]);
  show('fsp_normal');
  return [
    choice(
      'Sequence Convention',
      ['fsp_normal', 'global_z'].map((id) => [id, `(${CONVENTIONS[id].letter}) ${CONVENTIONS[id].title}`]),
      'fsp_normal',
      show,
    ),
    orderList(context.report.sequence_order),
    body,
  ];
}

function conventionTab(context) {
  return [
    note('One angular velocity per segment, read four ways. A sequence is only comparable within one convention.'),
    el(
      'div',
      { class: 'sp-grid-2' },
      Object.entries(CONVENTIONS).map(([id, { letter, title, caveat }]) => {
        const roll = id === 'axial_roll';
        const section = curveChart(
          context,
          `(${letter}) ${title}`,
          segmentPicks(roll ? id : `sequence_${id}`, roll ? ROLL : SEQUENCE),
        );
        section.append(note(caveat));
        return section;
      }),
    ),
  ];
}

function wristTab(context) {
  return [
    el(
      'div',
      { class: 'sp-grid-3' },
      WRIST.map((name) => {
        const { coaching, isb } = context.page.wrist_labels[name];
        const section = curveChart(context, coaching, [
          [`lead_${name}`, 'Lead', 1],
          [`trail_${name}`, 'Trail', 2],
        ]);
        section.append(note(`ISB: ${isb}`));
        return section;
      }),
    ),
    metricTable(
      'Wrist and Forearm at Events',
      pick(metricsOf(context.report), (key) => /^(lead|trail)_/.test(key)),
    ),
  ];
}

const xFactorTab = (context) => [
  curveChart(
    context,
    'X-Factor',
    Object.entries(X_FACTOR).map(([id, title], i) => [`x_factor_${id}`, title, i + 1]),
    { height: 300 },
  ),
  note('Stretch is the peak from Top to P6 minus the value at Top. Compare values within one convention only.'),
  metricTable('X-Factor and Stretch', pick(metricsOf(context.report), starts('x_factor_'))),
];

const shaftTab = ({ report }) => [
  note('Flexible-shaft tip deflection at Impact in the club frame. Positive kick is the head ahead of the hands; positive droop is toe-up. The manifest holds no deflection curve.'),
  metricTable('Shaft Kick and Deflection', pick(metricsOf(report), starts('shaft_'))),
];

function loadsTab(context) {
  const metrics = pick(metricsOf(context.report), (_, channel) => LOADS.test(channel.units));
  const curves = Object.entries(context.report.curves?.series ?? {}).filter(([, c]) => LOADS.test(c.units));
  if (!Object.keys(metrics).length && !curves.length) {
    return note('Not available: this capture has no force or torque channels. Motion alone cannot supply them.');
  }
  const units = [...new Set(curves.map(([, c]) => c.units))];
  return [
    ...units.map((unit) =>
      curveChart(
        context,
        /m$/.test(unit) ? 'Torques' : 'Forces',
        curves.filter(([, c]) => c.units === unit).slice(0, 8).map(([key], i) => [key, nameOf(key), i + 1]),
      ),
    ),
    metricTable('Forces and Torques', metrics),
  ];
}

function planeTab({ report, entry }) {
  const { normal, rms_m: rms, window_ms: span } = report.manifest.conventions.plane;
  const impact = impactOf(report);
  return [
    note('Least-squares plane through the clubhead path. Switch on Swing Plane in the 3D view to see it.'),
    table('Functional Swing Plane', ['Quantity', 'Value'], [
      row(['Inclination From the Ground', quantity(entry.plane_inclination_deg, 'deg')]),
      row(['Fit Error (RMS)', quantity(rms * 1000, 'mm')]),
      row(['Fit Window From Impact', `${span.map((t) => format(t - impact, 'ms', true)).join(' to ')} ms`]),
      row(['Normal (X, Y, Z)', normal.map((v) => format(v, '', false, 3)).join(', ')]),
    ]),
  ];
}

function sensitivityView(result) {
  const extent = Math.max(...result.rows.flatMap((r) => r.bounds.map(Math.abs))) || 1;
  const at = (value) => 50 + (value / extent) * 48;
  return [
    el('p', null, badge('source', '△', 'Simulated'), ` ${result.label}`),
    table(
      'Effect of Each Change',
      ['Change', 'Result', 'Effect', 'Limits', 'Reading'],
      result.rows.map((r) => {
        const beyond = r.status === 'exceeds_uncertainty';
        const [low, high] = r.bounds;
        return row(
          [
            `${r.parameter} ${quantity(r.change, r.units, true)}`,
            r.metric,
            quantity(r.delta, r.metric_units, true),
            [
              svg(
                'svg',
                { class: 'sp-effect', viewBox: '0 0 100 16', width: 120, height: 19, 'aria-hidden': 'true' },
                svg('line', { class: 'sp-axis', x1: 50, x2: 50, y1: 0, y2: 16 }),
                svg('line', { class: 'sp-line', stroke: color(1), x1: at(low), x2: at(high), y1: 8, y2: 8 }),
                svg('circle', { fill: color(1), cx: at(r.delta), cy: 8, r: 4 }),
              ),
              ` ${range(r.bounds, r.metric_units, true)}`,
            ],
            beyond ? 'Beyond uncertainty' : 'Within noise',
          ],
          !beyond,
        );
      }),
    ),
  ];
}

function dispersionPlot(result, size) {
  const { shots_m: shots, summary } = result;
  const [right, forward] = summary.mean_m;
  const reach = Math.max(1, ...shots.map(([x, y]) => Math.max(Math.abs(x), Math.abs(y - forward)))) * 1.15;
  const small = size < 200;
  const edge = small ? 6 : 40;
  const x = (v) => edge + ((v + reach) / (2 * reach)) * (size - edge - 6);
  const y = (v) => size - edge - ((v - forward + reach) / (2 * reach)) * (size - edge - 6);
  const grid = small
    ? []
    : ticks(-reach, reach, 4).flatMap((t) => [
        svg('line', { class: 'sp-grid', x1: x(t), x2: x(t), y1: 6, y2: size - edge }),
        svg('text', { x: x(t), y: size - edge + 16, 'text-anchor': 'middle' }, tickText(t)),
      ]);
  const carry = small
    ? []
    : ticks(forward - reach, forward + reach, 4).flatMap((t) => [
        svg('line', { class: 'sp-grid', x1: edge, x2: size - 6, y1: y(t), y2: y(t) }),
        svg('text', { x: edge - 6, y: y(t) + 4, 'text-anchor': 'end' }, tickText(t)),
      ]);
  return svg(
    'svg',
    {
      class: small ? 'sp-dispersion sp-thumbnail' : 'sp-dispersion',
      viewBox: `0 0 ${size} ${size}`,
      role: 'img',
      'aria-label': `${summary.count} simulated landing points, mean ${quantity(right, 'm', true)} right and ${quantity(forward, 'm')} forward`,
    },
    grid,
    carry,
    svg('line', { class: 'sp-axis', x1: x(0), x2: x(0), y1: 6, y2: size - edge }),
    shots.map(([a, b]) =>
      svg(
        'circle',
        { class: 'sp-dot', cx: x(a), cy: y(b), r: small ? 3 : 5 },
        svg('title', null, `${quantity(a, 'm', true)} right, ${quantity(b, 'm')} forward`),
      ),
    ),
  );
}

function dispersionView(result) {
  const { count, mean_m: mean, sd_m: sd } = result.summary;
  return [
    el('p', null, badge('source', '△', 'Simulated'), ` ${result.label}`),
    el(
      'div',
      { class: 'sp-grid-2' },
      card(
        'Landing Points',
        dispersionPlot(result, 420),
        el('p', { class: 'sp-axis-name' }, 'Right of the Target Line (m), Forward (m)'),
      ),
      table(`Spread of ${count} Simulated Shots`, ['Direction', 'Mean', 'Standard Deviation'], [
        row(['Right of Target Line', quantity(mean[0], 'm', true), quantity(sd[0], 'm')]),
        row(['Forward', quantity(mean[1], 'm'), quantity(sd[1], 'm')]),
      ]),
    ),
  ];
}

const WHAT_IF = {
  dispersion: {
    title: 'Ball-Flight Dispersion',
    draw: dispersionView,
    missing: 'Not available: no simulated ball-flight dispersion was supplied.',
  },
  sensitivity: {
    title: 'Grip and Stance Sensitivity',
    draw: sensitivityView,
    missing: 'Not available: no simulated grip and stance sensitivity was supplied.',
  },
};

function gripTab({ page, entry }) {
  const result = page.what_if.sensitivity;
  if (!result) return note(WHAT_IF.sensitivity.missing);
  if (result.report !== entry.id) return note('Not available: the sensitivity study is for another swing.');
  return sensitivityView(result);
}

const TABS = {
  'Kinematic Sequence': sequenceTab,
  'Convention Lab': conventionTab,
  Wrists: wristTab,
  'X-Factor Stretch': xFactorTab,
  Shaft: shaftTab,
  'Forces and Torques': loadsTab,
  'Swing Plane': planeTab,
  'Grip and Stance': gripTab,
  'All Metrics': ({ report }) => metricTable('All Metrics', metricsOf(report)),
};

function tabs(context) {
  const names = Object.keys(TABS);
  const id = `sp-${context.entry.id}`;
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
  const redraw = context.scope.region(panel);
  function open(index) {
    buttons.forEach((button, i) => {
      button.setAttribute('aria-selected', String(i === index));
      button.tabIndex = i === index ? 0 : -1;
    });
    panel.setAttribute('aria-labelledby', buttons[index].id);
    redraw((scope) => TABS[names[index]]({ ...context, scope }));
  }
  list.append(...buttons);
  open(0);
  return el('section', { class: 'sp-card' }, el('h3', null, 'Biomechanics'), list, panel);
}

// ---------------------------------------------------------------- Views

function thumbnail(page, entry) {
  const result = page.what_if.dispersion;
  if (!result || result.report !== entry.id) {
    return card('Dispersion', note('No simulated dispersion for this swing.'));
  }
  return card(
    'Dispersion',
    dispersionPlot(result, 150),
    note(badge('source', '△', 'Simulated'), ` ${result.summary.count} shots`),
  );
}

/** Time range from Impact that the curves, or else the events, cover. */
function rangeOf(report) {
  const samples = (report.curves ?? report.playback)?.elapsed_ms;
  const impact = impactOf(report);
  if (samples) return [samples[0] - impact, samples.at(-1) - impact];
  const events = eventsOf(report);
  return [events[0][1], events.at(-1)[1]];
}

function swingView(page, entry, scope) {
  const { report } = entry;
  const clock = createClock(scope, ...rangeOf(report));
  const events = eventsOf(report);
  const context = { page, entry, report, clock, events, scope };
  return [
    el('div', { class: 'sp-row' }, orderBadge(report.sequence_order), badge('source', null, `${words(report.manifest.handedness)}-Handed`)),
    kpiStrip(report),
    el(
      'div',
      { class: entry.video ? 'sp-stage' : 'sp-stage sp-no-video' },
      poseViewer(scope, entry, clock, impactOf(report)),
      videoViewer(scope, entry, clock),
      thumbnail(page, entry),
    ),
    transport(scope, clock, events),
    tabs(context),
  ];
}

const VERDICT = {
  aligned: 'Aligned at Impact',
  exceeds_uncertainty: 'Beyond uncertainty',
  within_uncertainty: 'Within noise',
};

function eventTable({ events }) {
  return table(
    'Event Times From Impact, Comparison Minus Baseline',
    ['Event', 'Baseline', 'Comparison', 'Difference', 'Limits', 'Reading'],
    events.map((e) =>
      row(
        [
          e.name,
          quantity(e.baseline_ms, 'ms', true),
          quantity(e.comparison_ms, 'ms', true),
          quantity(e.delta_ms, 'ms', true),
          range(e.bounds_ms, 'ms', true),
          VERDICT[e.status],
        ],
        e.status === 'within_uncertainty',
      ),
    ),
  );
}

function differenceTable({ metrics }) {
  const body = el('div');
  const clear = (m) => m.status === 'exceeds_uncertainty';
  // Clear differences first; otherwise the manifest's own order.
  const ordered = [...metrics].sort((a, b) => clear(b) - clear(a));
  const draw = (only) =>
    body.replaceChildren(
      table(
        'Metrics, Comparison Minus Baseline',
        ['Metric', 'Baseline', 'Comparison', 'Difference', 'Limits', 'Reading'],
        ordered
          .filter((m) => !only || clear(m))
          .map((m) => {
            const { units } = m;
            if (m.status === 'unavailable') {
              return el(
                'tr',
                { class: 'sp-muted' },
                el('th', { scope: 'row' }, nameOf(m.name)),
                el('td', { colspan: 5 }, `Not available: ${m.reason}`),
              );
            }
            const percent = isNumber(m.percent) ? ` (${format(m.percent, '%', true)}%)` : '';
            const line = row(
              [
                nameOf(m.name),
                quantity(m.baseline, units),
                quantity(m.comparison, units),
                quantity(m.delta, units, true) + percent,
                range(m.bounds, units, true),
                VERDICT[m.status],
              ],
              m.status === 'within_uncertainty',
            );
            if (m.status === 'within_uncertainty') line.title = 'Within the combined uncertainty of both reports';
            return line;
          }),
      ),
    );
  draw(false);
  const filter = el('input', { type: 'checkbox', onchange: (event) => draw(event.target.checked) });
  return card('Metric Differences', el('label', null, filter, ' Only Differences Beyond Uncertainty'), body);
}

function comparisonView(page, comparison, scope) {
  const { result } = comparison;
  const sides = ['baseline', 'comparison'];
  const entries = sides.map((side) => page.reports.find((r) => r.id === comparison[side]));
  const parts = [
    el('p', null, el('strong', null, 'Comparison minus baseline. '), `${result.comparison.label} minus ${result.baseline.label}.`),
    result.notes.map((text) => note(text)),
  ];
  if (result.sequence_order) {
    parts.push(
      el(
        'div',
        { class: 'sp-grid-2' },
        sides.map((side) =>
          card(
            `${words(side)}: ${result[side].label}`,
            el('p', null, orderBadge(result.sequence_order[side])),
            orderList(result.sequence_order[side]),
          ),
        ),
      ),
    );
  }
  // An averaged reference has event values only, so there is nothing to play back.
  if (result.pairing !== 'averaged_reference') {
    const ranges = entries.map(({ report }) => rangeOf(report));
    const clock = createClock(scope, Math.max(ranges[0][0], ranges[1][0]), Math.min(ranges[0][1], ranges[1][1]));
    const elapsed = el('p', { class: 'sp-note' });
    clock.follow(scope, ({ time }) => {
      const texts = entries.map(({ report }) => `${report.label} ${format(time + impactOf(report), 'ms')} ms`);
      elapsed.textContent = `Elapsed: ${texts.join(', ')}`;
    });
    parts.push(
      el('div', { class: 'sp-grid-2' }, entries.map((entry) => poseViewer(scope, entry, clock, impactOf(entry.report)))),
      entries.some((entry) => entry.video) &&
        el('div', { class: 'sp-grid-2' }, entries.map((entry) => videoViewer(scope, entry, clock))),
      transport(scope, clock, result.events.map((e) => [e.name, e.baseline_ms])),
      elapsed,
    );
    if (result.curves) parts.push(overlay(result, clock, scope));
  }
  parts.push(card('Event Timing', eventTable(result)), differenceTable(result));
  return parts;
}

/** Baseline solid, comparison dashed, shaded by the service's verdict per sample. */
function overlay(result, clock, scope) {
  const { series, from_impact_ms: times } = result.curves;
  const body = el('div');
  const redraw = scope.region(body);
  const show = (key) =>
    redraw((inner) => {
      const curve = series[key];
      return [
        lineChart({
          title: nameOf(key),
          units: curve.units,
          times,
          series: [
            { label: result.baseline.label, color: color(1), values: curve.baseline },
            { label: result.comparison.label, color: color(2), dash: '7 5', values: curve.comparison },
          ],
          gate: curve,
          events: result.events.map((e) => [e.name, e.baseline_ms]),
          clock,
          scope: inner,
          height: 300,
        }),
      ];
    });
  const keys = Object.keys(series);
  const first = keys.includes('sequence_fsp_normal_club') ? 'sequence_fsp_normal_club' : keys[0];
  show(first);
  const select = el(
    'select',
    { onchange: (event) => show(event.target.value) },
    keys.map((key) => el('option', { value: key, selected: key === first }, nameOf(key))),
  );
  return card(
    'Curves Aligned at Impact',
    el('label', null, 'Curve ', select),
    note('Solid is the baseline, dashed the comparison. Strong shading marks differences beyond the uncertainty of both; faint shading is within noise.'),
    body,
  );
}

const swingRoute = (entry) => `swing/${entry.id}`;
const compareRoute = (c) => `compare/${c.baseline}/${c.comparison}`;
const isSwing = (entry) => entry.report.kind === 'swing';

function hubView(page, link) {
  const labels = Object.fromEntries(page.reports.map((r) => [r.id, r.report.label]));
  const references = page.reports.filter((r) => !isSwing(r)).map((r) => r.report);
  return [
    el('h2', null, 'Swing Cards'),
    el(
      'div',
      { class: 'sp-tiles' },
      page.reports.filter(isSwing).map((entry) =>
        link(swingRoute(entry), 'sp-card sp-tile', [
          el('h3', null, entry.report.label),
          orderBadge(entry.report.sequence_order),
          kpiStrip(entry.report, 3),
        ]),
      ),
    ),
    el('h2', null, 'Comparisons'),
    page.comparisons.length === 0 && note('This portfolio compares no swings.'),
    el(
      'div',
      { class: 'sp-tiles' },
      page.comparisons.map((c) => {
        const beyond = c.result.metrics.filter((m) => m.status === 'exceeds_uncertainty').length;
        const compared = c.result.metrics.filter((m) => m.status !== 'unavailable').length;
        return link(compareRoute(c), 'sp-card sp-tile', [
          el('h3', null, `${labels[c.comparison]} minus ${labels[c.baseline]}`),
          el('p', null, words(c.result.pairing)),
          note(`${beyond} of ${compared} compared metrics differ beyond uncertainty.`),
        ]);
      }),
    ),
    references.map((r) => note(`Averaged reference: ${r.label}, ${r.sample_count} swings, event values only.`)),
    el('h2', null, 'What-If Lab'),
    el(
      'div',
      { class: 'sp-tiles' },
      Object.entries(WHAT_IF).map(([id, { title, missing }]) => {
        const result = page.what_if[id];
        return link(`what-if/${id}`, 'sp-card sp-tile', [
          el('h3', null, title),
          el('p', null, badge('source', '△', 'Simulated')),
          note(result ? `${result.label}, from ${labels[result.report]}.` : missing),
        ]);
      }),
    ),
  ];
}

/**
 * Draw `page` into `root`. With `links`, views live in the address, so a view can be
 * bookmarked; without it, the host keeps its own address. `dark` fixes the colors;
 * left out, they follow the system setting.
 *
 * Returns a function that stops playback and removes everything it added.
 */
export function mountPortfolio(root, page, { links = false, dark } = {}) {
  let scope = createScope();
  let route = '';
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
  const views = {
    '': [page.title, () => hubView(page, link)],
    ...Object.fromEntries(
      page.reports.filter(isSwing).map((e) => [swingRoute(e), [e.report.label, (v) => swingView(page, e, v)]]),
    ),
    ...Object.fromEntries(
      page.comparisons.map((c) => [
        compareRoute(c),
        [`${c.result.comparison.label} minus ${c.result.baseline.label}`, (v) => comparisonView(page, c, v)],
      ]),
    ),
    ...Object.fromEntries(
      Object.entries(WHAT_IF).map(([id, { title, draw, missing }]) => [
        `what-if/${id}`,
        [title, () => (page.what_if[id] ? draw(page.what_if[id]) : note(missing))],
      ]),
    ),
  };

  function show(next, focus) {
    route = next;
    const known = route in views;
    const [title, draw] = views[known ? route : ''];
    scope.stop();
    scope = createScope();
    main.replaceChildren(
      ...flat([
        known && route !== '' && link('', 'sp-back', ['← Portfolio']),
        el('h1', null, title),
        draw(scope),
      ]),
    );
    scope.show();
    if (focus) {
      main.focus({ preventScroll: true });
      root.scrollIntoView?.({ block: 'start' });
    }
  }

  const current = () => (links ? decodeURIComponent(location.hash.slice(1)) : '');
  const onHash = () => show(current(), true);
  const system = dark === undefined ? window.matchMedia?.('(prefers-color-scheme: dark)') : null;
  const host = el('div', { class: 'sp' }, main);
  const paint = () => {
    host.dataset.scheme = (dark ?? system?.matches) ? 'dark' : 'light';
    show(route, false); // The 3D view reads its colors when drawn.
  };
  root.replaceChildren(host);
  if (links) {
    document.title = page.title;
    window.addEventListener('hashchange', onHash);
  }
  route = current();
  paint();
  system?.addEventListener('change', paint);
  return () => {
    scope.stop();
    window.removeEventListener('hashchange', onHash);
    system?.removeEventListener('change', paint);
    root.replaceChildren();
  };
}
