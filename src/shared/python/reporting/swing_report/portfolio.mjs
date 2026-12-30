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
  words,
} from './portfolio_parts.mjs';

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

function comparisonCard({ result }) {
  const count = (test) => result.metrics.filter(test).length;
  const beyond = count((m) => m.status === 'exceeds_uncertainty');
  const compared = count((m) => m.status !== 'unavailable');
  return card(
    `${result.comparison.label} minus ${result.baseline.label}`,
    el('p', null, words(result.pairing)),
    note(`${beyond} of ${compared} compared metrics differ beyond uncertainty.`),
  );
}

function hubView(page, link) {
  const references = page.reports.filter((entry) => !isSwing(entry)).map((entry) => entry.report);
  return [
    el('h2', null, 'Swing Cards'),
    page.reports.filter(isSwing).map((entry) =>
      link(swingRoute(entry), 'sp-card sp-tile', [
        el('h3', null, entry.report.label),
        orderBadge(entry.report.sequence_order),
        kpiStrip(entry.report),
      ]),
    ),
    page.comparisons.length > 0 && [
      el('h2', null, 'Comparisons'),
      el('div', { class: 'sp-tiles' }, page.comparisons.map(comparisonCard)),
    ],
    references.map((r) => note(`Averaged reference: ${r.label}, ${r.sample_count} swings, event values only.`)),
  ];
}

const swingView = (page, { id, report }) => [
  el('p', null, orderBadge(report.sequence_order), badge('source', null, `${words(report.manifest.handedness)}-Handed`)),
  card('Key Numbers', kpiStrip(report)),
  tabs({ page, id, report, time: timeline(report) }),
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

  function show(route, focus) {
    const entry = swings.get(route);
    main.replaceChildren(
      ...flat([
        entry && link('', 'sp-back', ['← Portfolio']),
        el('h1', null, entry ? entry.report.label : page.title),
        entry ? swingView(page, entry) : hubView(page, link),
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
