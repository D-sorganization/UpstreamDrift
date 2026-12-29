/**
 * Draws a swing portfolio page (#17826).
 *
 * `portfolio.py` inlines this file and `portfolio_parts.mjs` into the offline page.
 * Every number, verdict and explanation comes from the page data built by
 * `build_portfolio`; nothing here decides what counts as a difference.
 */

import { badge, card, el, flat, isNumber, note, quantity, range, unitText, words } from './portfolio_parts.mjs';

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

// ---------------------------------------------------------------- Report pieces

function sourceBadges(channel) {
  const icon = { measured: '●', fitted: '◆', simulated: '△' }[channel.provenance];
  return [
    badge('source', icon, words(channel.provenance)),
    isNumber(channel.residual) &&
      badge('source', 'ε', `Residual ${channel.residual.toPrecision(2)} ${unitText(channel.units)}`),
  ];
}

function orderBadge(order) {
  if (!order) return badge('source', '–', 'Peak Order Not Reported', 'The report was saved without a peak order.');
  const [icon, text, title] = ORDER[order.check];
  return badge(`order-${order.check}`, icon, `Peak Order: ${text}`, title);
}

/** The key numbers with their limits and source, or the reason one is missing. */
function kpiStrip({ manifest }) {
  const metrics = { ...manifest.metrics, shaft_lead_lag: manifest.shaft.lead_lag };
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

// ---------------------------------------------------------------- Page

const isSwing = (entry) => entry.report.kind === 'swing';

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

function hubView(page) {
  const references = page.reports.filter((entry) => !isSwing(entry)).map((entry) => entry.report);
  return [
    el('h2', null, 'Swing Cards'),
    page.reports
      .filter(isSwing)
      .map(({ report }) => card(report.label, orderBadge(report.sequence_order), kpiStrip(report))),
    page.comparisons.length > 0 && [
      el('h2', null, 'Comparisons'),
      el('div', { class: 'sp-tiles' }, page.comparisons.map(comparisonCard)),
    ],
    references.map((r) => note(`Averaged reference: ${r.label}, ${r.sample_count} swings, event values only.`)),
  ];
}

/** Draw `page` into `root`. */
export function mountPortfolio(root, page) {
  document.title = page.title;
  root.replaceChildren(
    el('div', { class: 'sp' }, el('main', null, flat([el('h1', null, page.title), hubView(page)]))),
  );
}
