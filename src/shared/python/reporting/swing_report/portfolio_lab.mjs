/**
 * The What-If lab tiles and views (#17826). Browser code only.
 *
 * Every shot and outcome comes from the page data built by the lab service in
 * Python; this file only draws it. Lab outcomes are model estimates and are
 * labelled as such wherever they appear.
 */

import {
  badge,
  card,
  el,
  note,
  quantity,
  row,
  table,
  vector,
  words,
} from './portfolio_parts.mjs';

const labBadge = () =>
  badge('source', '△', 'Simulated', 'Simulated What-If lab: numbers come from the caller, not a capture.');

export const labRoute = (lab) => `lab/${lab.id}`;

function labTileLine(lab) {
  if (lab.kind === 'ball_flight_dispersion') {
    return note(
      `${lab.summary.count} simulated shots · Mean carry ${quantity(lab.summary.mean_carry_m, 'm')} · ` +
        `Mean lateral ${quantity(lab.summary.mean_lateral_m, 'm')}`,
    );
  }
  return note(
    `${lab.scenarios.length} simulated ${lab.scenarios.length === 1 ? 'scenario' : 'scenarios'} · ` +
      'Grip and stance outcomes are estimates.',
  );
}

export function labTiles(labs, link) {
  if (!labs?.length) return null;
  return [
    el('h2', null, 'What-If Labs'),
    el(
      'div',
      { class: 'sp-tiles' },
      labs.map((lab) =>
        link(labRoute(lab), 'sp-card sp-tile', [
          el('h3', null, lab.title),
          labBadge(),
          note(`Based on ${lab.based_on.label}`),
          labTileLine(lab),
          el('strong', { class: 'sp-back' }, 'Open Lab →'),
        ]),
      ),
    ),
  ];
}

function dispersionPlot(lab) {
  const { shots, summary } = lab;
  const { ellipse, mean_carry_m, mean_lateral_m } = summary;
  const reach = Math.max(ellipse.semi_major_m, ellipse.semi_minor_m, 0.01);
  const xs = shots.map((s) => s.lateral_m);
  const ys = shots.map((s) => s.carry_m);
  const lowX = Math.min(mean_lateral_m - reach, ...xs);
  const highX = Math.max(mean_lateral_m + reach, ...xs);
  const lowY = Math.min(mean_carry_m - reach, ...ys);
  const highY = Math.max(mean_carry_m + reach, ...ys);
  const spanX = highX - lowX || 1;
  const spanY = highY - lowY || 1;
  const allX = lowX - spanX * 0.08,
    allY = lowY - spanY * 0.08,
    widthX = spanX * 1.16,
    widthY = spanY * 1.16;
  const px = (lateral) => 10 + (280 * (lateral - allX)) / widthX;
  const py = (carry) => 290 - (280 * (carry - allY)) / widthY;
  const svg = vector('svg', {
    viewBox: '0 0 300 300',
    role: 'img',
    'aria-label': 'Ball-Flight Dispersion',
    class: 'sp-dispersion',
  });
  for (const v of [0.25, 0.5, 0.75]) {
    svg.append(
      vector('line', { x1: 10 + 280 * v, x2: 10 + 280 * v, y1: 10, y2: 290, class: 'sp-guide' }),
      vector('line', { x1: 10, x2: 290, y1: 10 + 280 * v, y2: 10 + 280 * v, class: 'sp-guide' }),
    );
  }
  const angle = (ellipse.angle_deg * Math.PI) / 180;
  const [cosA, sinA] = [Math.cos(angle), Math.sin(angle)];
  let d = '';
  for (let i = 0; i <= 48; i++) {
    const t = (i / 48) * 2 * Math.PI;
    const along = ellipse.semi_major_m * Math.cos(t);
    const across = ellipse.semi_minor_m * Math.sin(t);
    const carry = mean_carry_m + along * cosA - across * sinA;
    const lateral = mean_lateral_m + along * sinA + across * cosA;
    d += `${i ? 'L' : 'M'}${px(lateral).toFixed(1)} ${py(carry).toFixed(1)} `;
  }
  svg.append(
    vector('path', {
      d: `${d}Z`,
      fill: 'var(--sp-accent)',
      opacity: 0.15,
      stroke: 'var(--sp-accent)',
      'stroke-width': 1.5,
    }),
  );
  for (const shot of shots) {
    svg.append(
      vector('circle', {
        cx: px(shot.lateral_m),
        cy: py(shot.carry_m),
        r: 3,
        fill: 'currentColor',
      }),
    );
  }
  svg.append(
    vector('path', {
      d: `M${px(mean_lateral_m) - 7} ${py(mean_carry_m)} h14 M${px(mean_lateral_m)} ${py(mean_carry_m) - 7} v14`,
      stroke: 'var(--sp-warning)',
      'stroke-width': 2.5,
    }),
  );
  return [
    svg,
    note(
      `Lateral (m) → · Carry (m) ↑. Cross: mean shot. Shaded ellipse: ${(summary.coverage * 100).toFixed(0)}% of the simulated shots.`,
    ),
  ];
}

const fmt = (value, units) => quantity(value, units);

function dispersionView(lab) {
  const { summary } = lab;
  return [
    note(
      `Simulated shots based on ${lab.based_on.label}. The summary is computed from the shots below; nothing here is measured.`,
    ),
    card(
      'Dispersion',
      dispersionPlot(lab),
      table('Simulated Shot Summary', ['Statistic', 'Carry', 'Lateral'], [
        row([
          'Mean',
          fmt(summary.mean_carry_m, 'm'),
          fmt(summary.mean_lateral_m, 'm'),
        ]),
        row([
          'Standard deviation',
          fmt(summary.sd_carry_m, 'm'),
          fmt(summary.sd_lateral_m, 'm'),
        ]),
        row([
          '95% ellipse semi-axis',
          fmt(summary.ellipse.semi_major_m, 'm'),
          fmt(summary.ellipse.semi_minor_m, 'm'),
        ]),
      ]),
    ),
    card(
      'Simulated Shots',
      table(
        'Simulated Shots',
        ['Shot', 'Carry', 'Lateral'],
        lab.shots.map((shot, i) =>
          row([i + 1, fmt(shot.carry_m, 'm'), fmt(shot.lateral_m, 'm')]),
        ),
      ),
    ),
  ];
}

function gripView(lab) {
  return [
    note(
      `Simulated grip and stance changes based on ${lab.based_on.label}. ` +
        'Outcome values are model estimates, not measurements of this swing.',
    ),
    ...lab.scenarios.map((scenario) =>
      card(
        scenario.label,
        table(
          `Grip/Stance Scenario: ${scenario.label}`,
          ['Change', 'Value'],
          [
            row(['Grip change', fmt(scenario.grip_change_deg, 'deg')]),
            row(['Stance width', fmt(scenario.stance_width_m, 'm')]),
          ],
        ),
        table(
          `Estimated Outcomes: ${scenario.label}`,
          ['Outcome', 'Estimated Change', 'Basis'],
          scenario.outcomes.map((outcome) =>
            row([
              words(outcome.name),
              `${fmt(outcome.value, outcome.units)} (estimate)`,
              outcome.estimate ? 'Model estimate' : '—',
            ]),
          ),
        ),
      ),
    ),
  ];
}

export function labView(lab) {
  const head = [el('p', null, labBadge(), ` Based on ${lab.based_on.label}`)];
  const body =
    lab.kind === 'ball_flight_dispersion' ? dispersionView(lab) : gripView(lab);
  return [...head, ...body];
}
