import { reading } from '../referenceGroup/distribution';
import { title } from '../traceSamples';
import { signed, type Study } from './paired';
import { bounds, type Check } from './sensitivity';
import { handoutStyle } from './handoutStyle';

export type Options = { data: Check; selected: number; all: boolean; cue: string };
export const maxCueLength = 180;
const handoutTitle = 'Swing Session';

function add<K extends keyof HTMLElementTagNameMap>(parent: HTMLElement, tag: K, text = '') {
  const node = parent.ownerDocument.createElement(tag);
  node.textContent = text;
  parent.append(node);
  return node;
}

function prepare() {
  const doc = document.implementation.createHTMLDocument(handoutTitle);
  doc.documentElement.lang = 'en';
  add(doc.head, 'meta').setAttribute('charset', 'utf-8');
  const policy = add(doc.head, 'meta');
  policy.httpEquiv = 'Content-Security-Policy';
  policy.content =
    "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'";
  const view = add(doc.head, 'meta');
  view.name = 'viewport';
  view.content = 'width=device-width, initial-scale=1';
  add(doc.head, 'style', handoutStyle);
  return doc;
}

function header(parent: HTMLElement, { data, cue, all, selected }: Options) {
  const { study, unit, label, from, to } = data;
  const bar = add(parent, 'header');
  add(bar, 'small', 'UpstreamDrift · ' + handoutTitle);
  add(bar, 'h1', title(from) + ' → ' + title(to));
  add(bar, 'p', label + ' · ' + (all ? 'All Swings' : 'Focus on Swing ' + (selected + 1)));
  if (cue.trim()) {
    const note = add(bar, 'aside');
    add(note, 'h2', 'Coach Cue');
    add(note, 'p', cue.trim());
  }
  const facts = add(bar, 'section');
  const summary = study.summary;
  if (summary) {
    add(add(facts, 'p', 'Session Median'), 'strong', signed(summary.median, unit));
    add(
      add(facts, 'p', 'Middle Half'),
      'strong',
      signed(summary.low, unit) + ' to ' + signed(summary.high, unit),
    );
  } else add(facts, 'p', 'Three complete swings are required for a session median.');
  add(facts, 'p', study.count + ' of ' + study.rows.length + ' Complete Swings');
  add(
    bar,
    'p',
    'Change is end minus start. Session statistics include all complete trials and exclude the example.',
  );
}

type Range = Check['example'];
function plot(parent: HTMLElement, row: Range, scale: ReturnType<typeof bounds>, ref: boolean) {
  if (!scale || row.low === null || row.high === null || row.nominal === null) return;
  const { x } = scale;
  const lo = x(row.low),
    hi = x(row.high),
    value = x(row.nominal);
  const svg = parent.ownerDocument.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 300 20');
  svg.setAttribute('preserveAspectRatio', 'none');
  svg.setAttribute('aria-hidden', 'true');
  const path = (d: string, stroke: string, width: number) => {
    const p = parent.ownerDocument.createElementNS(svg.namespaceURI, 'path');
    p.setAttribute('d', d);
    p.setAttribute('fill', 'none');
    p.setAttribute('stroke', stroke);
    p.setAttribute('stroke-width', String(width));
    svg.append(p);
    return p;
  };
  const ink = ref ? '#895312' : '#106762';
  path('M8 10H292', '#90a6ae', 1);
  if (row.reason) path(`M${lo} 10H${hi}`, ink, 3).setAttribute('stroke-dasharray', '3 2');
  else path(`M${lo} 10H${hi}`, ink, 3);
  path(`M${lo} 4v12M${hi} 4v12`, ink, 1.5);
  path(`M${value} 2l4 8-4 8-4-8Z`, ink, 1).setAttribute('fill', ink);
  parent.append(svg);
}

function draw(
  parent: HTMLElement,
  data: Check,
  index: number | null,
  scale: ReturnType<typeof bounds>,
  focus: boolean,
) {
  const { unit, study, total } = data;
  const row = index === null ? data.example : data.rows[index];
  const pair: Study['example'] = index === null ? study.example : study.rows[index];
  const card = add(parent, 'article');
  if (index === null) card.className = 'reference';
  else if (focus) card.className = 'focus';
  const heading = add(card, 'div');
  add(
    heading,
    'h2',
    index === null
      ? 'Reference'
      : `Swing ${index + 1} · ${data.rows[index].label}${focus ? ' · Focus' : ''}`,
  );
  if (pair.change !== null) {
    add(heading, 'strong', signed(pair.change, unit));
    add(
      card,
      'p',
      reading(pair.start, unit) +
        ' → ' +
        reading(pair.end, unit) +
        ' · ' +
        reading(pair.duration, 'ms') +
        ' · Sample Indices ' +
        pair.first +
        ' → ' +
        pair.last,
    );
    plot(card, row, scale, index === null);
  }
  const range =
    row.low === null || row.high === null
      ? ''
      : signed(row.low, unit) + ' to ' + signed(row.high, unit) + ' · ';
  add(
    card,
    'p',
    range + row.valid + '/' + total + ' Timing Pairs' + (row.reason ? ' · ' + row.reason : ''),
  );
}

/** Build a fresh document from summary fields alone. No labels are parsed as markup. */
export function sessionHandout(options: Options) {
  const { data, selected, all, cue } = options;
  if (
    !Number.isInteger(selected) ||
    selected < 0 ||
    selected >= data.rows.length ||
    cue.length > maxCueLength
  )
    throw new RangeError('Check the swing selection and coach cue length');
  const doc = prepare();
  header(doc.body, options);
  const scale = bounds(data);
  const shift = data.radius;
  add(doc.body, 'h2', `Shift Each Event by up to ${shift} ${shift === 1 ? 'Sample' : 'Samples'}`);
  if (scale)
    add(
      doc.body,
      'p',
      'Shared Scale ' +
        signed(scale.min, data.unit) +
        ' to ' +
        signed(scale.max, data.unit) +
        '. Diamonds mark recorded changes. Bars show timing ranges.',
    );
  draw(doc.body, data, null, scale, false);
  data.rows.forEach((_, i) => {
    if (all || i === selected) draw(doc.body, data, i, scale, i === selected);
  });
  add(
    doc.body,
    'footer',
    'Above and below require complete ranges separated at the displayed precision. ' +
      'Dashed bars indicate partial coverage. Shifts carry no probability. Sample indices start at zero. ' +
      'One example cannot define a performance target.',
  );
  return '<!doctype html>\n' + doc.documentElement.outerHTML;
}
