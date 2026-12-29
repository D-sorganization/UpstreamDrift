/**
 * Text helpers for `portfolio.mjs` (#17826). Browser code only.
 * Labels are untrusted, so text is only ever set as text.
 */

export const flat = (children) =>
  children.flat(9).filter((c) => c !== null && c !== undefined && c !== false);

export function el(tag, props, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props ?? {})) {
    if (value === null || value === undefined || value === false) continue;
    node.setAttribute(key, value === true ? '' : String(value));
  }
  node.append(...flat(children));
  return node;
}

export const isNumber = (value) => typeof value === 'number' && Number.isFinite(value);

export function format(value, units, digits = units === 'ratio' ? 2 : 1) {
  if (!isNumber(value)) return '—';
  const text = Math.abs(value).toFixed(digits);
  if (Number(text) === 0) return text;
  return (value < 0 ? '−' : '') + text;
}
export const unitText = (units) => (units === 'ratio' ? '×' : units);
/** A range, with enough digits that its two ends read differently. */
export function range([low, high], units) {
  let digits = units === 'ratio' ? 2 : 1;
  while (digits < 4 && high - low > 0 && high - low < 2 * 10 ** -digits) digits++;
  return `${format(low, units, digits)} to ${format(high, units, digits)}`;
}
export const quantity = (value, units) => `${format(value, units)} ${unitText(units)}`;
export const words = (name) => name.replace(/_/g, ' ').replace(/\b[a-z]/g, (c) => c.toUpperCase());

export const card = (title, ...children) => el('section', { class: 'sp-card' }, el('h3', null, title), ...children);
export const note = (...children) => el('p', { class: 'sp-note' }, ...children);

export function badge(kind, icon, text, title) {
  return el(
    'span',
    { class: `sp-badge sp-${kind}`, title },
    icon && [el('span', { 'aria-hidden': 'true' }, icon), ' '],
    text,
  );
}
