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
    if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? '' : String(value));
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
export function range(bounds, units, showUnits = false) {
  if (!Array.isArray(bounds) || bounds.length !== 2) return '—';
  const [low, high] = bounds;
  if (!isNumber(low) || !isNumber(high) || low > high) return '—';
  let digits = units === 'ratio' ? 2 : 1;
  while (digits < 4 && high - low > 0 && high - low < 2 * 10 ** -digits) digits++;
  const text = `${format(low, units, digits)} to ${format(high, units, digits)}`;
  return showUnits ? `${text} ${unitText(units)}` : text;
}
export const quantity = (value, units) =>
  isNumber(value) ? `${format(value, units)} ${unitText(units)}` : '—';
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

export function table(caption, head, rows) {
  return el(
    'div',
    { class: 'sp-scroll', tabindex: '0', role: 'region', 'aria-label': caption },
    el(
      'table',
      null,
      el('caption', null, caption),
      el('thead', null, el('tr', null, head.map((text) => el('th', { scope: 'col' }, text)))),
      el('tbody', null, rows),
    ),
  );
}

export const row = ([first, ...rest]) =>
  el('tr', null, el('th', { scope: 'row' }, first), rest.map((cell) => el('td', null, cell)));

/** Buttons of which exactly one is pressed. */
export function choice(label, options, selected, pick) {
  const group = el('div', { class: 'sp-choice', role: 'group', 'aria-label': label });
  for (const [value, text] of options) {
    group.append(
      el(
        'button',
        {
          type: 'button',
          'aria-pressed': String(value === selected),
          onclick: (event) => {
            for (const other of group.children) {
              other.setAttribute('aria-pressed', String(other === event.currentTarget));
            }
            pick(value);
          },
        },
        text,
      ),
    );
  }
  return group;
}
