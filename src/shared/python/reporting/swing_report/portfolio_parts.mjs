/**
 * Text and plot helpers for `portfolio.mjs` (#17826). Browser code only.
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

/** Use adjacent samples on the reported clock. A missing endpoint breaks the line. */
function reading(times, values, time) {
  let lo = 0;
  let hi = times.length - 1;
  while (hi - lo > 1) {
    const mid = Math.floor((lo + hi) / 2);
    if (times[mid] <= time) lo = mid;
    else hi = mid;
  }
  const a = values[lo];
  const b = values[hi];
  if (time === times[lo]) return a;
  if (time === times[hi]) return b;
  if (!isNumber(a) || !isNumber(b)) return null;
  const f = (time - times[lo]) / (times[hi] - times[lo]);
  return (1 - f) * a + f * b;
}

export function vector(tag, attrs) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
  return node;
}

/** One elapsed-time cursor per swing, including when the convention changes. */
export function timeline({ curves, manifest, playback }, renderPose) {
  const times = curves?.elapsed_ms;
  if (!Array.isArray(times) || times.length < 2 || times[0] < 0 || !times.every((t, i) => isNumber(t) && (!i || t > times[i - 1]))) {
    return null;
  }
  if (!isNumber(manifest.clock.impact_offset_ms)) return null;
  const start = times[0];
  const end = times.at(-1);
  const impact = -manifest.clock.impact_offset_ms;
  const inside = (t) => isNumber(t) && t >= start && t <= end;
  const percent = (t) => 100 * ((t - start) / (end - start));
  const readouts = [];
  let current = inside(impact) ? impact : start;
  const display = el('output');
  const projection = el('div', { class: 'sp-projection' });
  const slider = el('input', {
    type: 'range', min: start, max: end, step: 'any', 'aria-label': 'Swing Time',
    oninput: (event) => seek(event.currentTarget.valueAsNumber),
  });
  const events = ['Address', 'Top', 'P6', 'Impact'];
  const jumps = events.map((name) => {
    const t = manifest.events[name]?.elapsed_ms;
    return el('button', {
      type: 'button', disabled: !inside(t), title: inside(t) ? null : 'Event outside the recorded curves or unavailable',
      onclick: () => seek(t),
    }, name);
  });
  function seek(t) {
    if (!inside(t)) return;
    current = t;
    projection.replaceChildren(...flat([renderPose(playback, t)]));
    slider.value = String(t);
    display.textContent = quantity(t - impact, 'ms') + ' from impact';
    slider.setAttribute('aria-valuetext', display.textContent);
    jumps.forEach((button, index) => {
      button.setAttribute('aria-pressed', String(manifest.events[events[index]]?.elapsed_ms === t));
    });
    readouts.forEach((update) => update(t));
  }
  seek(current);
  const controls = el('div', { class: 'sp-time' },
    el('div', { class: 'sp-choice' }, jumps), display, slider,
    note('Select a point or move the slider. Uncheck a line to see behind it. The dashed line marks impact. Values interpolate between samples and stop at gaps.'),
    projection,
  );

  function plot(title, units, channels) {
    let high = 0;
    let low = 0;
    const lines = channels.map(([key, label]) => {
      const curve = curves.series[key];
      const values = curve?.units === units ? curve.values : null;
      if (!Array.isArray(values) || values.length !== times.length || !values.some(isNumber)) return { label };
      for (const y of values) {
        if (!isNumber(y)) continue;
        high = Math.max(high, y);
        low = Math.min(low, y);
      }
      return { key, label, values };
    });
    if (!lines.some(({ values }) => values)) return note(`${title} unavailable in ${units}.`);
    // Normalize first to avoid overflow for opposite finite extremes.
    const scale = Math.max(Math.abs(low), Math.abs(high)) || 1;
    if (high === low) high = scale;
    const y = (v) => 96 - 92 * (v / scale - low / scale) / (high / scale - low / scale);
    const svg = vector('svg', {
      viewBox: '0 0 100 100', preserveAspectRatio: 'none', role: 'img', 'aria-label': `${title} (${units})`,
    });
    const frame = el('div', { class: 'sp-plot', onclick: (event) => {
      const { left, width } = svg.getBoundingClientRect();
      if (width > 0) seek(start + ((event.clientX - left) / width) * (end - start));
    } }, svg);
    for (const v of [4, 50, 96, y(0)]) {
      svg.append(vector('line', { x1: 0, x2: 100, y1: v, y2: v, class: 'sp-guide' }));
    }
    if (inside(impact)) svg.append(vector('line', {
      x1: percent(impact), x2: percent(impact), y1: 0, y2: 100, class: 'sp-impact',
    }));
    const cursor = vector('line', { y1: 0, y2: 100, class: 'sp-cursor' });
    const legend = el('div', { class: 'sp-legend' });
    const updates = [];
    lines.forEach(({ key, label, values }, index) => {
      if (!values) {
        legend.append(note(`${label} unavailable`));
        return;
      }
      const css = `sp-line-${index}`;
      const text = el('b');
      const dot = el('span', { class: 'sp-dot ' + css });
      let connected = false;
      const path = [];
      for (let i = 0; i < values.length; i++) {
        const valid = isNumber(values[i]);
        if (valid) {
          path.push(connected ? 'L' : 'M', percent(times[i]), y(values[i]));
          if (!connected) path.push('l0 0');
        }
        connected = valid;
      }
      const trace = vector('path', { class: css, 'data-curve': key, d: path.join(' ') });
      const visible = el('input', {
        type: 'checkbox', checked: true, 'aria-label': `Show ${label} in ${title}`,
        onchange: () => {
          trace.style.display = visible.checked ? '' : 'none';
          dot.style.display = visible.checked ? '' : 'none';
        },
      });
      legend.append(el('label', { class: css }, visible, label, text));
      svg.append(trace);
      frame.append(dot);
      updates.push((time) => {
        const value = reading(times, values, time);
        dot.hidden = !isNumber(value);
        text.textContent = dot.hidden ? 'Gap' : quantity(value, units);
        if (!dot.hidden) {
          dot.style.left = percent(time) + '%';
          dot.style.top = y(value) + '%';
        }
      });
    });
    svg.append(cursor);
    const update = (time) => {
      cursor.setAttribute('x1', percent(time));
      cursor.setAttribute('x2', percent(time));
      updates.forEach((draw) => draw(time));
    };
    controls.hidden = false;
    readouts.push(update);
    update(current);
    const axis = (...labels) => el('div', { class: 'sp-axis' }, labels.map((s) => el('span', null, s)));
    return el('figure', { class: 'sp-chart' },
      el('figcaption', null, title, el('span', null, units)),
      el('div', { class: 'sp-graph' },
        axis(format(high, units), format(low, units)), frame,
        axis(quantity(start - impact, 'ms'), 'From Impact', quantity(end - impact, 'ms')),
      ),
      legend,
    );
  }
  function clear() {
    readouts.length = 0;
    controls.hidden = true;
  }
  return { controls, plot, clear };
}
