/**
 * Text, charts and 3D playback for `portfolio.mjs` (#17826). Browser code only.
 * Labels are untrusted, so text is only ever set as text.
 */

const SVG = 'http://www.w3.org/2000/svg';
const VIEWS = { Orbit: [-0.6, 0.25], 'Along X': [0, 0], 'Along Y': [Math.PI / 2, 0], 'From Above': [0, Math.PI / 2] };
const SPEEDS = [0.1, 0.25, 0.5, 1];

// ---------------------------------------------------------------- DOM and Text

export const flat = (children) =>
  children.flat(9).filter((c) => c !== null && c !== undefined && c !== false);

export function fill(node, props, children) {
  for (const [key, value] of Object.entries(props ?? {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? '' : String(value));
  }
  node.append(...flat(children));
  return node;
}
export const el = (tag, props, ...children) => fill(document.createElement(tag), props, children);
export const svg = (tag, props, ...children) => fill(document.createElementNS(SVG, tag), props, children);

export const isNumber = (value) => typeof value === 'number' && Number.isFinite(value);

export function format(value, units = '', signed = false, digits = units === 'ratio' ? 2 : 1) {
  if (!isNumber(value)) return '—';
  const text = Math.abs(value).toFixed(digits);
  if (Number(text) === 0) return text;
  return (value < 0 ? '−' : signed ? '+' : '') + text;
}
export const unitText = (units) => (units === 'ratio' ? '×' : units);
/** A range, with enough digits that its two ends read differently. */
export function range([low, high], units, signed) {
  let digits = units === 'ratio' ? 2 : 1;
  while (digits < 4 && high - low > 0 && high - low < 2 * 10 ** -digits) digits++;
  return `${format(low, units, signed, digits)} to ${format(high, units, signed, digits)}`;
}
export const quantity = (value, units, signed) => `${format(value, units, signed)} ${unitText(units)}`;
export const words = (name) =>
  name.replace(/_/g, ' ').replace(/\b[a-z]/g, (c) => c.toUpperCase()).replace(/\bP6\b/i, 'P6');

export const card = (title, ...children) =>
  el('section', { class: 'sp-card' }, title && el('h3', null, title), ...children);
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

export function row(cells, muted) {
  const [first, ...rest] = cells;
  return el(
    'tr',
    { class: muted && 'sp-muted' },
    el('th', { scope: 'row' }, first),
    rest.map((cell) => el('td', null, cell)),
  );
}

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

// ---------------------------------------------------------------- Shared playhead

/** Index of the sample nearest to `time` in an increasing list. */
function nearest(times, time) {
  let low = 0;
  let high = times.length - 1;
  while (high - low > 1) {
    const middle = (low + high) >> 1;
    if (times[middle] <= time) low = middle;
    else high = middle;
  }
  return time - times[low] <= times[high] - time ? low : high;
}

/** The lifetime of one drawn part: what to start once it shows, and to undo after. */
export function createScope() {
  const stops = [];
  const waiting = [];
  let shown = false;
  const scope = {
    onStop: (undo) => stops.push(undo),
    whenShown: (start) => (shown ? start() : waiting.push(start)),
    show() {
      shown = true;
      for (const start of waiting.splice(0)) start();
    },
    stop() {
      for (const undo of stops.splice(0)) undo();
      waiting.length = 0;
    },
    /** Return a function that redraws `host` in a scope of its own. */
    region(host) {
      let inner = null;
      stops.push(() => inner?.stop());
      return (build) => {
        inner?.stop();
        inner = createScope();
        host.replaceChildren(...flat([build(inner)]));
        scope.whenShown(inner.show);
      };
    },
  };
  return scope;
}

/** One time from Impact that every plot, figure and video of a view follows. */
export function createClock(scope, start, end) {
  const followers = new Set();
  let request = 0;
  let last = 0;
  const clock = {
    start,
    end,
    time: Math.min(Math.max(0, start), end),
    speed: 0.25,
    playing: false,
    follow(inner, callback) {
      followers.add(callback);
      inner.onStop(() => followers.delete(callback));
      callback(clock);
    },
    seek(time) {
      clock.time = Math.min(Math.max(time, start), end);
      for (const callback of followers) callback(clock);
    },
    play() {
      if (clock.playing) return;
      if (clock.time >= end) clock.time = start;
      clock.playing = true;
      last = performance.now();
      request = requestAnimationFrame(tick);
      clock.seek(clock.time);
    },
    pause() {
      cancelAnimationFrame(request);
      clock.playing = false;
      clock.seek(clock.time);
    },
  };
  scope.onStop(() => cancelAnimationFrame(request));
  function tick(now) {
    const next = clock.time + (now - last) * clock.speed;
    last = now;
    if (next >= end) {
      clock.time = end;
      clock.pause();
      return;
    }
    clock.seek(next);
    request = requestAnimationFrame(tick);
  }
  return clock;
}

export function transport(scope, clock, events) {
  const play = el('button', {
    type: 'button',
    class: 'sp-primary',
    onclick: () => (clock.playing ? clock.pause() : clock.play()),
  });
  const slider = el('input', {
    type: 'range',
    min: clock.start,
    max: clock.end,
    step: 'any',
    'aria-label': 'Time From Impact',
    oninput: (event) => {
      if (clock.playing) clock.pause();
      clock.seek(Number(event.target.value));
    },
    onkeydown: (event) => {
      const step = { ArrowLeft: -4, ArrowDown: -4, ArrowRight: 4, ArrowUp: 4 }[event.key];
      if (!step) return;
      event.preventDefault();
      clock.seek(clock.time + step);
    },
  });
  const readout = el('output', { class: 'sp-readout', 'aria-live': 'off' });
  const jumps = events.map(([name, time]) =>
    el(
      'button',
      {
        type: 'button',
        onclick: () => {
          if (clock.playing) clock.pause();
          clock.seek(time);
        },
      },
      name,
    ),
  );
  clock.follow(scope, ({ time, playing }) => {
    play.textContent = playing ? 'Pause' : 'Play';
    slider.value = String(time);
    slider.setAttribute('aria-valuetext', `${format(time, 'ms', true)} ms from Impact`);
    readout.textContent = `${format(time, 'ms', true)} ms`;
    jumps.forEach((button, i) =>
      button.setAttribute('aria-pressed', String(Math.abs(events[i][1] - time) < 0.5)),
    );
  });
  return el(
    'div',
    { class: 'sp-transport' },
    play,
    choice(
      'Playback Speed',
      SPEEDS.map((speed) => [speed, `${speed}×`]),
      clock.speed,
      (speed) => {
        clock.speed = speed;
      },
    ),
    slider,
    readout,
    el('div', { class: 'sp-choice', role: 'group', 'aria-label': 'Jump to Event' }, jumps),
  );
}

// ---------------------------------------------------------------- Charts

export function ticks(low, high, count) {
  const rough = (high - low) / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].find((m) => m * power >= rough) * power;
  const found = [];
  for (let i = Math.ceil(low / step - 1e-9); i * step <= high + step * 1e-9; i++) found.push(i * step);
  return found;
}
export const tickText = (value) =>
  (value < 0 ? '−' : '') + Math.abs(value).toLocaleString('en-US', { maximumFractionDigits: 2 });

/** Call `draw(width)` once `host` is on the page, and whenever its width changes. */
function drawToWidth(host, draw, scope) {
  let width = 0;
  const update = () => {
    const next = Math.round(host.clientWidth) || 640;
    if (next !== width) draw((width = next));
  };
  scope.whenShown(() => {
    update();
    if (typeof ResizeObserver !== 'function') return;
    const observer = new ResizeObserver(update);
    observer.observe(host);
    scope.onStop(() => observer.disconnect());
  });
}

/** Runs of samples for which `keep(i)` is true. */
function runs(count, keep) {
  const found = [];
  let start = -1;
  for (let i = 0; i <= count; i++) {
    const inside = i < count && keep(i);
    if (inside && start < 0) start = i;
    if (!inside && start >= 0) {
      found.push([start, i - 1]);
      start = -1;
    }
  }
  return found;
}

/**
 * Lines over time from Impact, sharing the clock's playhead.
 *
 * `series`: {label, color, dash, values, limits}. `gate` shades between the first two
 * series: strongly where `exceeds` is true, faintly elsewhere.
 */
export function lineChart({ title, units, times, series, events, clock, gate, scope, height = 230 }) {
  const shown = series.filter((s) => s.values.some(isNumber));
  if (!shown.length) return card(title, note('No samples of this quantity were captured.'));
  const values = shown.flatMap((s) => s.values.filter(isNumber));
  let low = Math.min(0, ...values);
  let high = Math.max(0, ...values);
  if (high - low < 1e-9) high = low + 1;
  const pad = (high - low) * 0.05;
  if (low < 0) low -= pad;
  if (high > 0) high += pad;

  const host = el('div', { class: 'sp-plot' });
  const tip = el('div', { class: 'sp-tip', hidden: true });
  const readings = shown.map(() => el('strong'));
  const legend = el(
    'ul',
    { class: 'sp-legend' },
    shown.map((s, i) =>
      el('li', null, lineKey(s), ` ${s.label} `, readings[i], ` ${unitText(units)}`),
    ),
  );
  let place = () => {};
  const verdict = (i) => {
    if (!gate) return null;
    if (gate.exceeds[i] === null) return 'No difference at this sample';
    const limit = `limits ${range([-gate.limit[i], gate.limit[i]], units, true)} ${unitText(units)}`;
    return gate.exceeds[i] ? `Beyond uncertainty (${limit})` : `Within noise (${limit})`;
  };

  const draw = (width) => {
    const box = { left: 46, right: width - 10, top: 34, bottom: height - 24 };
    const span = clock.end - clock.start || 1;
    const x = (t) => box.left + ((t - clock.start) / span) * (box.right - box.left);
    const y = (v) => box.bottom - ((v - low) / (high - low)) * (box.bottom - box.top);
    const point = (i, v) => `${x(times[i]).toFixed(1)},${y(Math.min(Math.max(v, low), high)).toFixed(1)}`;
    const between = (from, to, upper, lower) => {
      const forward = [];
      const back = [];
      for (let i = from; i <= to; i++) {
        forward.push(point(i, upper(i)));
        back.unshift(point(i, lower(i)));
      }
      return `M${[...forward, ...back].join('L')}Z`;
    };
    const marks = [];
    for (const tick of ticks(low, high, 4)) {
      marks.push(
        svg('line', { class: tick === 0 ? 'sp-axis' : 'sp-grid', x1: box.left, x2: box.right, y1: y(tick), y2: y(tick) }),
        svg('text', { x: box.left - 6, y: y(tick) + 4, 'text-anchor': 'end' }, tickText(tick)),
      );
    }
    for (const tick of ticks(clock.start, clock.end, Math.max(3, Math.floor(width / 110)))) {
      marks.push(svg('text', { x: x(tick), y: height - 6, 'text-anchor': 'middle' }, tickText(tick)));
    }
    // Neighboring events take turns on two rows, so their names never touch.
    let previous = -Infinity;
    let raised = false;
    for (const [name, time] of events) {
      const at = x(time);
      raised = at - previous < 52 && !raised;
      previous = at;
      const edge = at > box.right - 24 ? 'end' : at < box.left + 24 ? 'start' : 'middle';
      marks.push(
        svg('line', { class: 'sp-event', x1: at, x2: at, y1: raised ? 14 : 27, y2: box.bottom }),
        svg('text', { x: at, y: raised ? 11 : 24, 'text-anchor': edge }, name),
      );
    }
    if (gate) {
      const [a, b] = series;
      const both = (i) => isNumber(a.values[i]) && isNumber(b.values[i]);
      for (const strong of [false, true]) {
        // Overlap by one sample so the shaded parts meet.
        const inside = (i) => both(i) && (gate.exceeds[i] === true) === strong;
        for (const [from, to] of runs(times.length, inside)) {
          const end = to + 1 < times.length && both(to + 1) ? to + 1 : to;
          marks.push(
            svg('path', {
              class: strong ? 'sp-gate-strong' : 'sp-gate-weak',
              d: between(from, end, (i) => a.values[i], (i) => b.values[i]),
            }),
          );
        }
      }
    }
    for (const s of shown) {
      for (const [from, to] of runs(times.length, (i) => isNumber(s.values[i]))) {
        if (s.limits) {
          marks.push(
            svg('path', {
              class: 'sp-band',
              fill: s.color,
              d: between(from, to, (i) => s.values[i] + (s.limits[i] ?? 0), (i) => s.values[i] - (s.limits[i] ?? 0)),
            }),
          );
        }
        const line = [];
        for (let i = from; i <= to; i++) line.push(point(i, s.values[i]));
        marks.push(
          svg('path', { class: 'sp-line', stroke: s.color, 'stroke-dasharray': s.dash, d: `M${line.join('L')}` }),
        );
      }
    }
    const head = svg('line', { class: 'sp-playhead', y1: box.top - 4, y2: box.bottom });
    const hover = svg('line', { class: 'sp-crosshair', y1: box.top, y2: box.bottom, hidden: true });
    const timeAt = (event) => {
      const bounds = event.currentTarget.getBoundingClientRect();
      const px = ((event.clientX - bounds.left) / (bounds.width || width)) * width;
      return clock.start + ((px - box.left) / (box.right - box.left)) * span;
    };
    const showTip = (event) => {
      const i = nearest(times, timeAt(event));
      const at = x(times[i]);
      hover.removeAttribute('hidden');
      hover.setAttribute('x1', at);
      hover.setAttribute('x2', at);
      tip.hidden = false;
      tip.replaceChildren(
        el('div', null, `${format(times[i], 'ms', true)} ms`),
        ...shown.map((s) =>
          el('div', null, lineKey(s), ' ', el('strong', null, quantity(s.values[i], units)), ` ${s.label}`),
        ),
        ...(gate ? [el('div', null, verdict(i))] : []),
      );
      tip.style.left = `${Math.min(Math.max(at, 95), Math.max(width - 95, 95))}px`;
    };
    const leave = () => {
      hover.setAttribute('hidden', '');
      tip.hidden = true;
    };
    const seek = (event) => {
      if (clock.playing) clock.pause();
      clock.seek(timeAt(event));
    };
    const figure = svg(
      'svg',
      {
        viewBox: `0 0 ${width} ${height}`,
        width,
        height,
        role: 'img',
        'aria-label': `${title}: ${shown.map((s) => s.label).join(', ')} in ${unitText(units)} by milliseconds from Impact`,
        onpointerdown: (event) => {
          event.currentTarget.setPointerCapture?.(event.pointerId);
          seek(event);
        },
        onpointermove: (event) => {
          showTip(event);
          if (event.buttons) seek(event);
        },
        onpointerleave: leave,
        onpointercancel: leave,
      },
      marks,
      hover,
      head,
    );
    place = (time) => {
      head.setAttribute('x1', x(time));
      head.setAttribute('x2', x(time));
    };
    place(clock.time);
    host.replaceChildren(figure, tip);
  };
  const status = gate && el('p', { class: 'sp-note sp-verdict' });
  clock.follow(scope, ({ time }) => {
    const i = nearest(times, time);
    place(time);
    shown.forEach((s, k) => (readings[k].textContent = format(s.values[i], units)));
    if (status) status.textContent = verdict(i);
  });
  const section = card(title, legend, status, host, el('p', { class: 'sp-axis-name' }, 'Time From Impact (ms)'));
  section.querySelector('h3').append(el('small', null, ` ${unitText(units)}`));
  drawToWidth(host, draw, scope);
  return section;
}

function lineKey(s) {
  return svg(
    'svg',
    { class: 'sp-key', width: 22, height: 8, 'aria-hidden': 'true' },
    svg('line', { x1: 1, x2: 21, y1: 4, y2: 4, stroke: s.color, 'stroke-dasharray': s.dash }),
  );
}

export const color = (slot) => `var(--sp-series-${slot})`;

// ---------------------------------------------------------------- 3-D playback

function poseBounds(lines) {
  const low = [Infinity, Infinity, Infinity];
  const high = [-Infinity, -Infinity, -Infinity];
  for (const frames of Object.values(lines))
    for (const points of frames)
      for (const p of points)
        if (p)
          for (let k = 0; k < 3; k++) {
            low[k] = Math.min(low[k], p[k]);
            high[k] = Math.max(high[k], p[k]);
          }
  const center = low.map((v, k) => (v + high[k]) / 2);
  return { center, floor: low[2], radius: Math.hypot(...low.map((v, k) => (high[k] - v) / 2)) || 1 };
}

/** Corners of a square in the swing plane around the clubhead path of the fit window. */
function planeCorners(plane, club, elapsed, radius) {
  const [start, end] = plane.window_ms;
  const path = club
    .filter((_, i) => elapsed[i] >= start && elapsed[i] <= end)
    .map((points) => points.at(-1))
    .filter(Boolean);
  if (!path.length) return null;
  const middle = [0, 1, 2].map((k) => path.reduce((sum, p) => sum + p[k], 0) / path.length);
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const unit = (v) => v.map((c) => c / Math.hypot(...v));
  const normal = unit(plane.normal);
  const u = unit(cross(normal, Math.abs(normal[2]) > 0.99 ? [1, 0, 0] : [0, 0, 1]));
  const v = cross(normal, u);
  return [[1, 1], [-1, 1], [-1, -1], [1, -1]].map(([a, b]) =>
    middle.map((c, k) => c + 0.8 * radius * (a * u[k] + b * v[k])),
  );
}

export function poseViewer(scope, entry, clock, impactMs) {
  const { label, manifest, playback } = entry.report;
  const title = `3D Playback: ${label}`;
  if (!playback) {
    return card(title, note('No 3D playback. The report was saved without the captured geometry.'));
  }
  const { lines, elapsed_ms: elapsed } = playback;
  const bounds = poseBounds(lines);
  const plane = lines.club && planeCorners(manifest.conventions.plane, lines.club, elapsed, bounds.radius);
  let [yaw, pitch] = VIEWS.Orbit;
  let frame = 0;
  let showPlane = false;
  const canvas = el('canvas', {
    tabindex: '0',
    role: 'img',
    'aria-label': `${title}. Drag or use the arrow keys to turn the view.`,
  });

  function draw() {
    const width = canvas.clientWidth || 320;
    const height = canvas.clientHeight || 280;
    const ratio = window.devicePixelRatio || 1;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    ctx.scale(ratio, ratio);
    ctx.lineCap = ctx.lineJoin = 'round';
    const style = getComputedStyle(canvas);
    const ink = (name) => style.getPropertyValue(`--sp-${name}`).trim() || '#888';
    const scale = (0.94 * Math.min(width, height)) / (2 * bounds.radius);
    const project = (p) => {
      const [dx, dy, dz] = p.map((v, k) => v - bounds.center[k]);
      const across = -dx * Math.sin(yaw) + dy * Math.cos(yaw);
      const depth = dx * Math.cos(yaw) + dy * Math.sin(yaw);
      const up = dz * Math.cos(pitch) - depth * Math.sin(pitch);
      return [width / 2 + across * scale, height / 2 - up * scale];
    };
    const stroke = (points, style, size) => {
      ctx.beginPath();
      ctx.strokeStyle = style;
      ctx.lineWidth = size;
      let pen = false;
      for (const p of points) {
        if (p) ctx[pen ? 'lineTo' : 'moveTo'](...project(p));
        pen = Boolean(p);
      }
      ctx.stroke();
    };
    const [cx, cy] = bounds.center;
    for (let i = -4; i <= 4; i++) {
      const offset = (i / 4) * bounds.radius;
      const r = bounds.radius;
      stroke([[cx + offset, cy - r, bounds.floor], [cx + offset, cy + r, bounds.floor]], ink('grid'), 1);
      stroke([[cx - r, cy + offset, bounds.floor], [cx + r, cy + offset, bounds.floor]], ink('grid'), 1);
    }
    if (showPlane && plane) {
      ctx.beginPath();
      plane.forEach((p, i) => ctx[i ? 'lineTo' : 'moveTo'](...project(p)));
      ctx.closePath();
      ctx.globalAlpha = 0.14;
      ctx.fillStyle = ink('series-1');
      ctx.fill();
      ctx.globalAlpha = 1;
      stroke([...plane, plane[0]], ink('series-1'), 1);
    }
    if (lines.club) stroke(lines.club.slice(0, frame + 1).map((points) => points.at(-1)), ink('axis'), 1.5);
    for (const [name, frames] of Object.entries(lines)) {
      const club = name === 'club';
      stroke(frames[frame], ink(club ? 'series-2' : 'ink'), club ? 3 : 4);
      const head = club && frames[frame].at(-1);
      if (!head) continue;
      ctx.beginPath();
      ctx.arc(...project(head), 5, 0, 2 * Math.PI);
      ctx.fillStyle = ink('series-2');
      ctx.fill();
    }
  }
  const turn = (dx, dy) => {
    yaw += dx;
    pitch = Math.min(Math.max(pitch + dy, -Math.PI / 2), Math.PI / 2);
    draw();
  };
  let from = null;
  canvas.addEventListener('pointerdown', (event) => {
    canvas.setPointerCapture?.(event.pointerId);
    from = [event.clientX, event.clientY];
  });
  canvas.addEventListener('pointermove', (event) => {
    if (!from) return;
    turn((from[0] - event.clientX) / 120, (event.clientY - from[1]) / 120);
    from = [event.clientX, event.clientY];
  });
  for (const end of ['pointerup', 'pointercancel']) canvas.addEventListener(end, () => (from = null));
  canvas.addEventListener('keydown', (event) => {
    const step = { ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, 0.1], ArrowDown: [0, -0.1] }[event.key];
    if (!step) return;
    event.preventDefault();
    turn(...step);
  });
  clock.follow(scope, ({ time }) => {
    frame = nearest(elapsed, time + impactMs);
    draw();
  });
  drawToWidth(canvas, draw, scope);
  return card(
    title,
    canvas,
    el(
      'div',
      { class: 'sp-row' },
      choice('View', Object.keys(VIEWS).map((name) => [name, name]), 'Orbit', (name) => {
        [yaw, pitch] = VIEWS[name];
        draw();
      }),
      plane &&
        el(
          'label',
          null,
          el('input', {
            type: 'checkbox',
            onchange: (event) => {
              showPlane = event.target.checked;
              draw();
            },
          }),
          ' Swing Plane',
        ),
    ),
  );
}

export function videoViewer(scope, entry, clock) {
  const { video, report } = entry;
  const title = `Video: ${report.label}`;
  if (!video) return card(title, note('No video was supplied for this swing.'));
  const player = el('video', { src: video.media, preload: 'auto', playsinline: true, 'aria-label': title });
  player.muted = true;
  const section = card(title, player);
  player.addEventListener('error', () =>
    player.replaceWith(note('This video cannot be played here. Open the offline page in a browser.')),
  );
  let playing = false;
  clock.follow(scope, ({ time, playing: run, speed }) => {
    const target = Math.max(0, video.impact_s + time / 1000);
    // While playing, let the video run and correct it only when it drifts.
    if (!run || Math.abs(player.currentTime - target) > 0.05) player.currentTime = target;
    if (run) player.playbackRate = speed;
    if (run !== playing) {
      playing = run;
      if (run) player.play()?.catch?.(() => {});
      else player.pause();
    }
  });
  return section;
}
