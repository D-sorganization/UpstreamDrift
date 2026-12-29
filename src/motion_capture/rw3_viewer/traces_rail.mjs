/** Per-joint segmented traces, scrubber status rail, hover diagnostics & no-lerp guard (#17960, Refs #17902). */
export const MAX_INTERPOLATED_GAP_FRAMES = 5;
export const FRAME_STATES = Object.freeze({ TRACKED: 'tracked', INTERPOLATED: 'interpolated', DROPOUT: 'dropout' });
const STATE_RANK = Object.freeze({ tracked: 0, interpolated: 1, dropout: 2 });

function requireParsedCapture(parsed) {
  if (!parsed || !Array.isArray(parsed.rows) || !parsed.itemMap || typeof parsed.itemMap !== 'object') {
    throw new TypeError('Capture must provide a rows array and itemMap object.');
  }
}

function requireNonNegInt(value, name) {
  if (!Number.isInteger(value) || value < 0) throw new RangeError(`${name} must be a non-negative integer.`);
}

function readJointXYZ(parsed, frameIndex, joint, scale = 1) {
  const row = parsed.rows[frameIndex], map = parsed.itemMap[joint];
  if (!row || !map || !Number.isInteger(map.X) || !Number.isInteger(map.Y) || !Number.isInteger(map.Z)) return null;
  const x = row[map.X] * scale, y = row[map.Y] * scale, z = row[map.Z] * scale;
  return Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z) ? [x, y, z] : null;
}

/** Classify per-frame state for one joint: tracked, interpolated (<=5f interior), or dropout. */
export function classifyJointFrameStates(parsed, joint, { maxInterpGap = MAX_INTERPOLATED_GAP_FRAMES, qualityStates = null } = {}) {
  requireParsedCapture(parsed);
  if (typeof joint !== 'string' || !joint.trim()) throw new TypeError('Joint name must be a non-empty string.');
  requireNonNegInt(maxInterpGap, 'maxInterpGap');
  const n = parsed.rows.length;
  if (qualityStates !== null) {
    if (!Array.isArray(qualityStates) || qualityStates.length !== n) throw new RangeError('qualityStates length must match capture frame count.');
    return qualityStates.map((st, f) => {
      if (!(st in STATE_RANK)) throw new RangeError(`Unsupported frame state '${String(st)}' at frame ${f}.`);
      // Invariant: non-finite coordinates can never be promoted to tracked.
      return readJointXYZ(parsed, f, joint) === null && st === FRAME_STATES.TRACKED ? FRAME_STATES.DROPOUT : st;
    });
  }
  const states = Array.from({ length: n }, (_, f) => (readJointXYZ(parsed, f, joint) ? FRAME_STATES.TRACKED : FRAME_STATES.DROPOUT));
  for (let f = 0; f < n; ) {
    if (states[f] === FRAME_STATES.TRACKED) { f++; continue; }
    let end = f;
    while (end + 1 < n && states[end + 1] !== FRAME_STATES.TRACKED) end++;
    if (f > 0 && end < n - 1 && end - f + 1 <= maxInterpGap) states.fill(FRAME_STATES.INTERPOLATED, f, end + 1);
    f = end + 1;
  }
  return states;
}

/** Aggregate per-joint states into a scrubber status rail with contiguous runs and gap index. */
export function classifyCaptureStatusRail(parsed, { joints = null, maxInterpGap = MAX_INTERPOLATED_GAP_FRAMES, qualityByJoint = null } = {}) {
  requireParsedCapture(parsed);
  requireNonNegInt(maxInterpGap, 'maxInterpGap');
  const n = parsed.rows.length;
  const targetJoints = (Array.isArray(joints) ? joints : (parsed.items || [])).filter((j) => {
    const m = parsed.itemMap[j];
    return Boolean(m && Number.isInteger(m.X) && Number.isInteger(m.Y) && Number.isInteger(m.Z));
  });
  const perJointStates = Object.create(null);
  for (const joint of targetJoints) {
    perJointStates[joint] = classifyJointFrameStates(parsed, joint, { maxInterpGap, qualityStates: qualityByJoint?.[joint] ?? null });
  }
  const frameStates = new Array(n).fill(FRAME_STATES.TRACKED);
  const frameAffectedJoints = Array.from({ length: n }, () => []);
  for (let f = 0; f < n; f++) {
    let worst = FRAME_STATES.TRACKED;
    for (const joint of targetJoints) {
      const st = perJointStates[joint][f];
      if (st !== FRAME_STATES.TRACKED) frameAffectedJoints[f].push(joint);
      if (STATE_RANK[st] > STATE_RANK[worst]) worst = st;
    }
    frameStates[f] = worst;
  }
  const runs = [];
  let trackedCount = 0, interpolatedCount = 0, dropoutCount = 0;
  for (let f = 0; f < n; ) {
    const st = frameStates[f], jointSet = new Set(frameAffectedJoints[f]);
    let end = f;
    while (end + 1 < n && frameStates[end + 1] === st) { end++; frameAffectedJoints[end].forEach((j) => jointSet.add(j)); }
    const length = end - f + 1;
    if (st === FRAME_STATES.TRACKED) trackedCount += length;
    else if (st === FRAME_STATES.INTERPOLATED) interpolatedCount += length;
    else dropoutCount += length;
    runs.push({ state: st, startFrame: f, endFrame: end, length, joints: [...jointSet] });
    f = end + 1;
  }
  return {
    frameCount: n, joints: targetJoints, frameStates, perJointStates, frameAffectedJoints,
    runs, gaps: runs.filter((r) => r.state !== FRAME_STATES.TRACKED), trackedCount, interpolatedCount, dropoutCount,
  };
}

/** Return the startFrame of the next gap strictly after currentFrame (wrapping optionally), or -1. */
export function findNextGapFrame(rail, currentFrame, { wrap = true, includeInterpolated = true } = {}) {
  if (!rail || !Array.isArray(rail.gaps)) throw new TypeError('rail must be a status rail summary with a gaps array.');
  requireNonNegInt(currentFrame, 'currentFrame');
  const eligible = includeInterpolated ? rail.gaps : rail.gaps.filter((g) => g.state === FRAME_STATES.DROPOUT);
  if (eligible.length === 0) return -1;
  const next = eligible.find((g) => g.startFrame > currentFrame);
  return next ? next.startFrame : (wrap ? eligible[0].startFrame : -1);
}

/** Build per-joint segmented traces; breaks on invalid/dropped frames so zero edges cross gaps. */
export function buildSegmentedJointTraces(parsed, joints, { startFrame = 0, endFrame = null, scale = 1, maxInterpGap = MAX_INTERPOLATED_GAP_FRAMES, qualityByJoint = null } = {}) {
  requireParsedCapture(parsed);
  if (!Array.isArray(joints) || joints.length === 0) throw new TypeError('joints must be a non-empty array of joint names.');
  if (typeof scale !== 'number' || !Number.isFinite(scale) || scale <= 0) throw new RangeError('scale must be a finite positive number.');
  const n = parsed.rows.length;
  if (n === 0) return joints.map((joint) => ({ joint, segments: [], isolatedFrames: [], droppedFrames: 0 }));
  const lo = Math.max(0, Math.min(n - 1, Math.trunc(startFrame)));
  const hi = endFrame === null ? n - 1 : Math.max(lo, Math.min(n - 1, Math.trunc(endFrame)));
  return joints.map((joint) => {
    const states = classifyJointFrameStates(parsed, joint, { maxInterpGap, qualityStates: qualityByJoint?.[joint] ?? null });
    const segments = [], isolatedFrames = [];
    let droppedFrames = 0, active = null;
    const flush = () => {
      if (!active) return;
      if (active.points.length >= 2) {
        segments.push({
          joint, segmentIndex: segments.length, startFrame: active.frames[0],
          endFrame: active.frames[active.frames.length - 1], ...active,
        });
      } else if (active.frames.length === 1) isolatedFrames.push(active.frames[0]);
      active = null;
    };
    for (let f = lo; f <= hi; f++) {
      const pt = readJointXYZ(parsed, f, joint, scale), st = states[f];
      if (!pt || st === FRAME_STATES.DROPOUT) { droppedFrames++; flush(); continue; }
      if (!active) active = { frames: [], points: [], states: [], hasInterpolated: false };
      active.frames.push(f); active.points.push(pt); active.states.push(st);
      if (st === FRAME_STATES.INTERPOLATED) active.hasInterpolated = true;
    }
    flush();
    return { joint, segments, isolatedFrames, droppedFrames };
  });
}

/** Build a THREE.Group containing one distinct THREE.Line per contiguous trace segment (no lerp across gaps). */
export function buildThreeSegmentedTraceGroup(THREE, trace, { color = 0xffc461, interpolatedColor = 0xf59e0b, opacity = 1 } = {}) {
  if (!THREE?.Group || !THREE?.BufferGeometry || !THREE?.Float32BufferAttribute || !THREE?.LineBasicMaterial || !THREE?.Line) {
    throw new TypeError('THREE namespace must provide Group, BufferGeometry, Float32BufferAttribute, LineBasicMaterial, and Line.');
  }
  if (!trace || typeof trace.joint !== 'string' || !Array.isArray(trace.segments)) throw new TypeError('trace must provide joint and segments array.');
  const group = new THREE.Group();
  group.name = `trace:${trace.joint}`;
  for (const seg of trace.segments) {
    if (!Array.isArray(seg.points) || !Array.isArray(seg.frames) || seg.points.length !== seg.frames.length || seg.points.length < 2) {
      throw new RangeError(`Invalid trace segment for '${trace.joint}': expected >= 2 matched frames and points.`);
    }
    const flat = new Float32Array(seg.points.length * 3);
    for (let i = 0; i < seg.points.length; i++) {
      if (i > 0 && seg.frames[i] !== seg.frames[i - 1] + 1) {
        throw new RangeError(`No-lerp-across-gap violation in '${trace.joint}' segment ${seg.segmentIndex}: frames ${seg.frames[i - 1]} -> ${seg.frames[i]}.`);
      }
      const p = seg.points[i];
      if (!Array.isArray(p) || p.length !== 3 || !p.every(Number.isFinite)) throw new RangeError(`Non-finite 3D point in '${trace.joint}' segment ${seg.segmentIndex}.`);
      flat[i * 3] = p[0]; flat[i * 3 + 1] = p[1]; flat[i * 3 + 2] = p[2];
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(flat, 3));
    const line = new THREE.Line(geo, new THREE.LineBasicMaterial({ color: seg.hasInterpolated ? interpolatedColor : color, transparent: opacity < 1, opacity }));
    line.userData = { kind: 'trace', joint: trace.joint, segmentIndex: seg.segmentIndex, startFrame: seg.startFrame, endFrame: seg.endFrame, pointCount: seg.points.length, hasInterpolated: Boolean(seg.hasInterpolated) };
    group.add(line);
  }
  return group;
}

/** Hit-test projected 2D trace segments to find the nearest hovered segment within maxDistPx. */
export function hitTestProjectedTraces(projectedTraces, px, py, maxDistPx = 10) {
  if (!Array.isArray(projectedTraces) || !Number.isFinite(px) || !Number.isFinite(py)) return null;
  let best = null, bestDistSq = maxDistPx * maxDistPx;
  for (const seg of projectedTraces) {
    for (let i = 0; i < seg.projected.length - 1; i++) {
      const a = seg.projected[i], b = seg.projected[i + 1];
      if (!a || !b) continue;
      const dx = b.sx - a.sx, dy = b.sy - a.sy, lenSq = dx * dx + dy * dy;
      const t = lenSq > 0 ? Math.max(0, Math.min(1, ((px - a.sx) * dx + (py - a.sy) * dy) / lenSq)) : 0;
      const distSq = (px - (a.sx + t * dx)) ** 2 + (py - (a.sy + t * dy)) ** 2;
      if (distSq <= bestDistSq) {
        bestDistSq = distSq;
        const nearIdx = t < 0.5 ? i : i + 1;
        best = { kind: 'trace', joint: seg.joint, segmentIndex: seg.segmentIndex, startFrame: seg.startFrame, endFrame: seg.endFrame, frame: seg.frames[nearIdx], state: seg.states[nearIdx], pointCount: seg.frames.length, distancePx: Math.sqrt(distSq) };
      }
    }
  }
  return best;
}

/** Format plain-text hover diagnostics for scrubber frames and 3D trace segments (XSS-safe). */
export function formatHoverDiagnostic(target, { sampleRate = null } = {}) {
  if (!target || typeof target !== 'object') return { title: 'Hover rail or trace', detail: '', text: 'Hover status rail or trace for diagnostics' };
  const validRate = typeof sampleRate === 'number' && Number.isFinite(sampleRate) && sampleRate > 0;
  const stamp = (f) => (Number.isInteger(f) && f >= 0 ? (validRate ? `${(f / sampleRate).toFixed(4)} s` : 'No clock') : '—');
  const label = (s) => (s === FRAME_STATES.INTERPOLATED ? 'interpolated (<=5f)' : (s === FRAME_STATES.DROPOUT ? 'dropout' : 'tracked'));
  if (target.kind === 'scrubber') {
    const parts = [`Frame #${target.frame} (${stamp(target.frame)})`, label(target.state)];
    if (target.gap) parts.push(`gap ${target.gap.startFrame}–${target.gap.endFrame} (${target.gap.length}f)`);
    if (Array.isArray(target.affectedJoints) && target.affectedJoints.length) parts.push(`joints: ${target.affectedJoints.join(', ')}`);
    return { title: `Frame #${target.frame}`, detail: label(target.state), text: parts.join(' · ') };
  }
  if (target.kind === 'trace') {
    const text = [`${target.joint} seg #${target.segmentIndex + 1}`, `frames ${target.startFrame}–${target.endFrame} (${target.pointCount} pts)`, `hover #${target.frame} (${stamp(target.frame)})`, label(target.state)].join(' · ');
    return { title: `${target.joint} seg #${target.segmentIndex + 1}`, detail: `frames ${target.startFrame}–${target.endFrame}`, text };
  }
  return { title: 'Diagnostic', detail: '', text: 'Hover status rail or trace for diagnostics' };
}
