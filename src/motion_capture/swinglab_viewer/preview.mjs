/** Position-only preview in the verified WP1 world. No sensor mounting calibration. */
import { DRIVER_SLIDES } from './kinematics.mjs';
import { FIT_LANDMARKS } from './sidecar.mjs';

const IK_DAMPING = 0.025, IK_STEPS = 6, IK_COLD_STEPS = 48, IK_STEP_LIMIT = 0.15;

function previewTargets(manifest, tracks) {
  const chain = [[]], bodyIndex = new Map();
  let column = 0;
  for (const body of manifest.bodies) {
    bodyIndex.set(body.name, chain.length);
    chain.push(chain[body.parent].concat(body.joints.map(() => column++)));
  }
  const targets = [];
  for (const track of tracks) {
    if (!Object.hasOwn(FIT_LANDMARKS, track.item)) continue;
    const key = FIT_LANDMARKS[track.item], site = manifest.frames[key];
    const body = site?.body ?? bodyIndex.get(key);
    if (!body) throw new Error('Unknown model landmark');
    targets.push({ track, key, columns: chain[body], table: site ? 'frames' : 'bodies' });
  }
  if (targets.length < 3 || new Set(targets.map(t => t.key)).size !== targets.length) {
    throw new Error('Preview needs at least three distinct model landmarks');
  }
  return targets;
}

/** Compile once per capture. step writes a full pose and returns RMS mm or null for a gap. */
export function compilePreview(driver, capture) {
  if (!Number.isInteger(capture.last) || capture.last < 0 || !Array.isArray(capture.tracks)) {
    throw new Error('Invalid preview capture');
  }
  const targets = previewTargets(driver.manifest, capture.tracks);
  for (const { track } of targets) {
    if (!(track.valid?.length > capture.last && track.positions?.length >= 3 * (capture.last + 1))) {
      throw new Error('Incomplete landmark track');
    }
  }
  const rest = Float64Array.from(Object.values(driver.rest)), n = rest.length;
  const q = rest.slice(), candidate = rest.slice();
  const h = new Float64Array(n*n), delta = new Float64Array(n);
  const jx = new Float64Array(n), jy = new Float64Array(n), jz = new Float64Array(n);
  const pelvis = capture.tracks.find(t => t.item === 'Pelvis');
  const slides = Object.keys(driver.rest).map(key => DRIVER_SLIDES.indexOf(key));
  let previous = -2;

  // Begin solver loop
  function evaluate(frame, values) {
    const fk = driver.solve.inPlace(values);
    h.fill(0); delta.fill(0);
    let sum = 0, count = 0;
    for (let t = 0; t < targets.length; t++) {
      const target = targets[t], track = target.track;
      if (!track.valid[frame]) continue;
      const p = track.positions, k = 3 * frame, m = fk[target.table][target.key];
      const x = p[k] - m[12], y = p[k+1] - m[13], z = p[k+2] - m[14];
      sum += x*x + y*y + z*z;
      count++;
      // Positional geometric Jacobian. Accumulate only ancestor columns in the lower triangle.
      const cols = target.columns;
      for (let a = 0; a < cols.length; a++) {
        const i = cols[a], axis = fk.axes[i], pivot = fk.pivots[i];
        const rx = m[12] - pivot.x, ry = m[13] - pivot.y, rz = m[14] - pivot.z;
        const slide = slides[i] >= 0;
        jx[i] = slide ? axis.x : axis.y * rz - axis.z * ry;
        jy[i] = slide ? axis.y : axis.z * rx - axis.x * rz;
        jz[i] = slide ? axis.z : axis.x * ry - axis.y * rx;
        delta[i] += jx[i]*x + jy[i]*y + jz[i]*z;
        for (let b = 0; b <= a; b++) {
          const j = cols[b];
          h[i*n+j] += jx[i]*jx[j] + jy[i]*jy[j] + jz[i]*jz[j];
        }
      }
    }
    return count >= 3 ? sum / count : Infinity;
  }

  // (JᵀJ + λ²I) Δ = Jᵀr. Cholesky and both triangular solves overwrite their inputs.
  function direction() {
    for (let i = 0; i < n; i++) {
      h[i*n+i] += IK_DAMPING * IK_DAMPING;
      for (let j = 0; j <= i; j++) {
        let v = h[i*n+j];
        for (let k = 0; k < j; k++) v -= h[i*n+k] * h[j*n+k];
        h[i*n+j] = i === j ? Math.sqrt(v) : v / h[j*n+j];
      }
      for (let j = 0; j < i; j++) delta[i] -= h[i*n+j] * delta[j];
      delta[i] /= h[i*n+i];
    }
    let largest = 0;
    for (let i = n-1; i >= 0; i--) {
      for (let j = i+1; j < n; j++) delta[i] -= h[j*n+i] * delta[j];
      delta[i] /= h[i*n+i];
      largest = Math.max(largest, Math.abs(delta[i]));
    }
    return largest > IK_STEP_LIMIT ? IK_STEP_LIMIT / largest : 1;
  }

  function step(frame, output) {
    if (!Number.isInteger(frame) || frame < 0 || frame > capture.last ||
        !(Array.isArray(output) || output instanceof Float64Array || output instanceof Float32Array) || output.length !== n) {
      throw new Error('Invalid preview frame or output size');
    }
    const cold = frame !== previous + 1;
    if (cold) {
      q.set(rest);
      if (pelvis?.valid[frame]) for (let j = 0; j < n; j++) {
        if (slides[j] >= 0) q[j] = pelvis.positions[frame * 3 + slides[j]];
      }
    }
    let error = evaluate(frame, q);
    if (!Number.isFinite(error)) {
      previous = -2;
      for (let j = 0; j < n; j++) output[j] = rest[j];
      return null;
    }
    const limit = cold ? IK_COLD_STEPS : IK_STEPS;
    for (let pass = 0; pass < limit && error > 1e-12; pass++) {
      const scale = direction();
      for (let j = 0; j < n; j++) candidate[j] = q[j] + scale * delta[j];
      const next = evaluate(frame, candidate);
      if (!(next < error)) break;
      q.set(candidate);
      error = next;
    }
    previous = frame;
    for (let j = 0; j < n; j++) output[j] = q[j];
    return 1000 * Math.sqrt(error);
  }
  // End solver loop
  return step;
}

/** Materialize the v1.0 interchange outside the numerical kernel. */
export async function previewSidecar(driver, capture, yieldPage) {
  // Stay within the viewer's 32 MB JSON import budget for 52 coordinates per frame.
  const { rate, last } = capture;
  if (!Number.isFinite(rate) || rate <= 0 || !Number.isInteger(last) || last < 0 || last >= 20000) {
    throw new Error('Preview needs a sample clock and 1–20,000 frames');
  }
  const step = compilePreview(driver, capture), names = Object.keys(driver.rest);
  const data = {
    format_id: 'FITTED_PREVIEW', schema_version: '1.0', manifest_hash: driver.hash,
    calibration_id: 'uncalibrated-landmarks', calibration_summary: {},
    solver_settings: { soft_tissue_weights: { uniform: 1 }, damping: IK_DAMPING, iterations: IK_STEPS, initial_iterations: IK_COLD_STEPS },
    frame_rate_hz: rate, joint_names: names, timestamps_s: new Array(last + 1),
    q_rad: Array.from({ length: last + 1 }, () => new Array(names.length).fill(0)),
    unweighted_residuals_mm: new Array(last + 1), observability_masks: new Array(last + 1),
  };
  let solved = 0, start = performance.now();
  for (let i = 0; i <= last; i++) {
    if (yieldPage && performance.now() - start >= 8) {
      await yieldPage(i);
      start = performance.now();
    }
    const rms = step(i, data.q_rad[i]);
    if (rms !== null) solved++;
    data.timestamps_s[i] = i / rate;
    data.unweighted_residuals_mm[i] = rms ?? 0;
    data.observability_masks[i] = rms === null ? 'masked' : 'fitted';
  }
  if (!solved) throw new Error('No frame has three observed model landmarks');
  return data;
}
