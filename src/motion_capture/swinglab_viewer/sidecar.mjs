/** WP3 v1.0 in the viewer's Z-up world, positions in metres, time in seconds. */
function requireFit(ok, reason) {
  if (!ok) throw new Error('Invalid fit. ' + reason);
}

function fitMetadata(value, depth = 0) {
  if (value === null || typeof value === 'string' || Number.isFinite(value)) return;
  requireFit(depth < 16 && typeof value === 'object', 'Unsupported calibration metadata');
  for (const entry of Object.values(value)) fitMetadata(entry, depth + 1);
}

const fitRecord = value => value && typeof value === 'object' && !Array.isArray(value);
const nonnegativeFit = x => Number.isFinite(x) && x >= 0;

/** Accept only complete named poses on the recording's clock. Holes stay holes. */
export function fittedTrajectory(data, driver, { rate, last }) {
  requireFit(['FITTED_CANONICAL', 'FITTED_PREVIEW'].includes(data?.format_id) &&
    data.schema_version === '1.0', 'Unsupported schema');
  requireFit(data.manifest_hash === driver.hash && /^[a-f0-9]{64}$/.test(driver.hash), 'Wrong manifest hash');
  const names = Object.keys(driver.rest);
  const { joint_names: joints, timestamps_s: times, q_rad: rows, observability_masks: masks,
    unweighted_residuals_mm: residuals, calibration_id: id, solver_settings: settings } = data;
  requireFit(Array.isArray(joints) && names.length === joints.length &&
    names.every((name, i) => name === joints[i]), 'Unexpected joint order');
  requireFit(typeof id === 'string' && /^[!-~][ -~]*$/.test(id) && !id.endsWith(' ') &&
    fitRecord(data.calibration_summary) && fitRecord(settings) && fitRecord(settings.soft_tissue_weights),
    'Missing calibration or solver settings');
  fitMetadata(data.calibration_summary);
  fitMetadata(settings);
  const weights = Object.values(settings.soft_tissue_weights);
  requireFit(weights.length && weights.every(nonnegativeFit), 'Invalid soft-tissue weights');
  requireFit(Number.isFinite(rate) && rate > 0 && Number.isFinite(data.frame_rate_hz) &&
    Math.abs(data.frame_rate_hz - rate) <= 0.000001, 'Sample rate mismatch');
  requireFit(Array.isArray(times) && times.length && times.length <= last + 1 &&
    [rows, masks, residuals].every(axis => Array.isArray(axis) && axis.length === times.length),
    'Frame count mismatch');
  const lookup = new Int32Array(last + 1).fill(-1);
  let previous = -1;
  for (let i = 0; i < times.length; i++) {
    const time = times[i], frame = Math.round(time * rate);
    // WP3 writes six decimal places. Do not silently resample another clock.
    requireFit(nonnegativeFit(time) && frame > previous && frame <= last &&
      Math.abs(time - frame / rate) <= 0.00000051, 'Timestamp outside the recording clock');
    requireFit(['fitted', 'masked', 'interpolated'].includes(masks[i]) && nonnegativeFit(residuals[i]) &&
      Array.isArray(rows[i]) && rows[i].length === names.length && rows[i].every(Number.isFinite), 'Invalid frame ' + i);
    if (masks[i] !== 'masked') lookup[frame] = i;
    previous = frame;
  }
  const pose = { ...driver.rest };
  return {
    format: data.format_id, calibration: id,
    at(frame) {
      const i = lookup[frame];
      if (!(i >= 0)) return null;
      for (let j = 0; j < names.length; j++) pose[names[j]] = rows[i][j];
      return { world: driver.solve(pose), mask: masks[i], residualMm: residuals[i] };
    },
  };
}

// Display correspondences, not a claim that a sensor sits on a joint centre.
export const FIT_LANDMARKS = Object.freeze({
  Pelvis: 'Hip', UprBody: 'Hub', Head: 'Head', Club: 'Clubhead',
  LUprArm: 'LS', RUprArm: 'RS', LHand: 'LW', RHand: 'RW',
  LShin: 'tibia_l', RShin: 'tibia_r', LFoot: 'calcn_l', RFoot: 'calcn_r',
});

/** Draw paired measured and model markers with one connector per observed track. */
export function residualOverlay(tracks) {
  const pairs = tracks.filter(t => Object.hasOwn(FIT_LANDMARKS, t.item));
  const object = new THREE.Group();
  const attribute = size => new THREE.BufferAttribute(new Float32Array(size * 3), 3);
  const ends = attribute(pairs.length * 2), raw = attribute(pairs.length), model = attribute(pairs.length);
  const style = { depthTest: false, depthWrite: false, transparent: true };
  for (const [buffer, color] of [[ends, 0xfac275], [raw, 0x4de2ee], [model, 0xff9363]]) {
    const geom = new THREE.BufferGeometry().setAttribute('position', buffer);
    const part = buffer === ends ? new THREE.LineSegments(geom, new THREE.LineBasicMaterial({ ...style, color })) :
      new THREE.Points(geom, new THREE.PointsMaterial({ ...style, color, size: 8, sizeAttenuation: false }));
    part.frustumCulled = false;
    part.renderOrder = buffer === ends ? 3 : 4;
    object.add(part);
  }
  return {
    object,
    show(frame, fit) {
      let count = 0;
      const readings = [];
      if (fit) for (const track of pairs) {
        if (!track.valid[frame]) continue;
        const key = FIT_LANDMARKS[track.item], p = track.positions, k = 3 * frame;
        const m = fit.world.frames[key] ?? fit.world.bodies[key];
        if (!m) continue;
        raw.setXYZ(count, p[k], p[k+1], p[k+2]);
        model.setXYZ(count, m[12], m[13], m[14]);
        ends.copyAt(2 * count, raw, count);
        ends.copyAt(2 * count + 1, model, count);
        const mm = Math.hypot(p[k] - m[12], p[k+1] - m[13], p[k+2] - m[14]) * 1000;
        readings.push(track.item + ' ' + mm.toFixed(1) + ' mm');
        count++;
      }
      for (const part of object.children) {
        part.geometry.setDrawRange(0, part.isLineSegments ? count * 2 : count);
        part.geometry.attributes.position.needsUpdate = true;
      }
      return readings.length ? readings : ['No measured pairs'];
    },
    dispose() {
      for (const part of object.children) { part.material.dispose(); part.geometry.dispose(); }
    },
  };
}
