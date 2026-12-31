/** SwingLab track analysis in SI units. Run on load or event edits, outside playback. */
export const dot3 = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
export const cross3 = (a, b) => [
  a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0],
];
export const norm3 = a => Math.hypot(...a);
export const minus3 = (a, b) => a.map((v, i) => v - b[i]);
const xyz = [0, 1, 2];

// One-sided Jacobi SVD of the centered N x 3 point matrix. Rotate its columns
// and the identity together; the shortest column gives the least-squares normal.
function principalAxes(rows) {
  const axes = xyz.map(i => xyz.map(j => Number(i === j)));
  const columns = xyz.map(j => rows.map(row => row[j]));
  const inner = (a, b) => a.reduce((sum, v, i) => sum + v*b[i], 0);
  for (let sweep = 0; sweep < 20; sweep++) {
    let changed = false;
    for (const [i, j] of [[0, 1], [0, 2], [1, 2]]) {
      const a = columns[i], b = columns[j];
      const aa = inner(a,a), bb = inner(b,b), ab = inner(a,b);
      if (Math.abs(ab) <= 1e-14*Math.sqrt(aa*bb)) continue;
      const theta = Math.atan2(2*ab, bb-aa)/2;
      const c = Math.cos(theta), s = Math.sin(theta);
      for (const matrix of [columns, axes]) {
        for (let k = 0; k < matrix[i].length; k++) {
          const x = matrix[i][k], y = matrix[j][k];
          matrix[i][k] = c*x - s*y;
          matrix[j][k] = s*x + c*y;
        }
      }
      changed = true;
    }
    if (!changed) return axes.map((normal, i) => ({
      normal, spread: Math.sqrt(inner(columns[i],columns[i])),
    })).sort((a,b) => a.spread-b.spread);
  }
  return null;
}

/** Least-squares plane of an inclusive window. By default any gap invalidates the fit. */
export function functionalPlane(points, top, impact, rate, minCoverage = 1) {
  const recorded = points.slice(top, impact+1), window = recorded.filter(Boolean);
  const samples = window.length;
  const evidence = { samples, intervalS: [top/rate, impact/rate] };
  const missing = reason => ({ ...evidence, normal: null, rmsM: null, reason });
  if (samples < 3 || samples < minCoverage*recorded.length) return missing('gap');
  const centerM = xyz.map(k => window.reduce((sum,p) => sum+p[k], 0)/samples);
  const rows = window.map(p => minus3(p,centerM));
  const axes = principalAxes(rows);
  if (!axes || axes[1].spread - axes[0].spread <= 1e-6*axes[2].spread) {
    return missing('Plane undetermined');
  }
  const { normal, spread } = axes[0];
  let circulation = 0;
  for (let i = 1; i < rows.length; i++) {
    circulation += dot3(cross3(rows[i-1],rows[i]), normal);
  }
  return { ...evidence, centerM, rmsM: spread/Math.sqrt(samples),
    normal: circulation < 0 ? normal.map(v => -v) : normal };
}

// A five-point, degree-two least-squares fit evaluated at the center.
// Columns of the derivative operator are in sample units before Hz scaling.
// Orthogonal polynomials [-1,2,0,-2,1] (norm^2=10) and [1,-4,6,-4,1] (norm^2=70)
// span the two residual degrees of freedom per axis (6 DOF total; 4 DOF normal to v).
const BEND_TO_RESIDUAL_SNR = 6;

/** Velocity and acceleration of the centered quadratic; null at the ends and across gaps. */
export function windowFit(points, i, rate) {
  if (i < 2 || i+2 >= points.length) return null;
  const window = points.slice(i-2,i+3);
  if (window.includes(null)) return null;
  const derivative = (weights, scale) => xyz.map(k => scale*weights.reduce(
    (sum,w,j) => sum+w*(window[j][k]-window[2][k]),0));
  const velocityMps = derivative([-2,-1,0,1,2], rate/10);
  const accelerationMps2 = derivative([2,-1,-2,-1,2], rate*rate/7);
  return { window, derivative, velocityMps, accelerationMps2 };
}

function localFit(points, i, rate) {
  const fit = windowFit(points, i, rate);
  if (!fit) return null;
  const { window, derivative, velocityMps, accelerationMps2 } = fit;
  const p3 = derivative([-1,2,0,-2,1], 1);
  const p4 = derivative([1,-4,6,-4,1], 1);
  const axis = cross3(velocityMps, accelerationMps2);
  const speed = norm3(velocityMps), area = norm3(axis);
  const curvature = area / speed**3;
  const ssrTotal = dot3(p3, p3)/10 + dot3(p4, p4)/70;
  let ssrPerp = ssrTotal;
  if (speed > 0) {
    const t3 = dot3(p3, velocityMps)/speed;
    const t4 = dot3(p4, velocityMps)/speed;
    ssrPerp = Math.max(0, ssrTotal - (t3*t3)/10 - (t4*t4)/70);
  }
  const residualM = Math.sqrt(ssrTotal/6);
  const perpResidualM = Math.sqrt(ssrPerp/4);
  const bendM = speed > 0 ? (2*area)/(speed*rate*rate) : 0;
  const geomStable = speed > 1e-6 && curvature > 1e-6 &&
    area > 1e-6*speed*norm3(accelerationMps2) &&
    [1,2,3].every(j => {
      const before = minus3(window[j], window[j-1]);
      const after = minus3(window[j+1], window[j]);
      return dot3(cross3(before, after), axis) > 0;
    });
  return { velocityMps, accelerationMps2, originM: points[i],
    residualM, bendM, perpResidualM, axis, area, geomStable };
}

/** Osculating plane per frame; its normal is null where noise or a turn reversal hides it. */
export function localPlanes(points, rate) {
  const fits = points.map((_, i) => localFit(points, i, rate));
  return fits.map((fit, i) => {
    if (!fit) return null;
    let sumSq = 0, count = 0;
    for (let j = Math.max(0, i-2); j <= Math.min(fits.length-1, i+2); j++) {
      if (fits[j]) {
        sumSq += fits[j].perpResidualM**2;
        count++;
      }
    }
    const noiseFloorM = Math.max(fit.perpResidualM, Math.sqrt(sumSq/count));
    const stable = fit.geomStable && fit.bendM > BEND_TO_RESIDUAL_SNR*noiseFloorM;
    return {
      velocityMps: fit.velocityMps,
      accelerationMps2: fit.accelerationMps2,
      originM: fit.originM,
      residualM: fit.residualM,
      perpResidualM: fit.perpResidualM,
      bendM: fit.bendM,
      normal: stable ? fit.axis.map(v => v/fit.area) : null,
    };
  });
}

/** Top and Impact are inclusive native frame indices. Supply the measured rate. */
export function analyzePlanes(track, { sampleRate, top, impact }) {
  const { frames, positions, valid } = track;
  if (!Number.isSafeInteger(frames) || frames < 3 || valid?.length !== frames ||
      positions?.length !== frames*3 || !Number.isSafeInteger(top) ||
      !Number.isSafeInteger(impact) || top < 0 || impact >= frames || impact-top < 2 ||
      !Number.isFinite(sampleRate) || sampleRate <= 0 || !Number.isFinite(sampleRate**2) ||
      !Number.isFinite(frames/sampleRate)) throw new RangeError('Invalid track, rate or event interval');
  const points = Array.from({ length: frames }, (_,i) => {
    if (valid[i] === 0) return null;
    const point = xyz.map(k => positions[3*i+k]);
    if (valid[i] !== 1 || !point.every(Number.isFinite)) throw new RangeError('Invalid measured point');
    return point;
  });
  return {
    filter: { window: 5, order: 2, endpoints: 'unavailable' },
    fsp: functionalPlane(points, top, impact, sampleRate),
    frames: localPlanes(points, sampleRate),
  };
}
