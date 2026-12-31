/** Swing-plane discs, readouts and ISP curves (#17936). Playback only reads what load() prepared. */
import { CLUB_PRESETS, KINETICS_TAG, clubKinetics, planeAngles, swingPlane, swingWindows } from './kinetics.mjs';
import { localPlanes, norm3 } from './planes.mjs';

const FSP_COLOR = 0x5ab4e6, ISP_COLOR = 0xf0c14b;
const CURVES = [['Inclination 0–90°', '#f0c14b'], ['Normal X', '#e98a7a'], ['Normal Y', '#7fd6c2'], ['Normal Z ±1', '#8fb8f0']];

function planeDisc(THREE, color, radius) {
  const flat = { color, transparent: true, side: THREE.DoubleSide, depthWrite: false };
  const disc = new THREE.Mesh(new THREE.CircleGeometry(radius, 48), new THREE.MeshBasicMaterial({ ...flat, opacity: 0.2 }));
  disc.add(new THREE.Mesh(new THREE.RingGeometry(0, radius, 16, 3), new THREE.MeshBasicMaterial({ ...flat, opacity: 0.3, wireframe: true })));
  disc.matrixAutoUpdate = disc.visible = false;
  return disc;
}

/** Blue: the fitted plane. Yellow: the instantaneous plane, carried by the clubhead. */
export function createPlaneLayer(THREE) {
  const object = new THREE.Group(), functional = planeDisc(THREE, FSP_COLOR, 1.1), moving = planeDisc(THREE, ISP_COLOR, 0.45);
  const axis = new THREE.Vector3(0, 0, 1), normal = new THREE.Vector3(), at = new THREE.Vector3(), one = new THREE.Vector3(1, 1, 1), turn = new THREE.Quaternion();
  let planes = [], fit = null, live = false;
  object.add(functional, moving);
  const place = (disc, center, direction) => {
    disc.matrix.compose(at.fromArray(center), turn.setFromUnitVectors(axis, normal.fromArray(direction)), one);
    disc.matrixWorldNeedsUpdate = true;
  };
  return {
    object,
    setFunctional(next) { fit = next?.normal ? next : null; if (fit) place(functional, fit.centerM, fit.normal); },
    setPlanes(next) { planes = next; },
    toggle(fsp, isp) { functional.visible = fsp && fit !== null; live = isp; },
    show(frame) {
      const plane = planes[frame];
      moving.visible = live && Boolean(plane?.normal);
      if (moving.visible) place(moving, plane.originM, plane.normal);
    },
  };
}

/** Measured samples of a track as points; estimated samples stay out. */
const measuredPoints = track => Array.from({ length: track.frames }, (_, f) => track.valid[f] ? Array.from(track.positions.subarray(3*f, 3*f+3)) : null);

function midHands(tracks) {
  const hands = tracks.filter(({ item }) => item === 'LHand' || item === 'RHand').map(measuredPoints);
  return hands.length === 2 ? hands[0].map((p, f) => p && hands[1][f] && p.map((v, k) => (v + hands[1][f][k]) / 2)) : null;
}

function drawCurves(canvas, angles, planes) {
  const w = canvas.width = 560, h = canvas.height = 192, ctx = canvas.getContext('2d'), last = Math.max(1, planes.length - 1);
  ctx.strokeStyle = '#36505d'; ctx.strokeRect(0, 0, w, h/2); ctx.strokeRect(0, h/2, w, h/2);
  const heights = [f => (1 - angles[f].inclination/90)*h/2, ...[0, 1, 2].map(k => f => h*0.75 - planes[f].normal[k]*h/4)];
  heights.forEach((height, i) => {
    ctx.strokeStyle = CURVES[i][1]; ctx.lineWidth = 3; ctx.beginPath();
    planes.forEach((_, f) => { if (angles[f]) ctx[angles[f-1] ? 'lineTo' : 'moveTo'](f/last*w, height(f)); });
    ctx.stroke();
  });
}

export function createPlanePanel(THREE, $, refresh) {
  const layer = createPlaneLayer(THREE), cells = {};
  let swing = null, club = null, grip = null, planes = [], angles = [], readings = [];
  for (const [key, label] of Object.entries({ fspInclination: 'FSP inclination', fspDirection: 'FSP direction', fspFit: 'FSP samples · RMS', ispInclination: 'ISP inclination', ispNormal: 'ISP normal',
    force: 'Net force', tangential: 'ISP tangential', radial: 'ISP radial', normal: 'ISP normal force', couple: 'Net couple' })) {
    const name = document.createElement('dt'), cell = document.createElement('dd'), value = document.createElement('span'), tag = document.createElement('small');
    name.textContent = label; cell.dataset.row = key; cell.append(value, tag);
    $('planeRows').append(name, cell);
    const reading = document.createTextNode(''), provenance = document.createTextNode('');
    value.append(reading); tag.append(provenance);
    cells[key] = (text, source = '') => { reading.data = text; provenance.data = source; };
  }
  $('ispLegend').append(...CURVES.map(([label, color]) => { const key = document.createElement('span'); key.textContent = `━ ${label}  `; key.style.color = color; return key; }));
  $('clubPreset').append(...Object.entries(CLUB_PRESETS).map(([id, { label }]) => new Option(label, id)));

  function refit() {
    const window = club && grip ? swingWindows(club, grip, swing.rate, swing.pins)[$('fspWindow').value] : null;
    const fit = window && swingPlane(club, window.frames, swing.rate), found = fit?.normal && planeAngles(fit.normal, swing.confirmed);
    layer.setFunctional(fit);
    layer.toggle($('showFsp').checked, $('showIsp').checked);
    cells.fspInclination(found ? `${found.inclination.toFixed(1)}°` : '—');
    cells.fspDirection(!found ? '—' : !swing.confirmed ? 'Confirm Up and Target' : found.direction === null ? 'Level plane' : `${found.direction.toFixed(1)}°`);
    const count = window && `${fit.samples} of ${window.frames[1] - window.frames[0] + 1}`;
    cells.fspFit(!window ? 'Window not found' : found ? `${count} · ${(1000*fit.rmsM).toFixed(1)} mm` : `${count} · ${fit.reason}`, window ? window.source : '');
  }
  const keys = ['force', 'couple', 'tangential', 'radial', 'normal'];
  function reweigh() {
    const preset = CLUB_PRESETS[$('clubPreset').value];
    const forces = preset && grip && planes.length ? clubKinetics(club, grip, planes, swing.rate, preset) : [];
    readings = angles.map((angle, f) => {
      const row = forces[f], loads = row && [norm3(row.force), norm3(row.couple), row.tangential, row.radial, row.normal];
      return { cursor: `${100*f/Math.max(1, planes.length-1)}%`, inclination: angle && `${angle.inclination.toFixed(1)}°`,
        normal: angle && planes[f].normal.map(v => v.toFixed(2)).join(', '),
        loads: loads?.map((v, i) => v == null ? null : i === 1 ? `${v.toFixed(1)} N·m` : `${v.toFixed(0)} N`) };
    });
  }
  function show(frame) {
    layer.show(frame);
    if (!$('planes').open) return;
    const row = readings[frame], missing = $('clubPreset').value ? '—' : 'Choose a club';
    $('ispCursor').style.left = row?.cursor ?? '0%';
    cells.ispInclination(row?.inclination ?? 'No stable plane');
    cells.ispNormal(row?.normal ?? '—');
    for (let i = 0; i < keys.length; i++) {
      const value = row?.loads?.[i];
      cells[keys[i]](value ?? missing, value == null ? '' : KINETICS_TAG);
    }
  }
  for (const id of ['showFsp', 'showIsp', 'fspWindow']) $(id).onchange = () => { refit(); refresh(); };
  $('clubPreset').onchange = () => { reweigh(); refresh(); };
  $('planes').ontoggle = refresh;
  return {
    object: layer.object, refit, show,
    confirm() { swing.confirmed = true; refit(); },
    load(next) {
      const track = next.tracks.find(({ item }) => item === 'Club');
      swing = next; club = track ? measuredPoints(track) : null; grip = midHands(next.tracks);
      planes = club && next.rate ? localPlanes(club, next.rate) : [];
      angles = planes.map(plane => plane?.normal ? planeAngles(plane.normal, false) : null);
      drawCurves($('ispPlot').firstElementChild, angles, planes);
      $('ispCursor').hidden = !planes.length;
      layer.setPlanes(planes); refit(); reweigh();
    },
  };
}
