import { coachingLayer, parseCoaching, shaftNormal, stretchLine } from './coaching.mjs';

export function createCoach(three, scene, seekFrame, redraw) {
  const el = id => document.getElementById(id);
  const layer = coachingLayer(three, scene), list = el('coachList'), error = el('coachError');
  const kind = el('coachKind'), text = el('coachText'), start = el('coachStart'), end = el('coachEnd');
  let capture, captureId, ground, entries = [], request = 0;
  const bundle = rows => JSON.stringify({ version: 1, captureId, frames: capture.last + 1, entries: rows });
  const cues = new Map();
  function show(frame) {
    layer.show(frame);
    cues.forEach((cue, entry) => {
      const hide = !entry.visible || !entry.text || !(entry.persistent || frame === entry.frame);
      if (cue.hidden !== hide) cue.hidden = hide;
    });
  }
  function refresh() {
    show(capture.frame);
    redraw();
  }
  function pointAt(select) {
    const track = capture.tracks[select.selectedIndex], f = capture.frame;
    if (track && !track.valid[f]) throw new Error('Choose a measured point at this frame.');
    const xyz = track ? Array.from(track.positions.subarray(f * 3, f * 3 + 3)) : el('coachPoint').value.trim().split(/\s+/).map(Number);
    if (xyz.length !== 3 || !xyz.every(Number.isFinite)) throw new Error('Enter three coordinates in metres.');
    if (el(select.id + 'Floor').checked) xyz[2] = ground;
    return xyz;
  }
  function remove(entry) {
    layer.remove(entry);
    cues.get(entry).remove();
    cues.delete(entry);
    entries.splice(entries.indexOf(entry), 1);
  }
  function clear() {
    request++;
    entries.forEach(layer.remove);
    entries = [];
    cues.clear();
    el('coachCues').replaceChildren();
    list.replaceChildren();
    error.textContent = '';
  }
  function append(entry) {
    layer.add(entry);
    entries.push(entry);
    const row = el('coachRow').firstElementChild.cloneNode(true);
    const [jump, lock, toggle, del] = row.querySelectorAll('button');
    const field = row.querySelector('input[type=text]'), color = row.querySelector('input[type=color]');
    const paint = () => {
      lock.textContent = entry.persistent ? 'All frames' : 'Frame only';
      toggle.textContent = entry.visible ? 'Hide' : 'Show';
      field.hidden = !entry.visible;
    };
    jump.textContent = [entry.landmark, 'F' + entry.frame, entry.kind].filter(Boolean).join(' · ');
    jump.onclick = () => seekFrame(entry.frame);
    const cue = document.createElement('div');
    cue.textContent = field.value = entry.text;
    cues.set(entry, cue);
    el('coachCues').append(cue);
    field.oninput = () => {
      error.textContent = '';
      cue.textContent = entry.text = field.value;
      show(capture.frame);
      field.setCustomValidity(entry.kind === 'note' && !entry.text.trim() ? 'Enter a note or delete it.' : '');
    };
    color.value = entry.color;
    color.hidden = entry.kind === 'note';
    color.oninput = () => { entry.color = color.value; layer.tint(entry); redraw(); };
    lock.onclick = () => { entry.persistent = !entry.persistent; paint(); refresh(); };
    toggle.onclick = () => { entry.visible = !entry.visible; paint(); refresh(); };
    del.onclick = () => { remove(entry); row.remove(); refresh(); };
    paint();
    list.append(row);
  }
  const needsEnd = () => ['line', 'extension'].includes(kind.value) || (kind.value === 'plane' && el('coachNormal').value === 'shaft');
  function options() {
    el('coachPoint').hidden = start.selectedIndex !== capture.tracks.length;
    el('coachPoints').hidden = kind.value === 'note';
    el('secondPoint').hidden = !needsEnd();
    el('normal').hidden = kind.value !== 'plane';
    el('coachXYZ').hidden = el('coachNormal').value !== 'custom';
  }
  start.onchange = kind.onchange = el('coachNormal').onchange = options;
  el('addCoach').onclick = () => {
    seekFrame(capture.frame);
    try {
      let at = kind.value === 'note' ? null : pointAt(start);
      let vector = null;
      if (needsEnd()) vector = pointAt(end).map((x, i) => x - at[i]);
      if (kind.value === 'extension') ({ at, vector } = stretchLine(at, vector));
      if (kind.value === 'plane') {
        const normal = el('coachNormal').value;
        if (normal === 'shaft') vector = shaftNormal(vector);
        else vector = normal === 'custom' ? el('coachXYZ').value.trim().split(/\s+/).map(Number) : JSON.parse(normal);
      }
      const entry = { kind: kind.value === 'extension' ? 'line' : kind.value, at, vector, text: text.value, frame: capture.frame, color: el('coachColor').value,
        landmark: el('coachLandmark').value, persistent: el('coachLock').checked, visible: true };
      if (!entry.text.trim() && !at) throw new Error('Enter a note first.');
      if (entries.length >= 100) throw new Error('Session full. Save or delete entries before adding more.');
      if (!captureId) throw new Error('Coaching needs a browser with Web Crypto. Open the offline file directly.');
      parseCoaching(bundle([...entries, entry]), capture.last + 1, captureId);
      append(entry);
      text.value = error.textContent = '';
      refresh();
    } catch (e) { error.textContent = e.message; }
  };
  el('clearCoach').onclick = () => { clear(); refresh(); };
  el('saveCoach').onclick = () => {
    if (!captureId) { error.textContent = 'Cannot identify this capture. Open the offline file directly.'; return; }
    const invalid = list.querySelector(':invalid');
    if (invalid) { error.textContent = 'Enter text for every note or delete empty notes.'; return; }
    error.textContent = '';
    const link = document.createElement('a');
    link.download = 'coaching.json';
    link.href = URL.createObjectURL(new Blob([bundle(entries)], { type: 'application/json' }));
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  el('importCoach').onclick = () => el('readCoach').click();
  el('readCoach').onchange = async e => {
    const file = e.target.files[0], ticket = ++request;
    if (!file) return;
    e.target.value = '';
    try {
      if (file.size > 4 * 1024 * 1024) throw new Error();
      const doc = parseCoaching(await file.text(), capture.last + 1, captureId);
      if (request !== ticket) return;
      clear();
      doc.entries.forEach(append);
      refresh();
    } catch { if (request === ticket) error.textContent = 'Cannot load session. Reopen the original capture and check the JSON file.'; }
  };
  function reset(next, floor, id) {
    clear();
    capture = next;
    captureId = id;
    ground = floor;
    text.value = el('coachLandmark').value = '';
    for (const select of [start, end]) select.replaceChildren(...next.tracks.map(t => new Option(t.item)));
    start.add(new Option('Custom XYZ', 'custom'));
    el('coachPoint').value = '';
    end.selectedIndex = Math.min(1, next.tracks.length - 1);
    options();
  }
  return { reset, show };
}
