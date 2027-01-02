/** SwingLab's bundled page controller. The existing playhead, rail and camera own both modes. */
import { LAYER_GRIP_LIMIT_M, LAYER_NOTICE, LAYER_PRESETS, analyzeLayers, layerSequence, readLayerReplay, recomposeLayers, exportLayerData } from './motion_layers.mjs';

function frameDescription(track, frame) {
  if (!swing.replay) return describeFrame(track, frame, swing.rate);
  const kind = ['source tracked', 'source interpolated', 'source gap', 'source dropout'][track.status[frame]];
  const point = track.status[frame] <= FRAME_STATUS.INTERPOLATED
    ? ' · ' + trackPoint(track, frame).map(x => x.toFixed(3)).join(', ') + ' m' : '';
  return 'Kinematic replay · ' + track.item + ' · ' + kind + point;
}

function setupLayerControls() {
  const dialog = $('layerDialog'), picker = $('layerPreset'), freeze = $('freezeAt');
  const source = () => swing.replay?.source ?? swing;
  const narrow = matchMedia('(max-width:720px)');
  narrow.addEventListener('change', () => {
    if (swing?.replay && narrow.matches) $('drawer').open = false;
  });
  const objects = state => [state.studio.object, ...state.skeleton.objects, ...state.traces.map(t => t.object)];
  // All source overlays, including comparison, measurement and coaching guides, stay on the source clock.
  const sourceObjects = () => scene.children.filter(child => child !== backdropGroup && child !== floorGrid);
  let gate, request = 0;
  $('layerNotice').textContent = LAYER_NOTICE;
  picker.replaceChildren(...Object.entries(LAYER_PRESETS).map(([key, label]) => new Option(label,key)));
  picker.onchange = () => { freeze.disabled = picker.value === 'full'; };

  function reset() {
    gate = null;
    $('layerGate').textContent = '';
    $('sourceGhost').checked = true;
  }

  // Full-recording registration can be expensive. Run it only on demand, once per load or axis change.
  function checkSource() {
    gate = analyzeLayers(swing);
    $('layerGate').dataset.failed = String(Boolean(gate.reason));
    $('layerGate').textContent = gate.reason ? 'Split unavailable · ' + gate.reason : gate.label;
    const noClock = !(swing.rate > 0) || swing.last < 1;
    for (const option of picker.options) option.disabled = noClock || (option.value !== 'full' && Boolean(gate.reason));
    picker.value = gate.reason ? 'full' : 'arms';
    picker.onchange();
    $('importLayers').disabled = noClock;
  }

  function open() {
    mixer.leave();
    // The optional recorder reads the raw canvas, which cannot include the replay notice.
    $('videoCancel')?.click();
    stop();
    if (!gate) checkSource();
    const s = source(), replay = swing.replay;
    const current = replay ? replay.frames[swing.frame].sourceFrame : s.frame;
    freeze.replaceChildren(new Option('Current source frame · ' + current,'current'));
    s.pins?.frames.forEach((f,i) => freeze.add(new Option('P' + (i+1) + ' · ' + LANDMARK_NAMES[i] + ' · ' +
      (s.pins.edited(i) ? 'Edited' : 'Guide') + ' ' + f, i)));
    $('takeList').replaceChildren(...(replay?.starts ?? []).map((start, i) => {
      const take = replay.takes?.[i], li = document.createElement('li');
      const title = take ? LAYER_PRESETS[take.preset] + (take.preset === 'full' ? '' : ' · frame ' + take.freeze) : 'Imported take ' + (i+1);
      li.append(button(title, () => { dialog.close(); seek(start); }));
      return li;
    }));
    $('undoTake').disabled = !replay?.takes;
    $('addTake').disabled = $('importLayers').disabled || Boolean(replay && !replay.takes);
    $('layerError').textContent = '';
    dialog.showModal();
  }

  function detachReplay() {
    const {overlay} = swing.replay;
    scene.remove(...objects(swing), ...overlay.objects);
    swing.studio.dispose();
    swing.traces.forEach(view => view.dispose());
    for (const object of [...swing.skeleton.objects, ...overlay.objects]) {
      object.dispose?.(); object.geometry.dispose(); object.material.dispose();
    }
  }

  function activate(state, items, frame) {
    swing = state;
    document.body.classList.toggle('replaying', Boolean(swing.replay));
    for (const panel of $('views').querySelectorAll(':scope > details')) panel.inert = Boolean(swing.replay);
    $('layerBanner').hidden = !swing.replay;
    $('frame').max = swing.last;
    swing.studio.tint($('sides').checked);
    selection.replace(items);
    applyBackdrop(backdropMode);
    fitStage(); drawRail(); seek(frame);
  }

  function leave() {
    request++;
    dialog.close();
    if (!swing?.replay) return;
    const {source, selected, drawerOpen, suspended} = swing.replay;
    detachReplay();
    scene.add(...suspended);
    $('drawer').open = drawerOpen;
    activate(source, selected, source.frame);
  }

  function start(sequence, index) {
    const s = source(), {frames, fps} = sequence;
    const tracks = recomposeLayers(s,gate,frames);
    const overlay = createSkeleton(s.tracks,{overlay:true});
    const selected = swing.replay?.selected ?? selection.items();
    const drawerOpen = swing.replay?.drawerOpen ?? $('drawer').open;
    const suspended = swing.replay?.suspended ?? sourceObjects();
    const traceNames = tracks.map(t => t.item).filter(item => /^(?:[lr](?:hand|wrist|wr[ab]|fin)|club(?:head)?)$/.test(layerToken(item)));
    const state = {
      tracks, last:frames.length-1, frame:index, rate:fps, playbackRate:fps, gaps:[], view:s.view,
      skeleton:createSkeleton(tracks,{}), traces:tracks.map(t => createTraceView(THREE,t)),
      studio:createStudio(THREE,tracks,measuredBox(tracks),floorGrid.position.z),
      replay:{...sequence, tracks, gate, source:s, overlay, selected, drawerOpen, traceNames, suspended},
    };
    stop(); dialog.close(); ghostGeneration++;
    if (swing.replay) detachReplay();
    else scene.remove(...suspended);
    scene.add(...overlay.objects, ...objects(state));
    $('layerMethod').textContent = gate.label ?? 'Unsplit source';
    if (narrow.matches) $('drawer').open = false;
    activate(state, traceNames, index);
  }

  function presetList(takes) {
    if (!takes.length) return leave();
    try {
      const s = source(), starts = takes.map((_,i) => i*(s.last+1));
      start({frames:layerSequence(s,takes), fps:s.rate, takes, starts}, starts.at(-1));
    } catch (error) { $('layerError').textContent = error.message; }
  }

  function showLayer(i) {
    const {frames,overlay} = swing.replay, frame = frames[i], grip = frame.grip_residual_m;
    const visible = $('sourceGhost').checked && frame.pivot_time_s !== frame.arm_time_s;
    for (const object of overlay.objects) object.visible = visible;
    if (visible) overlay.show(frame.sourceFrame);
    const diagnostic = grip == null ? '' : ' · Fitted grip ' + (grip > LAYER_GRIP_LIMIT_M ? 'WARNING ' : '') + (1000*grip).toFixed(1) + ' mm';
    $('layerClock').textContent = 'Take ' + (frame.take+1) + (frame.hard_cut ? ' · hard cut' : '') +
      ' · Pivot ' + frame.pivot_time_s.toFixed(4) + ' s · Arms ' + frame.arm_time_s.toFixed(4) + ' s' + diagnostic;
  }

  $('layers').onclick = $('editTakes').onclick = open;
  $('closeLayers').onclick = () => dialog.close();
  dialog.onkeydown = event => event.stopPropagation();
  dialog.onclose = () => { request++; };
  $('sourceGhost').onchange = () => show(swing.frame);
  $('exitLayers').onclick = leave;
  $('undoTake').onclick = () => presetList(swing.replay.takes.slice(0,-1));
  $('addTake').onclick = () => {
    const current = swing.replay?.frames[swing.frame].sourceFrame ?? swing.frame;
    const held = freeze.value === 'current' ? current : source().pins.frames[Number(freeze.value)];
    presetList([...(swing.replay?.takes ?? []), {preset:picker.value, freeze:held}]);
  };
  $('importLayers').onclick = () => $('layerFile').click();
  $('layerFile').onchange = async event => {
    const file = event.target.files[0], id = ++request;
    event.target.value = '';
    if (!file) return;
    try {
      if (file.size > 32*1024*1024) throw new RangeError('Replay exceeds 32 MiB.');
      const text = await file.text();
      if (id === request && dialog.open) start(readLayerReplay(JSON.parse(text),source()),0);
    } catch (error) { if (id === request) $('layerError').textContent = error.message; }
  };
  $('exportLayers').onclick = () => {
    const blob = new Blob([JSON.stringify(exportLayerData(swing.replay))], {type:'application/json'});
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob); link.download = 'kinematic-replay.json';
    link.click(); setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  return {reset, leave, show:showLayer};
}
