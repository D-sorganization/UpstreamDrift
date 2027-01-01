/** Live display only. Reuse the same gated pose transform as saved takes. */
function setupMixer() {
  const body = $('bodyClock'), arms = $('armClock'), link = $('linkClocks');
  let active = false, gate, pose, selected, driver = arms;
  const display = () => swing.display;
  function reset() {
    body.value = arms.value = swing.frame;
    link.checked = true;
    $('isolate').value = 'both';
    driver = arms;
    seek(swing.frame);
  }
  function enter() {
    if (active || swing.replay) return;
    stopVideo(false);
    gate = analyzeLayers(swing);
    active = true;
    if (!gate.reason) swing.studio.layers(gate.distal);
    document.body.classList.add('mixing');
    selected = selection.items();
    pickTraces([]);
    for (const input of [body,arms]) {
      input.max = swing.last;
      input.disabled = Boolean(gate.reason);
    }
    link.disabled = $('isolate').disabled = $('savePose').disabled = Boolean(gate.reason);
    $('mixMethod').textContent = gate.reason ? 'Split unavailable · ' + gate.reason : gate.label;
    reset();
    fitStage(); resize(); aim('Home');
  }
  function leave() {
    if (!active) return;
    active = false;
    swing.studio.layers(null);
    swing.studio.tint($('sides').checked);
    document.body.classList.remove('mixing');
    display().forEach((track,i) => Object.assign(track,swing.tracks[i]));
    pickTraces(selected);
    seek(swing.frame); fitStage(); resize(); aim('Home');
  }
  function draw(frame) {
    if (link.checked) body.value = arms.value = frame;
    else driver.value = frame;
    const p = Number(body.value), d = Number(arms.value);
    $('bodyValue').value = p;
    $('armValue').value = d;
    if (gate.reason) return frame;
    const clocks = {pivot_time_s:p/swing.rate,arm_time_s:d/swing.rate,sourceFrame:frame,take:0,hard_cut:false};
    const tracks = recomposeLayers(swing,gate,[clocks]);
    const part = $('isolate').value;
    for (const [i,track] of tracks.entries()) {
      const distal = gate.distal.has(track.item);
      if ((part==='body' && distal) || (part==='arms' && !distal && track.item!=='UprBody')) {
        track.valid[0] = 0;
        track.status[0] = FRAME_STATUS.DROPOUT;
      }
      Object.assign(display()[i],track);
    }
    pose = {gate,tracks,frames:[clocks],fps:swing.rate};
    return 0;
  }
  for (const input of [body,arms]) input.oninput = () => {
    driver = input;
    seek(Number(input.value));
  };
  link.onchange = $('isolate').onchange = () => seek(swing.frame);
  $('resetClocks').onclick = reset;
  $('savePose').onclick = () => downloadBlob(new Blob([JSON.stringify(exportLayerData(pose))],
    {type:'application/json'}),'kinematic-replay.json');
  $('mix').onclick = enter;
  $('closeMix').onclick = leave;
  return {enter,leave,draw,get active(){return active;}};
}
