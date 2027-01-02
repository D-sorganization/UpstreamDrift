/** Live display only. Reuse the same gated pose transform as saved takes. */
function setupMixer() {
  const body = $('bodyClock'), arms = $('armClock'), link = $('linkClocks');
  let active = false, gate, pose, selected, driver = arms;
  const suspended = new Map();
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
    // Only an absent marker basis can use the display-only fallback. Never
    // override failed rigidity, dropout, duplicate-channel or clock checks.
    if (gate.missingThorax && swing.studio.canMixPose)
      gate = {fitted:true,label:'Fitted Pose · Display Only'};
    active = true;
    if (!gate.reason) swing.studio.layers(true);
    document.body.classList.add('mixing');
    $('mix').ariaExpanded='true';
    for (const object of [guides, swing.centers?.object, targetArrow].filter(Boolean)) {
      suspended.set(object,object.visible);
      object.visible = false;
    }
    selected = selection.items();
    pickTraces([]);
    for (const input of [body,arms]) {
      input.max = swing.last;
      input.disabled = Boolean(gate.reason);
    }
    link.disabled = $('isolate').disabled = Boolean(gate.reason);
    $('savePose').disabled = Boolean(gate.reason || gate.fitted);
    $('mixMethod').textContent = gate.reason ? 'Split unavailable · ' + gate.reason : gate.label;
    reset();
    fitStage(); resize();
  }
  function leave() {
    if (!active) return;
    active = false;
    swing.studio.layers(null);
    swing.studio.tint($('sides').checked);
    document.body.classList.remove('mixing');
    $('mix').ariaExpanded='false';
    display().forEach((track,i) => Object.assign(track,swing.tracks[i]));
    for (const [object,visible] of suspended) object.visible = visible;
    suspended.clear();
    pickTraces(selected);
    seek(swing.frame); fitStage(); resize();
  }
  function draw(frame) {
    if (link.checked) body.value = arms.value = frame;
    else driver.value = frame;
    const p = Number(body.value), d = Number(arms.value);
    $('bodyValue').value = p;
    $('armValue').value = d;
    if (gate.reason) return frame;
    if (gate.fitted) {
      swing.studio.setClocks(p,d);
      return frame;
    }
    const clocks = {pivot_time_s:p/swing.rate,arm_time_s:d/swing.rate,sourceFrame:frame,take:0,hard_cut:false};
    const tracks = recomposeLayers(swing,gate,[clocks]);
    const part = $('isolate').value;
    const hidden = new Set();
    for (const [i,track] of tracks.entries()) {
      const distal = gate.distal.has(track.item);
      if ((part==='body' && distal) || (part==='arms' && !distal && !gate.attachment.has(track.item))) {
        hidden.add(track.item);
        Object.assign(display()[i],track,{valid:Uint8Array.of(0),status:Uint8Array.of(FRAME_STATUS.DROPOUT)});
      } else Object.assign(display()[i],track);
    }
    pose = {gate,tracks,hidden,isolation:part,frames:[clocks],fps:swing.rate};
    if(link.checked && part==='both'){
      display().forEach((track,i)=>Object.assign(track,swing.tracks[i]));
      return frame;
    }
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
  $('gripPanel').ontoggle = ()=>{
    refreshGrip();
    if($('gripPanel').open)$('workspace').scrollTop=$('workspace').scrollHeight;
  };
  return {enter,leave,draw,get active(){return active;}};
}
