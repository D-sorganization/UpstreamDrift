import { eventPins } from './pins.mjs';

/** Display guides only. Never promote a speed peak into a confirmed impact. */
export function comparisonPins({tracks,pins}) {
  if (!pins || pins.frames.some((_,i)=>pins.edited(i))) return pins;
  const club = tracks.find(t=>/^(club|clubhead|wep3)$/i.test(t.item.split(':').at(-1)));
  if (!club) return pins;
  const {valid,positions:p,frames:n} = club;
  let impact = -1, top = -1, peak = 0, high = -Infinity;
  for (let i=6; i<n-3; i++) {
    if (!valid[i] || !valid[i-1]) continue;
    const j = 3*i, step = Math.hypot(p[j]-p[j-3],p[j+1]-p[j-2],p[j+2]-p[j-1]);
    if (step>peak) { peak=step; impact=i; }
  }
  for (let i=3;i<=impact-3;i++) {
    if (valid[i] && p[i*3+2]>high) { high=p[i*3+2]; top=i; }
  }
  if (top<0 || high<=p[3*impact+2]) return pins;
  const guides = eventPins(n);
  guides.set(3,top);
  guides.set(6,impact);
  return guides;
}

/** Local-only capture selection. No paths, source names or frames in persistent storage. */
function setupLibrary() {
  const main = $('primarySwing'), ref = $('referenceSwing'), mode = $('layout');
  const entries = [], warnings = [], initialGeneration = generation;
  const pending = location.hash==='#library';
  if(pending) $('mix').disabled = true;
  function add(parsed, label) {
    const raw = captureTracks(parsed);
    if (measuredBox(raw).isEmpty()) throw Error('No measured points.');
    const {matrix:[x,y,z]} = resolveFrame(raw,parsed.meta);
    const tracks = applyFrameRotation(raw,[x,z.map(n=>-n),y]);
    const pins = parsed.rows.length >= 10 ? eventPins(parsed.rows.length) : null;
    const index = entries.length;
    entries.push({parsed,label,raw,tracks,pins,rate:parsed.sampleRate});
    main.add(new Option(label,index));
    if (pins) ref.add(new Option(label,index));
    return index;
  }
  function compare(preserve = false) {
    // Only a distinct, pinnable take can supply a comparison clock.
    for (const option of ref.options) option.disabled = option.value===main.value;
    if (!ref.value || ref.value===main.value)
      ref.value = [...ref.options].find(option=>!option.disabled)?.value ?? '';
    const other = entries[ref.value];
    ref.disabled = mode.disabled = !other || !swing.pins;
    if (mode.disabled) mode.value = 'solo';
    swing.sync = comparisonPins(swing);
    if (!preserve) removeGhost();
    if (!preserve && mode.value !== 'solo' && other && swing.pins) {
      placeGhost({...other, aligned:true});
      ghost.sync = comparisonPins(other);
    }
    if (!preserve) $('split').checked = mode.value==='split' && Boolean(ghost);
    $('libraryStatus').textContent = [...warnings,
      !swing.pins ? 'Comparison needs ten frames.' : !other ? 'Open another swing to compare.' : (swing.sync!==swing.pins ? 'Estimated top & impact' : 'P1–P10 pins')+' · edit via Event pins'].join(' · ');
    updatePins(); fitStage(); resize(); seek(swing.frame);
  }
  function select(index) {
    const item = entries[index];
    generation++;
    load(item.parsed,item.label);
    main.value = String(index);
    swing.pins = item.pins;
    setCompact(true); mixer.enter(); compare(); refreshGrip(); aim($('mixCamera').value);
  }

  main.onchange = ()=>select(Number(main.value));
  ref.onchange = ()=>{ if(mode.value==='solo') mode.value='overlay'; compare(); };
  mode.onchange = ()=>compare();
  for (const [id,i] of [['phaseAddress',0],['phaseTop',3],['phaseImpact',6],['phaseFinish',9]])
    $(id).onclick = ()=>{
      if(!swing.pins)return;
      seek(swing.sync.frames[i]);
      // A turned torso can occlude both arms in the address view.
      if($('mixCamera').value==='Home' && swing.studio.canMixPose){
        aim('Home');
        if(i===9 && Number.isFinite(swing.studio.chestYaw)){
          orbit.target.copy(swing.studio.finishCenter);
          orbit.distance=swing.studio.finishDistance;
          orbit.yaw=swing.studio.chestYaw-1.05;
          orbit.pitch=.22;
          render();
        }
      }
    };
  $('mixCamera').onchange = ()=>aim($('mixCamera').value);
  if (location.hash==='#library' && location.hostname==='127.0.0.1') {
    $('libraryStatus').textContent = 'Opening local references…';
    try {
      const library = $('localLibrary');
      const {captures,message} = JSON.parse(library.textContent);
      library.remove();
      if (message) warnings.push(message);
      for (const [i,key] of Object.keys(captures).entries()) {
        const label = 'Reference '+(i+1)+' · '+key.split('.').at(-1).toUpperCase();
        try {
          if (!captures[key]) throw Error();
          const bytes = Uint8Array.from(atob(captures[key]),c=>c.charCodeAt(0)).buffer;
          add(key.endsWith('.c3d') ? parseC3D(bytes) : parseRW3(new TextDecoder().decode(bytes)),label);
        } catch {warnings.push(label+' missing or unreadable');}
      }
    } catch {warnings.push('Local library unavailable');}
  }
  if (!entries.length) {
    add(swing.parsed,'Synthetic swing');
    add(parseRW3(demoClubRW3(syntheticReferenceRW3())),'Synthetic reference');
  }
  function include(parsed) {
    const index = entries.findIndex(e=>e.parsed===parsed || (parsed.captureId==='swinglab-demo-v1'&&e.parsed.captureId===parsed.captureId));
    return index<0 ? add(parsed,'Swing '+(entries.length+1)) : index;
  }
  $('mix').disabled = false;
  libraryUpload = (parsed,mixing) => {
    const index=include(parsed);
    if(mixing)return select(index);
    load(parsed,'Local file');
    entries[index].pins=swing.pins;
    main.value=String(index);
  };
  libraryReference = parsed=>{
    const index=include(parsed);
    entries[index].pins=ghost.pins;
    ref.value=String(index);
    mode.value=$('split').checked?'split':'overlay';
    ref.disabled=mode.disabled=false;
  };
  $('mix').onclick = ()=>{
    if(mixer.active)return mixer.leave();
    setCompact(true);
    const index = include(swing.parsed);
    entries[index].pins = swing.pins;
    main.value = String(index);
    // Analysis owns axes, anchors, pins and any manually opened ghost.
    mode.value = !ghost ? 'solo' : $('split').checked ? 'split' : 'overlay';
    mixer.enter();
    compare(true);
    if($('mixCamera').value==='Home')aim('Home');
    refreshGrip();
  };
  if (location.hash==='#library' && generation===initialGeneration) select(0);
}
