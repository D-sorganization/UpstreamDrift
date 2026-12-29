/* Runs in the same inline module as core.mjs. Never interpret file contents as HTML. */
const $ = id => document.getElementById(id);
const colors = ['#06786d','#ba5121','#3754b0','#a03475','#6d761b'];
const active = id => $(id).ariaPressed === 'true';
const toggle = id => $(id).ariaPressed = String(!active(id));
const fmt = n => Number.isFinite(n) ? String(+n.toFixed(4)) : '—';
let capture, bounds, cam, series, stats, rail, frame, last, pageStart, timer, generation = 0, projectedTraces = [];
const channels = [], xyz = ['X','Y','Z'], triadX = ['Xx','Xy','Xz'], triadY = ['Yx','Yy','Yz'];
const TRACE_JOINTS = ['Club', 'RHand', 'LHand'];
const hasRows = (cap = capture) => Array.isArray(cap?.rows) && cap.rows.length > 0;
const isValidFrame = (i, cap = capture) => hasRows(cap) && Number.isInteger(i) && i >= 0 && i < cap.rows.length;
function timeAt(i) {
  if (!Number.isInteger(i) || i < 0) return '—';
  const rate = capture?.sampleRate;
  return typeof rate === 'number' && Number.isFinite(rate) && rate > 0 ? (i / rate).toFixed(4) + ' s' : 'No clock';
}
function itemVector(i, item, keys = xyz, scale = 1) {
  if (!isValidFrame(i)) return null;
  const row = capture.rows[i], map = capture.itemMap?.[item];
  if (!row || !map) return null;
  const out = keys.map(k => (Number.isInteger(map[k]) ? row[map[k]] * scale : Number.NaN));
  return out.every(Number.isFinite) ? out : null;
}
function canvas(id) {
  const el = $(id), w = el.clientWidth, h = el.clientHeight, ctx = el.getContext('2d');
  el.width = w * devicePixelRatio; el.height = h * devicePixelRatio;
  ctx.scale(devicePixelRatio, devicePixelRatio);
  ctx.font = '12px system-ui'; ctx.lineJoin = ctx.lineCap = 'round';
  return {ctx, w, h};
}
function stroke(ctx, points, color, width = 1) {
  ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = width;
  let connected = false;
  for (const p of points) {
    if (p) connected ? ctx.lineTo(p.sx,p.sy) : ctx.moveTo(p.sx,p.sy);
    connected = !!p;
  }
  ctx.stroke();
}
function pose() {
  const {ctx,w,h} = canvas('pose');
  if (!isValidFrame(frame) || !bounds || !cam) {
    ctx.fillStyle = 'white'; ctx.fillText('No frames in capture', 12, 24); return;
  }
  const project = p => (p && p.every(Number.isFinite) ? projectPoint3D(...p,bounds,cam,w,h) : null);
  const vector = (i,item,keys=xyz) => itemVector(i, item, keys, capture.scale);
  const {cx,cy,minZ,radius:r} = bounds;
  for (let j=-5;j<=5;j++) {
    const offset = j*r/5;
    stroke(ctx,[-r,r].map(d=>project([cx+offset,cy+d,minZ])),'#244251');
    stroke(ctx,[-r,r].map(d=>project([cx+d,cy+offset,minZ])),'#244251');
  }
  projectedTraces = [];
  if ($('trail').checked) {
    const activeJoints = TRACE_JOINTS.filter(j => capture.itemMap?.[j]);
    if (activeJoints.length) {
      const traces = buildSegmentedJointTraces(capture, activeJoints, { startFrame: Math.max(0, frame - 120), endFrame: frame, scale: capture.scale });
      for (const trace of traces) {
        const color = trace.joint === 'Club' ? '#ffc461' : '#88cbdb';
        for (const seg of trace.segments) {
          const projected = seg.points.map(pt => project(pt));
          stroke(ctx, projected, seg.hasInterpolated ? '#f59e0b' : color, 2);
          projectedTraces.push({ ...seg, projected });
        }
      }
    }
  }
  const points = new Map(capture.items.map(name=>[name,project(vector(frame,name))]));
  for (const [a,b,color] of SKELETON_PAIRS) stroke(ctx,[points.get(a),points.get(b)],color,4);
  let visible = 0;
  for (const [item,p] of points) {
    if (!p) continue;
    visible++;
    ctx.fillStyle = item==='Club' ? '#ffbf45' : '#fff';
    ctx.beginPath(); ctx.arc(p.sx,p.sy,item==='Club'?6:4,0,Math.PI*2); ctx.fill();

    if (!$('triad').checked) continue;
    const x = itemVector(frame, item, triadX), y = itemVector(frame, item, triadY), origin = vector(frame, item);
    if (!x || !y || !origin) continue;
    [x,y,directionCosineZ(...x,...y)].forEach((v,j)=>{
      stroke(ctx,[p,project(origin.map((d,k)=>d+v[k]*r/8))],['#ff6666','#72ee82','#71bcff'][j],2);
    });
  }
  if ($('names').checked && visible) {
    const labels=[...points].filter(([,p])=>p).sort((a,b)=>a[1].sy-b[1].sy);
    const spacing=Math.min(21,(h-20)/labels.length);
    labels.forEach(([name,p],j)=>{
      const sy=(h-(labels.length-1)*spacing)/2+j*spacing, sx=w-69;
      stroke(ctx,[p,{sx:sx-4,sy}],'#a5ccd080');
      ctx.fillStyle='#effffa'; ctx.fillText(name,sx,sy+4,68);
    });
  }
  if (!visible) {ctx.fillStyle='white'; ctx.fillText('No visible XYZ positions at this frame',12,24);}
}
function preset(index) {
  cam = {yaw:[-0.45,0,Math.PI/2,0][index], pitch:index===3?-Math.PI/2:index===0?-0.35:0,
    dist:bounds.radius*2.25,panX:0,panY:0,panZ:0};
  [...$('views').children].forEach((button,i)=>button.ariaPressed=String(index===i));
  pose();
}
[...$('views').children].forEach((button,i)=>button.onclick=()=>preset(i));
for (const id of ['names','triad','trail']) $(id).onchange=pose;
$('pan').onclick=()=>toggle('pan');
function zoom(factor) {
  cam.dist=Math.max(bounds.radius*0.6,Math.min(bounds.radius*10,cam.dist*factor)); pose();
}
$('in').onclick=()=>zoom(0.8); $('out').onclick=()=>zoom(1.25);
$('pose').onwheel=e=>{e.preventDefault(); zoom(e.deltaY>0?1.1:1/1.1);};
let drag;
$('pose').onpointerdown=e=>{e.target.setPointerCapture(e.pointerId); drag=e;};
$('pose').onlostpointercapture=()=>drag=null;
$('pose').onpointermove=e=>{
  if (!drag || e.pointerId!==drag.pointerId) {
    if (!drag && projectedTraces.length) {
      const hit = hitTestProjectedTraces(projectedTraces, e.offsetX, e.offsetY);
      showDiagnostic(hit ?? scrubberTarget(frame));
    }
    return;
  }
  const dx=e.clientX-drag.clientX, dy=e.clientY-drag.clientY; drag=e;
  if (active('pan') || e.shiftKey) {
    const s=cam.dist/(1.15*Math.min(e.target.clientWidth,e.target.clientHeight));
    const c=Math.cos(cam.yaw), t=Math.sin(cam.yaw), vertical=dy*Math.sin(cam.pitch);
    cam.panX+=s*(dx*t+vertical*c); cam.panY+=s*(dx*c-vertical*t); cam.panZ+=s*dy*Math.cos(cam.pitch);
  } else {cam.yaw+=dx/100; cam.pitch+=dy/100;}
  pose();
};
$('pose').onpointerleave=()=>showDiagnostic(scrubberTarget(frame));

function readout(i) {
  if (!isValidFrame(i) || !series.length) {
    $('readout').textContent = hasRows() ? 'No channels selected' : 'No frames in capture';
    return;
  }
  $('readout').textContent = ['#'+i,...series.map(s=>s.label+' '+fmt(s.values[i]))].join(' · ');
}
function plot() {
  const {ctx,w,h}=canvas('plot');
  if (!isValidFrame(frame) || !series.length) {
    ctx.fillStyle='#48616b';
    ctx.fillText(hasRows() ? 'No channels selected' : 'No frames in capture', 12, 24);
    readout(frame); return;
  }
  const x=i=>48+i*(w-60)/Math.max(last,1);
  const min=Math.min(...series.map(s=>s.min)), max=Math.max(...series.map(s=>s.max));
  const y=v=>12+(h-40)*(1-(v-min)/(max-min||1));
  ctx.fillStyle='#48616b';
  for (let k=0;k<=4;k++) {
    const v=min+(max-min)*k/4, sy=y(v);
    stroke(ctx,[{sx:48,sy},{sx:w-12,sy}],'#dce7ea');
    ctx.fillText(fmt(v),0,sy+4,43);
  }
  for (const [j,s] of series.entries()) {
    ctx.beginPath(); ctx.strokeStyle=colors[j]; ctx.lineWidth=2;
    let start=true;
    s.values.forEach((v,i)=>{
      if (!Number.isFinite(v)) {start=true; return;}
      start ? ctx.moveTo(x(i),y(v)) : ctx.lineTo(x(i),y(v)); start=false;
    });
    ctx.stroke();
  }
  stroke(ctx,[{sx:x(frame),sy:6},{sx:x(frame),sy:h-24}],'#162e38',1.5);
  ctx.fillText('Frame 0',48,h-5); ctx.textAlign='right'; ctx.fillText(last,w-12,h-5);
  readout(frame);
}
const indexAt=e=>{
  if (!hasRows()) return -1;
  const span=e.target.clientWidth-60;
  return span>0?Math.min(last,Math.max(0,Math.round(last*(e.offsetX-48)/span))):0;
};
$('plot').onpointermove=e=>readout(indexAt(e));
$('plot').onpointerleave=()=>readout(frame);
$('plot').onclick=e=>seek(indexAt(e));
function selectSeries(index) {
  const entry=channels[index];
  if (!entry || series.some(s=>s.index===index)) return;
  if (series.length===colors.length) series.pop();
  const values=entry.load();
  let min=Infinity,max=-Infinity;
  for(const v of values) if(Number.isFinite(v)){min=Math.min(min,v); max=Math.max(max,v);}
  series.push({index,label:entry.label,values,min:isFinite(min)?min:0,max:isFinite(max)?max:0});
  legend();
}
function legend() {
  $('channels').replaceChildren(...series.map((s,j)=>{
    const button=document.createElement('button');
    button.textContent=s.label+(series.length>1?'  ×':''); button.style.setProperty('--ink',colors[j]);
    button.disabled=series.length===1; button.onclick=()=>{series.splice(j,1); legend();};
    return button;
  }));
  plot();
}
$('add').onclick=()=>selectSeries($('channel').selectedIndex);

const size=16;
function table() {
  if (!capture) return;
  const selected=$('item').value, query=$('search').value.toLowerCase();
  const selectedMap = selected ? capture.itemMap?.[selected] : null;
  const selectedCols = selected ? new Set(selectedMap ? Object.values(selectedMap) : []) : null;
  const cols=stats.map((_,i)=>i).filter(i=>capture.columns[i].toLowerCase().includes(query)
    && (!selectedCols || selectedCols.has(i)));
  const t=$('data'), summary=active('stats'), length=summary?cols.length:(hasRows()?capture.rows.length:0);
  pageStart=length?Math.min(Math.max(0,pageStart),length-1):0;
  const end=Math.min(length,pageStart+size);
  t.replaceChildren();
  function row(values,tag='td') {
    const tr=t.insertRow();
    for(const value of values) {
      const cell=document.createElement(tag); cell.textContent=value; tr.append(cell);
    }
    return tr;
  }
  row(summary?['Channel','Min','Max','Mean','Std dev','NaN']:['Frame','Time',...cols.map(i=>capture.columns[i])],'th');
  for(let i=pageStart;i<end;i++) {
    if(summary) {
      const s=stats[cols[i]];
      row([s.column,...[s.min,s.max,s.mean,s.std,s.nanCount].map(fmt)]);
    } else {
      const tr=row([i,timeAt(i),...cols.map(c=>fmt(capture.rows[i][c]))]);
      tr.onclick=()=>seek(i); tr.classList.toggle('active',i===frame);
    }
  }
  $('page').textContent=length?(pageStart+1)+'–'+end+' of '+length:(summary?'No matching channels':'No frames in capture');
  $('prev').disabled=!pageStart; $('next').disabled=end>=length;
}
$('prev').onclick=()=>{pageStart=Math.max(0,pageStart-size);table();};
$('next').onclick=()=>{pageStart+=size;table();};
$('search').oninput=$('item').onchange=()=>{pageStart=active('stats')||!hasRows()?0:frame-frame%size;table();};
$('stats').onclick=()=>{toggle('stats');pageStart=0;table();};
function stop() {
  cancelAnimationFrame(timer); timer=null; $('play').textContent='Play';
}
function scrubberTarget(i) {
  if (!rail || !isValidFrame(i)) return null;
  const state = rail.frameStates[i];
  const gap = state === FRAME_STATES.TRACKED ? null : (rail.gaps.find(g => i >= g.startFrame && i <= g.endFrame) ?? null);
  return { kind: 'scrubber', frame: i, state, gap, affectedJoints: rail.frameAffectedJoints[i] ?? [] };
}
function showDiagnostic(target) {
  $('diag').textContent = formatHoverDiagnostic(target, { sampleRate: capture?.sampleRate ?? null }).text;
}
function updateRailHead() {
  const head = $('rail-head');
  if (head && hasRows()) head.style.left = (last > 0 ? (frame / last) * 100 : 0) + '%';
}
function renderStatusRail() {
  const el = $('rail');
  if (!rail || !hasRows()) {
    el.replaceChildren(); $('next-gap').disabled = true; $('next-gap').textContent = 'Next gap'; showDiagnostic(null); return;
  }
  const segs = rail.runs.map(run => {
    const span = document.createElement('span');
    span.className = 'rail-seg';
    span.dataset.state = run.state; span.dataset.start = String(run.startFrame); span.dataset.end = String(run.endFrame);
    span.style.flex = `${run.length} 0 0%`;
    return span;
  });
  const head = document.createElement('span');
  head.id = 'rail-head';
  el.replaceChildren(...segs, head);
  const gapCount = rail.gaps.length;
  $('next-gap').disabled = gapCount === 0;
  $('next-gap').textContent = gapCount ? `Next gap (${gapCount})` : 'Next gap';
  updateRailHead();
}
function railFrameFromEvent(e) {
  if (!hasRows()) return -1;
  const target = e.target?.dataset?.start !== undefined ? e.target : null;
  const w = $('rail').clientWidth;
  if (w > 0 && Number.isFinite(e.clientX) && typeof $('rail').getBoundingClientRect === 'function') {
    const rect = $('rail').getBoundingClientRect();
    if (rect.width > 0) return Math.min(last, Math.max(0, Math.round(last * (e.clientX - rect.left) / rect.width)));
  }
  return target ? Number(target.dataset.start) : frame;
}
$('rail').onpointermove = e => {
  const idx = railFrameFromEvent(e);
  if (isValidFrame(idx)) showDiagnostic(scrubberTarget(idx));
};
$('rail').onpointerleave = () => showDiagnostic(scrubberTarget(frame));
$('rail').onclick = e => { const idx = railFrameFromEvent(e); if (isValidFrame(idx)) seek(idx); };
$('next-gap').onclick = () => {
  if (!rail || !hasRows()) return;
  const target = findNextGapFrame(rail, Math.max(0, frame));
  if (target >= 0) seek(target);
};
function setPlaybackEnabled(enabled) {
  $('frame').disabled=$('jump').disabled=$('play').disabled=!enabled;
  if (!enabled) $('next-gap').disabled = true;
}
function renderEmptyState(message='Capture contains no frames (0 rows).') {
  frame=-1; last=-1; pageStart=0; rail=null; projectedTraces=[]; setPlaybackEnabled(false);
  $('frame').max=$('jump').max='0'; $('frame').value=$('jump').value='0';
  $('time').textContent='No frames'; $('error').textContent=message;
  renderStatusRail(); pose(); plot(); table();
}
function show(i) {
  if (!hasRows()) { renderEmptyState($('error').textContent||'Capture contains no frames (0 rows).'); return; }
  if (!isValidFrame(i)) return;
  frame=i; $('frame').value=$('jump').value=i;
  $('time').textContent=timeAt(i)+' / '+timeAt(last); updateRailHead(); showDiagnostic(scrubberTarget(i)); pose(); plot();
}
function seek(i) {
  stop();
  if (!hasRows()) { renderEmptyState($('error').textContent||'Capture contains no frames (0 rows).'); return; }
  show(Number.isFinite(i)?Math.min(last,Math.max(0,Math.round(i))):0);
  if(!active('stats')) {pageStart=frame-frame%size; table();}
}
$('frame').oninput=$('jump').onchange=e=>seek(+e.target.value);
$('play').onclick=()=>{
  if(!hasRows() || last<=0) return stop();
  if(timer!=null) return seek(frame);
  let previous=performance.now(), cursor=frame===last?0:frame;
  function tick(now) {
    cursor+=Math.max(0,now-previous)*capture.playbackRate*Number($('rate').value)/1000; previous=now;
    if(cursor>=last) return seek(last);
    show(Math.floor(cursor)); timer=requestAnimationFrame(tick);
  }
  $('play').textContent='Pause'; timer=requestAnimationFrame(tick);
};
function load(text,source) {
  stop();
  const data=parseRW3(text), report=computeIntegrity(data);
  capture=data; stats=computeChannelStats(data); rail=classifyCaptureStatusRail(data);
  // Express positions in centimetres for the core camera's near plane.
  data.scale=(data.unitScaleMeters??0.01)*100;
  const stride=Math.max(1,Math.floor(data.rows.length/60));
  const scaled={...data,rows:data.rows.filter((_,i)=>i%stride===0).map(row=>row.map(n=>n*data.scale))};
  bounds=computeBounds(scaled);
  $('summary').textContent=[source,report.ok?'Checks passed':'Check header or rows',
    report.observedRows+' frames ('+(report.declaredSamples??'?')+' declared)',
    report.observedCols+' columns ('+(report.expectedCols??'?')+' expected)',
    report.malformedRows+' malformed',data.playbackRate+' Hz'+(data.sampleRateAssumed?' assumed':''),
    data.units??'Unknown units',data.duplicateColumns?'Duplicate columns':''].filter(Boolean).join('  ·  ');
  last=data.rows.length-1; frame=hasRows(data)?0:-1; pageStart=0; series=[]; channels.length=0;
  $('stats').ariaPressed='false'; $('search').value='';
  $('item').replaceChildren(new Option('All items',''),...data.items.map(name=>new Option(name,name)));
  data.columns.forEach((label,c)=>channels.push({label,load:()=>data.rows.map(row=>row[c])}));
  if(data.sampleRate && data.unitScaleMeters) for (const item of data.items) {
    const entry=data.itemMap?.[item];
    if(entry && xyz.every(k=>k in entry)) channels.push({label:item+' speed (m/s)',load:()=>computeSpeedSeries(data,item)});
  }
  $('channel').replaceChildren(...channels.map(s=>new Option(s.label)));
  if (!hasRows(data)) {
    $('channels').replaceChildren(); preset(0); renderEmptyState('Capture contains no frames (0 rows).'); return;
  }
  $('error').textContent=''; setPlaybackEnabled(true); $('frame').max=$('jump').max=last; renderStatusRail();
  const speed=channels.findIndex(s=>s.label==='Club speed (m/s)');
  $('channel').selectedIndex=Math.max(0,speed);
  selectSeries($('channel').selectedIndex);
  if(speed>=0) {
    const hand=channels.findIndex(s=>s.label==='LHand speed (m/s)');
    if(hand>=0) selectSeries(hand);
  }
  preset(0); seek(source==='Synthetic demo'?128:0);
}
async function openFile(file) {
  if(!file) return;
  const request=++generation;
  try {
    const text=await file.text();
    if(request===generation) load(text,'Local file');
  } catch {if(request===generation) $('error').textContent='Cannot open this RW3 file. Showing the previous capture.';}
}
$('open').onclick=()=>$('file').click();
$('file').onchange=e=>{openFile(e.target.files[0]); e.target.value='';};
document.ondragover=e=>e.preventDefault();
document.ondrop=e=>{e.preventDefault(); openFile(e.dataTransfer.files[0]);};
$('demo').onclick=()=>{generation++;load(generateDemoRW3(),'Synthetic demo');};
function save(name,content,type='text/csv') {
  const a=document.createElement('a');
  a.download=name; a.href=URL.createObjectURL(new Blob([content],{type}));
  a.click(); setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}
$('full').onclick=()=>{ if (capture) save('samples.csv',buildFullCsv(capture)); };
$('subset').onclick=()=>{ if (capture && series.length) save('channels.csv',buildPlottedCsv(capture,series)); };
$('meta').onclick=()=>{ if (capture) save('metadata.json',JSON.stringify(buildMetadataPayload(capture),null,2),'application/json'); };
window.onresize=()=>{pose();plot();};
$('demo').click();
