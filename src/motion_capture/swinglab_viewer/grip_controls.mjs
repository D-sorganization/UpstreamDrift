/** User settings affect the primary fitted golfer only. Source measurements remain unchanged. */
let gripSettings=defaultGrip();
function refreshGrip(){
  if(!$('gripPanel').open || !mixer.active)return;
  const frames=swing.sync?.frames;
  const events=[0,6].map(i=>swing.studio.faceAt(frames?.[i]));
  const describe=(face,i)=>face?.angle==null?'unavailable':face.angle.toFixed(1)+'° (frame '+frames[i]+')';
  const origin=gripSettings.lead||gripSettings.trail||gripSettings.club?'Computed · adjusted by user':'Computed · inferred from fit';
  $('gripEvents').value=origin+' · '+(swing.axes?'Confirmed target':'Display +X target')+
    ' · Source pins / guides · Address '+describe(events[0],0)+' · Impact '+describe(events[1],6);
  $('squareFace').disabled=events[0]?.roll==null;
}
function setupGrip(){
  const lead=$('leadGrip'),trail=$('trailGrip'),roll=$('clubRoll'),message=$('gripMessage');
  for(const input of [lead,trail]){
    for(const [title,value] of [['Weak −15°',-15],['Native 0°',0],['Strong +15°',15]])
      input.add(new Option(title,value));
  }
  function sync(){
    for(const [input,value] of [[lead,gripSettings.lead],[trail,gripSettings.trail]]){
      input.value=value;
      if(!input.value)input.add(new Option(value+'°',value,true,true));
    }
    roll.value=gripSettings.club;
    $('rollValue').value=gripSettings.club.toFixed(1)+'°';
  }
  function apply(settings,note=''){
    gripSettings=validateGrip(settings);
    sync(); message.textContent=note;
    show(swing.frame); refreshGrip();
  }
  sync();
  lead.onchange=trail.onchange=roll.oninput=()=>apply({version:1,lead:+lead.value,trail:+trail.value,club:+roll.value});
  $('squareFace').onclick=()=>{
    const frame=swing.sync?.frames[0];
    let best=gripSettings,face=swing.studio.faceAt(frame);
    // Refitting can move the shaft. Retain only improvements after each bounded correction.
    for(let i=0;i<6 && face?.roll!=null && Math.abs(face.angle)>.05;i++){
      const club=((best.club+face.roll+540)%360)-180;
      const trial={...best,club},next=swing.studio.faceAt(frame,trial);
      if(next?.angle==null || Math.abs(next.angle)>=Math.abs(face.angle))break;
      best=trial;face=next;
    }
    apply(best,face?.angle!=null && Math.abs(face.angle)<=.05?'Square within 0.05°.':'Residual remains · see address.');
  };
  for(const [id,action] of Object.entries({
    saveGrip:()=>{saveGrip(localStorage,gripSettings);message.textContent='Saved locally.';},
    reloadGrip:()=>apply(reloadGrip(localStorage),'Reloaded.'),
    resetGrip:()=>{apply(defaultGrip());resetGrip(localStorage);message.textContent='Native grip restored.';}
  }))$(id).onclick=()=>{try{action();}catch(error){message.textContent=error.message;}};
}
