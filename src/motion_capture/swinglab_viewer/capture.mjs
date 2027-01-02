import {parseRW3,unitScaleToMeters} from '../rw3_viewer/core.mjs';

// Intel C3D header, linked parameter records and packed fourth-channel validity
// recovered from the December SwingLab page. Keep the full point table.
export const C3D_MAX_BYTES = 32 * 1024 * 1024;

/** One Intel reader for canonical fitting and the five-channel trace adapter. */
export function parseC3D(input) {
  const buffer = ArrayBuffer.isView(input)
    ? input.buffer.slice(input.byteOffset,input.byteOffset+input.byteLength) : input;
  if (buffer.byteLength > C3D_MAX_BYTES) throw Error('C3D exceeds 32 MiB.');
  return c3d(buffer,true);
}

function c3d(buffer,trace=false){
  const d=new DataView(buffer), bytes=new Uint8Array(buffer), u=i=>d.getUint16(i,true);
  if(bytes.length<512)throw Error('Truncated C3D');
  const start=(bytes[0]-1)*512;
  let end=(u(16)-1)*512;
  if (end<0) end=start+bytes[start+2]*512;
  if(start<512||bytes[start+3]!==84||end<=start||end>bytes.length)throw Error('Invalid or unsupported Intel C3D processor');
  const bounds=(i,n,limit=end)=>{if(!Number.isSafeInteger(n)||i<start||i+n>limit)throw Error('Invalid C3D parameters');};
  const groups={}, records=[], decode=(i,n)=>new TextDecoder().decode(bytes.subarray(i,i+n)).replaceAll('\0','').trim();
  for(let i=start+4;i<end&&d.getInt8(i);){
    bounds(i,2);
    const n=Math.abs(d.getInt8(i)), id=d.getInt8(i+1), name=decode(i+2,n).toUpperCase(), j=i+2+n;
    bounds(i+2,n+2);
    const next=u(j),limit=next?j+next:end;
    if(limit<j+2||limit>end)throw Error('Invalid C3D parameters');
    if(id<0)groups[-id]=name;else records.push([id,name,j+2,limit]);
    if(!next)break;
    i=limit;
  }
  const labels=[], params=new Map(), meta={};
  let units='mm', frames=u(8)-u(6)+1;
  for(const [id,name,p,limit] of records){
    bounds(p,2,limit);
    const type=d.getInt8(p),dimensions=bytes[p+1],a=p+2+dimensions;
    bounds(p+2,dimensions,limit);
    let length=Math.abs(type);
    if(![-1,1,2,4].includes(type))throw Error('Invalid C3D parameters');
    for(let i=0;i<dimensions;i++)length*=bytes[p+2+i];
    bounds(a,length,limit);
    if(!dimensions && (type===2||type===4))
      params.set(groups[id]+':'+name,type===2?u(a):d.getFloat32(a,true));
    if(groups[id]!=='POINT')continue;
    const width=dimensions?bytes[p+2]:0;
    if((name==='X_SCREEN'||name==='Y_SCREEN')&&type===-1)meta[name]=decode(a,width);
    if(name==='UNITS'){if(type!==-1||dimensions<1)throw Error('Invalid C3D parameters');units=decode(a,width)||'mm';}
    if(name==='LONG_FRAMES'){if(type!==4||length<4)throw Error('Invalid C3D parameters');bounds(a,4,limit);frames=d.getFloat32(a,true);}
    if(/^LABELS\d*$/.test(name)&&type===-1&&dimensions===2)
      for(let i=0;i<bytes[p+3];i++)labels.push(decode(a+width*i,width));
  }
  const count=params.get('POINT:USED')??u(2),scale=params.get('POINT:SCALE')??d.getFloat32(12,true);
  const playbackRate=params.get('POINT:RATE')??d.getFloat32(20,true);
  const block=params.get('POINT:DATA_START')??u(16), data=(block-1)*512;
  if(!params.has('POINT:LONG_FRAMES'))frames=params.get('POINT:FRAMES')??frames;
  const channels=params.get('ANALOG:USED')??0;
  const analog=channels?channels*params.get('ANALOG:RATE')/playbackRate:u(4);
  if(!Number.isInteger(analog)||analog<0)throw Error('Invalid C3D analog rate');
  const size=scale<0?4:2,stride=(4*count+analog)*size;
  if(!count||!Number.isFinite(scale)||!scale||!Number.isSafeInteger(frames)||frames<1||
     data<end||data+frames*stride>bytes.length)throw Error('Invalid or truncated C3D frames');
  const items=Array.from({length:count},(_,i)=>labels[i]||'M'+i);
  const unitScaleMeters=unitScaleToMeters(units), itemMap=Object.create(null),columns=[];
  if(trace){
    if(!unitScaleMeters||!Number.isFinite(playbackRate)||playbackRate<=0)throw Error('Missing C3D units or rate');
    if(new Set(items).size!==count||labels.length<count||labels.slice(0,count).some(x=>!x))
      throw Error('Missing or duplicate C3D labels');
    for(const item of items){
      itemMap[item]=Object.create(null);
      for(const key of ['X','Y','Z','Residual','CameraMask'])
        itemMap[item][key]=columns.push(item+'|'+key)-1;
    }
  }
  const read=i=>size===4?d.getFloat32(i,true):d.getInt16(i,true);
  const width=trace?5:3;
  const rows=Array.from({length:frames},(_,f)=>{
    const row=new Float64Array(width*count), offset=data+stride*f;
    for(let i=0;i<count;i++){
      const a=offset+4*i*size,word=read(a+3*size),base=width*i;
      if(!Number.isFinite(word)||word>65535)throw Error('Invalid C3D residual');
      for(let k=0;k<3;k++)row[base+k]=word>=0?read(a+k*size)*(size===4?1:scale):NaN;
      if(trace){
        const packed=word%2===0.5?Math.floor(word):Math.round(word);
        row[base+3]=word<0?-1:(packed&255)*Math.abs(scale);
        row[base+4]=word<0?0:(packed>>8)&255;
      }
    }
    if(size===4)for(let i=4*count;i<4*count+analog;i++)
      if(!Number.isFinite(read(offset+i*size)))throw Error('Invalid C3D analog sample');
    return row;
  });
  const capture={items,rows,unitScaleMeters,playbackRate};
  return trace?{...capture,itemMap,columns,meta,units,sampleRate:playbackRate,
    declaredSamples:frames,declaredItems:count,declaredSubitems:width,malformedRows:0,duplicateColumns:false}:capture;
}

const mean=(...ps)=>ps.length&&ps.every(Boolean)?ps[0].map((_,k)=>ps.reduce((s,p)=>s+p[k],0)/ps.length):undefined;
// Cluster suffixes identify individual markers, not separate subjects.
export const markerKey = item => item.toLowerCase().replace(/^(?!marker_).*:/,'');
const clubTipPattern = /^(club|club_?head|clubtip|club3|wep3|golf_club_(heel|toe.*)|marker_2:.*)$/;
const clubShaftPattern = /^(club_?shaft|clubmid|club2|wep2|marker_3:.*)$/;
const clubGripPattern = /^(club_?butt|club_?grip|wep1|club1)$/;
export function isArmOrClub(item) {
  const key = markerKey(item);
  if ([clubTipPattern,clubShaftPattern,clubGripPattern].some(re=>re.test(key))) return true;
  return /^(?:[lr](?:sho|shoulder(?:top|back)?|acr|upa|upb|uprarm|upperarm|uarmhigh|elb|elbow(?:in|out)?|frm|forearm|wra|wrb|wrist(?:top)?|hand|fin|thb)|(?:left|right)(?:shoulder|elbow|wrist|palm|hand)|clubface|shaft(?:grip|mid|tip)?|grip|hosel)$/.test(key.replace(/[^a-z0-9]/g,''));
}
export function digitizedPoints(p,at,s,a){
    const x=at('X'),y=at('Y'),z=x.map((_,j)=>x[(j+1)%3]*y[(j+2)%3]-x[(j+2)%3]*y[(j+1)%3]);
    if(!(Math.hypot(...z)>.5))return;
    return Array.from({length:Math.floor(a.length/6)},(_,j)=>{
      const [u,v,w]=a.slice(j*6+3,j*6+6);
      return p.map((t,k)=>t+s*(u*x[k]+v*y[k]+w*z[k]));
    });
}
function landmarks(data,row){
  const {items,itemMap,extraSections,unitScaleMeters:s}=data;
  const points=Object.create(null), local={}, digit=extraSections?.['Digitize Points'];
  items.forEach((item,i)=>{
    const m=itemMap?.[item], at=k=>m?['x','y','z'].map(c=>row[m[k+c]]):null;
    const p=(m?[row[m.X],row[m.Y],row[m.Z]]:Array.from(row.slice(i*3,i*3+3))).map(x=>x*s);
    if(!p.every(Number.isFinite))return;
    const key=markerKey(item);
    points[key]=p;
    if(!digit?.[i])return;
    local[key]=digitizedPoints(p,at,s,digit[i].trim().split(/\s+/).map(Number));
  });
  const find=re=>mean(...Object.keys(points).filter(k=>re.test(k)).map(k=>points[k]));
  const surfaceMarkers={};
  function surface(key,names){
    const present=names.filter(name=>points[name.toLowerCase()]);
    if(!present.length)return;
    surfaceMarkers[key]=present;
    return mean(...present.map(name=>points[name.toLowerCase()]));
  }
  const result={Hip:mean(local.pelvis?.[0],local.pelvis?.[1])||surface('Hip',['WaistLeft','WaistRight','WaistLBack','WaistRBack'])||find(/^(pelvis|waist.*|[lr][fb]wt|[lr][ap]si|left_hip|right_hip)$/),
    Head:surface('Head',['HeadTop','HeadFront','HeadSide'])||find(/^(head.*|top_head|[lr][fb]hd)$/)};
  for(const side of ['l','r']){
    const word=side==='l'?'left':'right', shin=local[side+'shin'],hand=local[side+'hand'],arm=local[side+'uprarm'];
    const prefix=side.toUpperCase();
    const get=(short,long)=>find(new RegExp('^('+side+'('+short+')|'+word+'_'+long+')$'));
    result[prefix+'S']=local.uprbody?.[side==='l'?0:1]||surface(prefix+'S',[prefix+'ShoulderTop',prefix+'ShoulderBack'])||get('sho','shoulder');
    result[prefix+'E']=mean(arm?.[0],arm?.[1])||surface(prefix+'E',[prefix+'ElbowOut'])||get('elb','elbow')||surface(prefix+'E',[prefix+'UprArm']);
    result[prefix+'W']=mean(hand?.[0],hand?.[1])||mean(points[side+'wra'],points[side+'wrb'])||surface(prefix+'W',[prefix+'WristTop'])||get('wra|wrb','wrist')||points[side+'hand']||get('fin','palm');
    result['tibia_'+side]=mean(shin?.[0],shin?.[1])||get('kne|kneeout|shin','knee');
    result['talus_'+side]=mean(shin?.[2],shin?.[3])||get('ank|ankleout|foot','ankle');
    result['toes_'+side]=get('toe|toein|toeout','toe');
  }
  const c=local.club;
  result.Clubhead=mean(c?.[2],c?.[3],c?.[4],c?.[5])||find(clubTipPattern);
  const face=c?.slice(2,5)||[points.golf_club_heel,points.golf_club_toe_top,points.golf_club_toe_bottom];
  if(face.length===3&&face.every(Boolean)) [result.cornerA,result.cornerB,result.cornerC]=face;
  result.Grip=c?.[0]||find(clubGripPattern);
  const frame=Object.fromEntries(Object.entries(result).filter(([,v])=>v?.every(Number.isFinite)));
  // Keep the enumerable point table compatible with consumers iterating XYZ triples.
  return Object.defineProperty(frame,'surfaceMarkers',{value:surfaceMarkers});
}

export function readCapture(buffer){
  if(buffer.byteLength>64*1024*1024)throw Error('File too large');
  const bytes=new Uint8Array(buffer);
  const data=bytes[0]!==91&&bytes[1]===80?c3d(buffer):parseRW3(new TextDecoder().decode(buffer));
  if(!data.unitScaleMeters||!Number.isFinite(data.playbackRate)||!(data.playbackRate>0))throw Error('Missing units or rate');
  return {data,frames:data.rows.map(row=>landmarks(data,row))};
}
