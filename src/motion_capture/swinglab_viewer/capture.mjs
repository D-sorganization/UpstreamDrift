import {parseRW3,unitScaleToMeters} from '../rw3_viewer/core.mjs';

// Intel C3D header, linked parameter records and packed fourth-channel validity
// recovered from the December SwingLab page. Keep the full point table.
function c3d(buffer){
  const d=new DataView(buffer), bytes=new Uint8Array(buffer), u=i=>d.getUint16(i,true);
  if(bytes.length<512)throw Error('Truncated C3D');
  const start=(bytes[0]-1)*512, end=(u(16)-1)*512;
  if(start<512||bytes[start+3]!==84||end<=start||end>bytes.length)throw Error('Invalid or unsupported C3D');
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
  const labels=[];
  let units='mm', frames=u(8)-u(6)+1;
  for(const [id,name,p,limit] of records){
    bounds(p,2,limit);
    const type=d.getInt8(p),dimensions=bytes[p+1],a=p+2+dimensions;
    bounds(p+2,dimensions,limit);
    let length=Math.abs(type);
    if(![-1,1,2,4].includes(type))throw Error('Invalid C3D parameters');
    for(let i=0;i<dimensions;i++)length*=bytes[p+2+i];
    bounds(a,length,limit);
    if(groups[id]!=='POINT')continue;
    const width=dimensions?bytes[p+2]:0;
    if(name==='UNITS'){if(type!==-1||dimensions<1)throw Error('Invalid C3D parameters');units=decode(a,width)||'mm';}
    if(name==='LONG_FRAMES'){if(type!==4||length<4)throw Error('Invalid C3D parameters');bounds(a,4,limit);frames=d.getFloat32(a,true);}
    if(/^LABELS\d*$/.test(name)&&type===-1&&dimensions===2)
      for(let i=0;i<bytes[p+3];i++)labels.push(decode(a+width*i,width));
  }
  const count=u(2),scale=d.getFloat32(12,true),size=scale<0?4:2,stride=(4*count+u(4))*size;
  if(!count||!Number.isFinite(scale)||!scale||!Number.isSafeInteger(frames)||frames<1||end+frames*stride>bytes.length)throw Error('Invalid C3D frames');
  const read=i=>size===4?d.getFloat32(i,true):d.getInt16(i,true);
  const rows=Array.from({length:frames},(_,f)=>{
    const row=new Float64Array(3*count);
    for(let i=0;i<count;i++){
      const a=end+stride*f+4*i*size,valid=read(a+3*size)>=0;
      for(let k=0;k<3;k++)row[3*i+k]=valid?read(a+k*size)*(size===4?1:scale):NaN;
    }
    return row;
  });
  return {items:Array.from({length:count},(_,i)=>labels[i]||'M'+i),rows,unitScaleMeters:unitScaleToMeters(units),playbackRate:d.getFloat32(20,true)};
}

const mean=(...ps)=>ps.length&&ps.every(Boolean)?ps[0].map((_,k)=>ps.reduce((s,p)=>s+p[k],0)/ps.length):undefined;
function landmarks(data,row){
  const {items,itemMap,extraSections,unitScaleMeters:s}=data;
  const points=Object.create(null), local={}, digit=extraSections?.['Digitize Points'];
  items.forEach((item,i)=>{
    const m=itemMap?.[item], at=k=>m?['x','y','z'].map(c=>row[m[k+c]]):null;
    const p=(m?[row[m.X],row[m.Y],row[m.Z]]:Array.from(row.slice(i*3,i*3+3))).map(x=>x*s);
    if(!p.every(Number.isFinite))return;
    const key=item.toLowerCase().replace(/^(?!marker_).*:/,'');
    points[key]=p;
    if(!digit?.[i])return;
    const x=at('X'),y=at('Y'),z=x.map((_,j)=>x[(j+1)%3]*y[(j+2)%3]-x[(j+2)%3]*y[(j+1)%3]);
    if(!(Math.hypot(...z)>.5))return;
    const a=digit[i].trim().split(/\s+/).map(Number);
    local[key]=Array.from({length:Math.floor(a.length/6)},(_,j)=>{
      const [u,v,w]=a.slice(j*6+3,j*6+6);
      return p.map((t,k)=>t+s*(u*x[k]+v*y[k]+w*z[k]));
    });
  });
  const find=re=>mean(...Object.keys(points).filter(k=>re.test(k)).map(k=>points[k]));
  const result={Hip:mean(local.pelvis?.[0],local.pelvis?.[1])||find(/^(pelvis|waist.*|[lr][fb]wt|[lr][ap]si|left_hip|right_hip)$/),
    Head:find(/^(head.*|top_head|[lr][fb]hd)$/)};
  for(const side of ['l','r']){
    const word=side==='l'?'left':'right', shin=local[side+'shin'],hand=local[side+'hand'],arm=local[side+'uprarm'];
    const get=(short,long)=>find(new RegExp('^('+side+'('+short+')|'+word+'_'+long+')$'));
    result[side.toUpperCase()+'S']=local.uprbody?.[side==='l'?0:1]||get('sho|shouldertop','shoulder');
    result[side.toUpperCase()+'E']=mean(arm?.[0],arm?.[1])||get('elb|elbowout|uprarm','elbow');
    result[side.toUpperCase()+'W']=mean(hand?.[0],hand?.[1])||get('wra|wrb|wristtop|hand','wrist')||get('fin','palm');
    result['tibia_'+side]=mean(shin?.[0],shin?.[1])||get('kne|kneeout|shin','knee');
    result['talus_'+side]=mean(shin?.[2],shin?.[3])||get('ank|ankleout|foot','ankle');
    result['toes_'+side]=get('toe|toein|toeout','toe');
  }
  const c=local.club;
  result.Clubhead=mean(c?.[2],c?.[3],c?.[4],c?.[5])||find(/^(club|club_?head|clubtip|club3|wep3|golf_club_(heel|toe.*)|marker_2:.*)$/);
  const wrist=mean(result.LW,result.RW)||result.LW||result.RW;
  const shaft=find(/^(club_?shaft|clubmid|club2|wep2|marker_3:.*)$/);
  if(shaft&&wrist&&(!result.Clubhead||points['marker_3:3:1'])){
    const distance=p=>Math.hypot(...p.map((x,i)=>x-wrist[i]));
    const tip=[shaft,result.Clubhead].filter(Boolean).sort((a,b)=>distance(b)-distance(a))[0];
    result.Clubhead=tip.map((x,i)=>wrist[i]+(x-wrist[i])*1.08/Math.max(.001,distance(tip)));
  }
  const face=c?.slice(2,5)||[points.golf_club_heel,points.golf_club_toe_top,points.golf_club_toe_bottom];
  if(face.length===3&&face.every(Boolean)) [result.cornerA,result.cornerB,result.cornerC]=face;
  result.Grip=c?.[0]||find(/^(clubbutt|club_?grip|wep1|club1)$/);
  return Object.fromEntries(Object.entries(result).filter(([,v])=>v?.every(Number.isFinite)));
}

export function readCapture(buffer){
  if(buffer.byteLength>64*1024*1024)throw Error('File too large');
  const bytes=new Uint8Array(buffer);
  const data=bytes[0]!==91&&bytes[1]===80?c3d(buffer):parseRW3(new TextDecoder().decode(buffer));
  if(!data.unitScaleMeters||!Number.isFinite(data.playbackRate)||!(data.playbackRate>0))throw Error('Missing units or rate');
  return {data,frames:data.rows.map(row=>landmarks(data,row))};
}
