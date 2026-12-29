// Static envelopes are real clip summaries. Only one live SVG consumes the
// transport's audio samples; a signal frame never redraws the music cloud.
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const ns='http://www.w3.org/2000/svg';
const STAR='M0-9 2.65-3.1 9.5-2.9 4.1 1.45 5.7 8 0 4.35-5.7 8-4.1 1.45-9.5-2.9-2.65-3.1Z';
function element(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text)e.textContent=text;return e;}
function icon(kind){
  const svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','-12 -12 24 24');svg.setAttribute('aria-hidden','true');
  if(kind==='star'){const p=document.createElementNS(ns,'path');p.setAttribute('d',STAR);svg.append(p);}
  else{const c=document.createElementNS(ns,'circle');c.setAttribute('r',8);const p=document.createElementNS(ns,'path');p.setAttribute('d','M0-1v6M0-5v.1');svg.append(c,p);}
  return svg;
}

export function createWaveformStore({base,indexFor,count,background,version}){
  let manifest, packed, lookup;
  async function backgroundPeaks(){
    if(!lookup)lookup=new Map(background().map((idx,i)=>[idx,i]));
    if(!packed)packed=fetch(new URL('background.bin?v='+version(),base)).then(async r=>{
      if(!r.ok)return null;
      const bytes=new Uint8Array(await r.arrayBuffer());
      return bytes.length===lookup.size*64?bytes:null;
    }).catch(()=>null);
    return packed;
  }
  const shards=new Map();
  async function shard(i,m){
    if(!shards.has(i)){
      const promise=fetch(new URL(`${i}.bin?v=${m.version}`,base)).then(async r=>{
        if(!r.ok)throw Error('Waveform unavailable');const bytes=new Uint8Array(await r.arrayBuffer());
        if(bytes.length!==Math.min(m.shard_size,m.count-i*m.shard_size)*m.bins)throw Error('Invalid waveform shard');return bytes;
      }).catch(e=>{shards.delete(i);throw e;});shards.set(i,promise);
    }
    return shards.get(i);
  }
  return async (ids,deliver=()=>{})=>{
    manifest||=fetch(new URL('manifest.json',base),{cache:'no-cache'}).then(r=>{if(!r.ok)throw Error('Waveforms unavailable');return r.json();}).catch(e=>{manifest=null;throw e;});
    const m=await manifest;if(m.format!==1||m.bins!==64||m.count!==count())throw Error('Waveforms do not match this catalog');
    const groups=new Map(),output=new Map();
    const shared=background?await backgroundPeaks():null;
    for(const id of ids){
      const i=indexFor(id);if(!Number.isInteger(i))continue;
      const row=shared?lookup.get(i):undefined;
      if(row!==undefined){
        output.set(id,shared.subarray(row*64,(row+1)*64));
        continue;
      }
      const s=Math.floor(i/m.shard_size);
      if(!groups.has(s))groups.set(s,[]);
      groups.get(s).push([id,i]);
    }
    deliver(output);
    const queue=[...groups];
    // Bound the network fan-out when a new viewport crosses many catalog shards.
    await Promise.all(Array.from({length:Math.min(6,queue.length)},async()=>{while(queue.length){const[s,rows]=queue.shift(),bytes=await shard(s,m).catch(()=>null);
      if(!bytes)continue;
      const batch=new Map();
      for(const[id,i]of rows){
        const offset=i%m.shard_size*m.bins;
        const values=bytes.subarray(offset,offset+m.bins);
        output.set(id,values);batch.set(id,values);
      }
      deliver(batch);}}));
    return output;
  };
}

export function createWaveformLayer({stage,points,loadPeaks,play,inspect,chooseSeed,trackFor,schedule}){
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  const layer=element('div','music-waveforms');layer.id='music-waveforms';layer.dataset.loading='0';stage.append(layer);
  const glyphs=new Map(),peaks=new Map(),pending=new Set(),failed=new Map();
  let placementTimer,selected=null,playing=null,hovered=null,requestTimer=0,selectionTime=-Infinity,frameTime=0,liveLevels=null,reveal=0,revealTime=0,hitGrid=new Map();
  const queue=new Set();
  function request(ids){
    for(const id of ids)if(!peaks.has(id)&&!pending.has(id)&&(failed.get(id)||0)<performance.now()){pending.add(id);queue.add(id);}
    layer.dataset.loading=pending.size;
    if(!queue.size||requestTimer)return;
    requestTimer=setTimeout(async()=>{
      requestTimer=0;const ids=[...queue];queue.clear();
      try{
        await loadPeaks(ids,batch=>{
          for(const[id,data]of batch)if(data.length===64)peaks.set(id,data);
          selectionTime=-Infinity;schedule();
        });
        for(const id of ids)if(!peaks.has(id))failed.set(id,performance.now()+15000);
      }
      catch{for(const id of ids)failed.set(id,performance.now()+15000);}
      finally{for(const id of ids)pending.delete(id);layer.dataset.loading=pending.size;selectionTime=-Infinity;schedule();}
    },24);
  }
  function select(id){selected=id;selectionTime=-Infinity;schedule();}
  function activate(id){const p=points.get(id);if(!p)return;select(id);play(trackFor(p));}
  function showInfo(id){select(id);inspect(id);}
  function mount(p,g){
    const root=element('div','music-wave');root.dataset.track=p.id;
    const button=element('button','wave-play');button.type='button';button.title=`Play / pause ${p.title}`;
    // Pointer gestures are resolved by the map, so a drag/pinch cannot play.
    button.onclick=e=>{e.stopPropagation();if(e.detail===0)activate(p.id);};
    const live=document.createElementNS(ns,'svg');live.classList.add('wave-live');live.setAttribute('viewBox','0 0 100 32');live.setAttribute('aria-hidden','true');
    const bars=[];button.append(live);
    const badge=element('span','wave-seed');badge.append(icon('star'));badge.title='Starting song';button.append(badge);
    const label=element('div','wave-label');label.append(element('strong',null,p.title),element('span',null,p.artist));
    const actions=element('div','wave-actions'),info=element('button','wave-action wave-info'),star=element('button','wave-action wave-star');
    info.type=star.type='button';info.setAttribute('aria-label',`Show details for ${p.title}`);info.title='Track details';info.append(icon('info'));
    star.setAttribute('aria-label',`Use ${p.title} as starting song`);star.title='Use as starting song';star.append(icon('star'));
    info.onclick=e=>{e.stopPropagation();showInfo(p.id);};star.onclick=e=>{e.stopPropagation();const current=points.get(p.id);if(current&&current.kind!=='seed')chooseSeed(trackFor(current));};
    actions.append(info,star);root.append(button,label,actions);layer.append(root);
    root.onpointerenter=e=>{if(e.pointerType==='mouse')hover(p.id);};root.onpointerleave=e=>{if(e.pointerType==='mouse')hover(null);};
    return Object.assign(g,{root,button,badge,live,bars,star});
  }
  function hover(id){if(hovered!==id){hovered=id;selectionTime=-Infinity;schedule();}}
  function liveShape(g,levels){
    if(!g.root)mount(points.get(g.id),g);
    if(!g.bars.length)for(let i=0;i<25;i++){const line=document.createElementNS(ns,'line');line.setAttribute('x1',2+i*4);line.setAttribute('x2',2+i*4);g.live.append(line);g.bars.push(line);}
    for(let i=0;i<25;i++){const h=3+g.base[i]**2*18+levels[i]*9;g.bars[i].setAttribute('y1',((32-h)/2).toFixed(2));g.bars[i].setAttribute('y2',((32+h)/2).toFixed(2));}
  }
  document.addEventListener('music-lenses-playback',({detail})=>{
    const previous=playing;playing=detail.playing?detail.id:null;if(detail.playing&&detail.id!==previous)select(detail.id);
    liveLevels=null;schedule();
  });
  document.addEventListener('music-lenses-signal',({detail})=>{
    if(detail.id!==playing)return;const first=!liveLevels;liveLevels=detail.levels;
    const g=glyphs.get(playing);if(g&&g.reveal>.01){liveShape(g,liveLevels);g.root.dataset.live='true';}
    if(first)schedule(); // One handoff repaint removes the frozen shape under the live SVG.
  });
  // Measure clearance in map coordinates once per projection. Translation
  // leaves it unchanged and the camera applies one scale to both axes.
  function layout(scale){
    const cells=new Map(),size=24/scale;
    for(const p of points.values()){
      const key=Math.floor(p.x/size)+4096*Math.floor(2*p.y/size);
      if(!cells.has(key))cells.set(key,[]);
      cells.get(key).push(p);
      p.cell=key;
      p.room=0;
    }
    // Give the seed and results first pick. Reserve room for both waveforms
    // and dots. The width limit is stable across pan and zoom.
    const order=[...points.values()].sort((a,b)=>priority(a)-priority(b));
    function priority(p){return p.kind==='seed'?0:p.kind==='result'?1:2}
    for(const p of order){
      let room=size;
      for(let x=-1;x<=1;x++)for(let y=-1;y<=1;y++){
        const bucket=cells.get(p.cell+x+4096*y);
        if(!bucket)continue;
        for(const q of bucket){
          if(q===p)continue;
          const distance=Math.max(Math.abs(p.x-q.x),2*Math.abs(p.y-q.y));
          room=Math.min(room,1.52*distance,1.84*distance-q.room);
        }
      }
      p.room=Math.max(0,room);
    }
  }
  function update(now,{zoom,scale,width,height,transitioning}){
    frameTime=now;
    const targetReveal=clamp((zoom-1.35)/.48,0,1),dt=revealTime?Math.min(50,now-revealTime):16;revealTime=now;
    reveal=reduced.matches?targetReveal:reveal+(targetReveal-reveal)*(1-Math.exp(-dt/65));
    if(Math.abs(targetReveal-reveal)<.002)reveal=targetReveal;else schedule();
    const detail=clamp((zoom-1.4)/4,0,1);
    const waveWidth=34+detail*(width<700?44:66);
    const pixels=scale*zoom;
    const minimum=width<700?22:28;
    layer.dataset.reveal=reveal.toFixed(3);layer.dataset.selected=selected||'';
    if(!reveal&&!glyphs.size){layer.dataset.count='0';return;}
    for(const p of points.values())p.waveReveal=0;
    if(now-selectionTime>=80){
      selectionTime=now;
      const occupied=[],chosen=new Set(),labels=new Set(),candidates=[];
      let inView=0;
      if(reveal>0)for(const p of points.values()){
        const pos=p.screen;
        if(!pos||pos.x<0||pos.x>width||pos.y<56||pos.y>height-135)continue;
        inView++;
        const special=p.id===selected||p.id===playing||p.id===hovered;
        if(!special&&(p.room*pixels<minimum||transitioning))continue;
        chosen.add(p.id);
        if(special||detail>.4&&p.room*pixels>=32)candidates.push(p);
      }
      layer.dataset.viewportCount=inView;
      const priority=p=>p.id===selected?0:p.id===playing?1:p.id===hovered?2:p.kind==='seed'?3:p.kind==='result'?4:glyphs.get(p.id)?.root?5:6;
      candidates.sort((a,b)=>priority(a)-priority(b));
      if(candidates.length){
        const rect=stage.getBoundingClientRect();
        for(const e of document.querySelectorAll('.canvas-key,.floating-controls,.top-left-tools,.top-right-tools,.zoom-pill,#player:not([hidden]),#cluster-labels[data-visible=true] button')){
          const r=e.getBoundingClientRect();occupied.push({x:r.x-rect.x-10,y:r.y-rect.y-8,w:r.width+20,h:r.height+16});
        }
      }
      for(const p of candidates){
        if(labels.size>=Math.min(100,Math.floor(width*height/16500)))break;
        const special=p.id===selected||p.id===playing;
        const w=Math.max(waveWidth+(special?24:0),reveal>.45?(width<700?116:140):0);
        const below=p.screen.y<140;
        const r={x:p.screen.x-w/2-7,y:p.screen.y-(special&&!below?75:25),w:w+14,h:reveal>.45?(special?155:90):46};
        if(!special&&p.id!==hovered&&(r.x<5||r.x+r.w>width-5||r.y<5||r.y+r.h>height-7||occupied.some(b=>r.x<b.x+b.w&&r.x+r.w>b.x&&r.y<b.y+b.h&&r.y+r.h>b.y)))continue;
        labels.add(p.id);occupied.push(r);
      }

      request(chosen);
      for(const[id,g]of glyphs){const target=chosen.has(id)&&peaks.has(id)?1:0;if(g.target!==target){g.from=g.reveal;g.target=target;g.start=now;}}
      for(const id of chosen)if(peaks.has(id)&&!glyphs.has(id)){
        const g={id,root:null,bars:[],reveal:0,from:0,target:1,start:frameTime,base:new Float32Array(25),width:0},values=peaks.get(id);for(let i=0;i<25;i++){const lo=Math.floor(i*64/25),hi=Math.floor((i+1)*64/25);let sum=0;for(let j=lo;j<hi;j++)sum+=values[j];g.base[i]=sum/(hi-lo)/255;}
        // Keep the dynamic range of each envelope visible in a short row of bars.
        const low=Math.min(...g.base),high=Math.max(...g.base);
        g.profile=g.base.map(v=>v===0?0:.14+.86*(v-low)/Math.max(.2,high-low));
        glyphs.set(id,g);
      }
      for(const[id,g]of glyphs){if(labels.has(id)&&!g.root)mount(points.get(id),g);else if(!labels.has(id)&&g.root&&!g.root.contains(document.activeElement)){g.root.remove();g.root=null;g.bars=[];}}
    }
    // A camera movement can end between two placement passes.
    if(selectionTime<now&&now-selectionTime<80&&!placementTimer){
      placementTimer=setTimeout(()=>{placementTimer=null;schedule()},85);
    }
    let moving=false;hitGrid=new Map();

    for(const[id,g]of glyphs){
      const p=points.get(id);if(!p){g.root?.remove();glyphs.delete(id);continue;}
      const t=reduced.matches?1:clamp((now-g.start)/220,0,1);g.reveal=g.from+(g.target-g.from)*(t*t*(3-2*t));if(t<1)moving=true;
      if(g.target===0&&t===1){g.root?.remove();glyphs.delete(id);continue;}
      const active=id===playing,expanded=id===selected||active,scaleUp=expanded?1.12:1;
      const emphasis=expanded||id===hovered;
      const space=p.room*pixels;
      const amount=g.reveal*reveal;
      p.waveReveal=amount;g.amount=amount;
      const goal=emphasis?Math.max(76,waveWidth)*scaleUp:Math.max(minimum,Math.min(space,waveWidth));
      const h=emphasis?30*scaleUp:Math.min(31,goal*.44);
      const smooth=g.width&&emphasis&&!reduced.matches?1-Math.exp(-dt/45):1;
      g.width+=smooth*(goal-g.width);g.height=g.height?g.height+smooth*(h-g.height):h;
      if(Math.abs(g.width-goal)>.4||Math.abs(g.height-h)>.4)moving=true;
      const c=p.current;g.color=p.kind==='seed'?'#f59e0b':`rgb(${Math.round(c.r)},${Math.round(c.g)},${Math.round(c.b)})`;
      if(amount>.35)for(let x=Math.floor((p.screen.x-g.width/2)/32);x<=Math.floor((p.screen.x+g.width/2)/32);x++)for(let y=Math.floor((p.screen.y-15)/32);y<=Math.floor((p.screen.y+15)/32);y++){const key=x+4096*y;if(!hitGrid.has(key))hitGrid.set(key,[]);hitGrid.get(key).push(g);}
      if(!g.root)continue;
      g.root.style.transform=`translate(${p.screen.x}px,${p.screen.y}px)`;g.root.style.width=g.width+'px';g.root.style.setProperty('--wave-color',g.color);g.root.style.opacity=amount;
      g.root.style.setProperty('--wave-label-opacity',emphasis?1:clamp((detail-.4)/.14,0,1));g.root.style.setProperty('--wave-morph',amount);g.root.style.setProperty('--wave-height',g.height+'px');
      const below=p.screen.y<134;
      g.root.classList.toggle('actions-below',below);
      g.root.style.setProperty('--wave-actions-top',below?'62px':width<700?'-65px':'-56px');
      const margin=width<700?60:76;
      g.root.style.setProperty('--popup-offset',clamp(p.screen.x,50,width-50)-p.screen.x+'px');
      g.root.style.setProperty('--label-offset',clamp(p.screen.x,margin,width-margin)-p.screen.x+'px');
      g.root.classList.toggle('is-selected',id===selected);g.root.classList.toggle('is-playing',active);g.root.classList.toggle('is-seed',p.kind==='seed');
      g.root.dataset.live=String(active&&!!liveLevels);g.root.dataset.kind=p.kind;
      if(!active&&g.bars.length){g.live.replaceChildren();g.bars.length=0;}
      g.root.style.pointerEvents=amount>.35?'':'none';g.root.inert=amount<=.35;
      g.button.setAttribute('aria-label',`${active?'Pause':'Play'} ${p.title} — ${p.artist}`);g.button.setAttribute('aria-pressed',String(active));
      g.star.disabled=p.kind==='seed';g.star.setAttribute('aria-label',p.kind==='seed'?'Current starting song':`Use ${p.title} as starting song`);
      if(active&&liveLevels)liveShape(g,liveLevels);
    }
    layer.dataset.count=glyphs.size;layer.dataset.controls=layer.children.length;if(moving)schedule();
  }
  function draw(ctx,width,height){
    ctx.lineCap='round';
    let rendered=0;
    for(const [id,g] of glyphs){
      if(id!==selected&&id!==playing&&id!==hovered)drawWave(id,g,false);
    }
    for(const id of new Set([selected,playing,hovered])){
      if(glyphs.has(id))drawWave(id,glyphs.get(id),true);
    }
    function drawWave(id,g,emphasis){
      const p=points.get(id),a=g.amount;if(!p?.screen||a<=0)return;
      if(p.screen.x>=0&&p.screen.x<=width&&p.screen.y>=56&&p.screen.y<=height-135)rendered++;
      const w=p.radius*2+(g.width-p.radius*2)*a,h=g.height*a;
      // Clear a narrow margin beneath the enlarged envelope, including when
      // the live SVG takes over. Nearby dots otherwise merge with the bars.
      if(emphasis){
        ctx.save();
        ctx.globalAlpha=a;
        ctx.globalCompositeOperation='destination-out';
        ctx.beginPath();
        ctx.roundRect(p.screen.x-w/2-6,p.screen.y-h/2-4,w+12,h+8,10);
        ctx.fill();
        ctx.restore();
      }
      if(id===playing&&liveLevels)return;
      ctx.globalAlpha=a;ctx.strokeStyle=g.color;
      ctx.lineWidth=clamp(w/24,2,3);ctx.beginPath();
      const bars=clamp(Math.floor(w/3.6),5,25);for(let i=0;i<bars;i++){const x=p.screen.x-w/2+(i+.5)*w/bars,v=1.5+g.profile[Math.round(i*24/(bars-1))]*(h-1.5);ctx.moveTo(x,p.screen.y-v/2);ctx.lineTo(x,p.screen.y+v/2);}ctx.stroke();
      if(p.kind==='seed'&&!g.root){ctx.save();ctx.globalAlpha=a;ctx.translate(p.screen.x-w/2-8,p.screen.y);ctx.scale(.65,.65);ctx.fillStyle='#f59e0b';ctx.strokeStyle=getComputedStyle(stage).backgroundColor;ctx.lineWidth=1.6;const star=new Path2D(STAR);ctx.fill(star);ctx.stroke(star);ctx.restore();}
    }
    layer.dataset.renderedCount=rendered;
    ctx.globalAlpha=1;ctx.lineCap='butt';
  }
  return{layout,update,draw,activate,inspect:showInfo,select,hover,hit(x,y){let best=null,d=Infinity;for(const g of hitGrid.get(Math.floor(x/32)+4096*Math.floor(y/32))||[]){const p=points.get(g.id),dx=x-p.screen.x,dy=y-p.screen.y,dist=dx*dx+dy*dy;if(Math.abs(dx)<=Math.max(8,g.width/2)&&Math.abs(dy)<=15&&dist<d){best=p;d=dist;}}return best;},isVisible:id=>(glyphs.get(id)?.amount||0)>.35,
    get reveal(){return reveal*Math.min(1,glyphs.size/Math.max(1,Number(layer.dataset.viewportCount)||1));},
    isHovered:id=>!!glyphs.get(id)?.root?.matches(':hover'),
    clear(){for(const g of glyphs.values())g.root?.remove();glyphs.clear();selected=null;selectionTime=-Infinity;layer.dataset.count='0';},
  };
}
