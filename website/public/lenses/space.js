import {createClusterLabels} from './clusters.js?v=language8';
import {createWaveformLayer} from './waveforms.js?v=waves3';
import {densitySurface} from './density.js?v=language8';
export const palette=['#354aff','#f02b80','#009be7','#f39400','#00ac84','#9b42f6','#fc532d','#216bff','#af58ae'];
const $=s=>document.querySelector(s),clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const node=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!=null)e.textContent=text;return e;};
const BACKGROUND_OPACITY=.9;
const rgb=palette.map(c=>[1,3,5].map(i=>parseInt(c.slice(i,i+2),16)));
const mix=(a,b,t)=>a+(b-a)*t;
const opacity=kind=>kind==='result'?1:kind==='base'?.88:BACKGROUND_OPACITY;
const STAR='M0-9 2.65-3.1 9.5-2.9 4.1 1.45 5.7 8 0 4.35-5.7 8-4.1 1.45-9.5-2.9-2.65-3.1Z';
// Camera coordinates are applied before drawing, never as a CSS bitmap scale.
// Only the seed and retrieval results have DOM hit targets; the cloud is canvas.
export function createSpace({playButton,play,loadPeaks,chooseSeed,highlight,isBusy,getTrack,loadTrack}){
  const stage=$('#map-stage'),world=$('#space-world'),canvas=node('canvas','map-canvas');
  canvas.id='map-canvas';canvas.setAttribute('role','img');canvas.setAttribute('aria-label','Music map. The ten larger dots linked to the starting-song star are its nearest neighbours. Zoom in to reveal waveforms; click a waveform to play. Info opens details; star changes the starting song. Drag to pan; scroll or pinch to zoom.');
  world.replaceChildren(canvas);const ctx=canvas.getContext('2d');
  const beacon=node('div','playing-beacon');beacon.setAttribute('aria-hidden','true');beacon.hidden=true;beacon.append(node('i'),node('i'));stage.append(beacon);
  let playingId=null;
  document.addEventListener('music-lenses-playback',({detail})=>{playingId=detail.playing?detail.id:null;schedule();});
  const densityLayers=new Map();let densityElapsed=1000;
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  let motionEnabled=!reduced.matches&&localStorage.getItem('music-lenses-map-motion')!=='off';
  const points=new Map(),cards=new Map(),trackIndex=new Map(),metadataCache=new Map(),densityCache=new Map();
  let result,compare=false,width=0,height=0,pixelRatio=0,zoom=1,pan={x:0,y:0},drag=null,moved=false;
  const touches=new Map();let pinch=null,suppressTapUntil=0,touchPreview=false,longPressTimer=0,longPressed=false;
  let frame=0,elapsed=0,lastFrame=null,duration=0,openId=null,focusedId=null,closeTimer=0,metadataEpoch=0,activeGroup=null,showDensity=false,grid=new Map();
  const densityWorker=new Worker(new URL('./density-worker.js?v=language8',import.meta.url),{type:'module'});
  densityWorker.onmessage=({data})=>{
    // Composite the soft group fields once at their native grid resolution.
    // Camera frames then scale one texture per view, including during a blend.
    const first=data.fields[0];if(!first)return;
    const surface=node('canvas');surface.width=first.width;surface.height=first.height;
    const densityContext=surface.getContext('2d');
    for(const field of data.fields)densityContext.drawImage(densitySurface(field,palette[field.id%palette.length],24),0,0);
    // Order the ink on a Bayer grid once, before the camera starts moving.
    const print=node('canvas'),factor=8;
    print.width=first.width*factor;print.height=first.height*factor;
    const ink=print.getContext('2d');
    ink.drawImage(surface,0,0,print.width,print.height);
    const pixels=ink.getImageData(0,0,print.width,print.height);
    const thresholds=Array.from({length:64},(_,i)=>{
      let level=0;
      for(let bit=0;bit<3;bit++)level=level*4+[0,2,3,1][((i>>bit)&1)+2*((i>>(3+bit))&1)];
      return level+.5;
    });
    for(let y=0;y<print.height;y++)for(let x=0;x<print.width;x++){
      const i=4*(y*print.width+x)+3;
      pixels.data[i]=pixels.data[i]>thresholds[(y%8)*8+x%8]?68:0;
    }
    ink.putImageData(pixels,0,0);
    const surfaces=[{bounds:first.bounds,surface:print,modes:data.fields.map(f=>({id:f.id,mode:f.mode,peaks:f.peaks}))}];
    densityCache.set(data.key,surfaces);if(densityCache.size>12)densityCache.delete(densityCache.keys().next().value);
    if(result&&data.key===densityKey())setDensity(data.key,surfaces);
  };
  function setDensity(key,fields){
    if(densityLayers.get(key)?.target===1)return;
    for(const layer of densityLayers.values()){layer.from=layer.opacity;layer.target=0;}
    let layer=densityLayers.get(key);if(!layer){layer={fields,opacity:0,from:0,target:1};densityLayers.set(key,layer);}else layer.target=1;
    densityElapsed=motionEnabled?0:1000;schedule();
  }
  const clusterLabels=createClusterLabels({stage,palette});
  const waveforms=createWaveformLayer({stage,points,loadPeaks,play,trackFor,chooseSeed,schedule,inspect:id=>{openCard(id,true);touchPreview=true;}});
  function densityKey(){return result.signature+':'+result.method+':'+(result.grouping_version||'geometric')+':'+result.plot.length;}
  const slider=$('#map-zoom');
  let scale=1,centerX=0,centerY=0,offset=0,destination=null;
  function viewport(){
    if(!result)return;
    const mobile=width<700, top=mobile?68:82, bottom=mobile?157:160;
    const xs=result.plot.map(p=>p.x),ys=result.plot.map(p=>p.y);
    const left=Math.min(...xs),right=Math.max(...xs),lo=Math.min(...ys),hi=Math.max(...ys);
    centerX=(left+right)/2;centerY=(lo+hi)/2;offset=(top-bottom)/2;
    scale=Math.min((width-(mobile?76:160))/(right-left||1),Math.max(90,height-top-bottom)/(hi-lo||1));
  }
  function anchor(p){
    return {x:width/2+(p.x-centerX)*scale,y:height/2+offset-(p.y-centerY)*scale};
  }
  function glide(z,x,y){
    closeCard(true);
    destination={z,x,y};
    schedule();
  }
  function zoomAt(z,x=0,y=offset){
    const target=destination||{z:zoom,x:pan.x,y:pan.y};
    z=clamp(z,.55,16);
    glide(z,x-(x-target.x)*z/target.z,y-(y-target.y)*z/target.z);
  }
  function locate(id){
    const p=points.get(id);if(!p)return;
    const a=anchor(p),z=Math.max(zoom,4.2);
    glide(z,(width/2-a.x)*z,offset+(height/2-a.y)*z);
  }
  function advance(dt){
    if(!destination)return;
    const {z,x,y}=destination;
    const k=!motionEnabled || Math.abs(z-zoom)+Math.hypot(x-pan.x,y-pan.y)<.002?1:1-Math.exp(-(dt||16)/66);
    zoom=mix(zoom,z,k);pan={x:mix(pan.x,x,k),y:mix(pan.y,y,k)};
    if(k===1)destination=null;else schedule();
  }
  function screen(p){const a=anchor(p);return{x:width/2+(a.x-width/2)*zoom+pan.x,y:height/2+(a.y-height/2)*zoom+pan.y};}
  function schedule(){if(!frame)frame=requestAnimationFrame(paint);}
  function fit(){glide(1,0,0);}
  // Limit raster work on large HiDPI displays while the camera moves.
  // Always restore native resolution for the stationary map and its labels.
  function resolution(){
    const native=window.devicePixelRatio||1;
    if(!pinch&&!(drag&&moved)&&!destination&&elapsed>=duration)return native;
    return Math.min(native,Math.max(1,Math.sqrt(2500000/(width*height))));
  }
  function resize(){
    const rect=stage.getBoundingClientRect(),ratio=resolution();
    if(width!==rect.width||height!==rect.height||pixelRatio!==ratio){width=rect.width;height=rect.height;pixelRatio=ratio;canvas.width=Math.round(width*ratio);canvas.height=Math.round(height*ratio);world.style.width=width+'px';world.style.height=height+'px';viewport();}
    schedule();
  }
  function paint(now){
    frame=0;
    // Advance by displayed frames, with a capped delta. A slow first frame or
    // a stalled main thread must never consume the entire transition unseen.
    const delta=lastFrame===null?0:clamp(now-lastFrame,0,50);lastFrame=now;
    elapsed=Math.min(duration,elapsed+delta);densityElapsed=Math.min(1000,densityElapsed+delta);
    if(!width||!height)return;
    advance(delta);
    if(pixelRatio!==resolution())resize();
    ctx.setTransform(canvas.width/width,0,0,canvas.height/height,0,0);ctx.clearRect(0,0,width,height);
    if(!result)return;
    slider.value=Math.log2(zoom);slider.setAttribute('aria-valuetext',Math.round(zoom*100)+'%');
    const t=duration?clamp(elapsed/duration,0,1):1,eased=t*t*(3-2*t),radius=clamp((width<700?1.25:1.95)*Math.sqrt(zoom),1,4);
    stage.classList.toggle('transitioning',t<1);world.dataset.zoom=zoom.toFixed(3);
    canvas.dataset.pointCount=points.size;canvas.dataset.neighbours=JSON.stringify(result.results.map(t=>t.id));
    canvas.dataset.transitionProgress=t.toFixed(5);
    // Keep old density fields until the next ones are ready; only these soft
    // backgrounds blend. The songs themselves travel along continuous paths.
    const densityT=clamp(densityElapsed/1000,0,1);
    ctx.imageSmoothingEnabled=false;ctx.imageSmoothingQuality='low';
    for(const[key,layer]of densityLayers){
      layer.opacity=mix(layer.from,layer.target,densityT);
      if(densityT===1&&layer.target===0){densityLayers.delete(key);continue;}
      if(showDensity&&layer.opacity>0)for(const f of layer.fields){const a=screen({x:f.bounds.left,y:f.bounds.top}),b=screen({x:f.bounds.right,y:f.bounds.bottom});ctx.globalAlpha=layer.opacity;ctx.drawImage(f.surface,a.x,a.y,b.x-a.x,b.y-a.y);}
    }
    const batches=new Map();grid=new Map();
    for(const p of points.values()){
      const color=rgb[p.cluster%palette.length],a=p.from;
      if(!p.settled){
        p.current={x:mix(a.x,p.x,eased),y:mix(a.y,p.y,eased),r:mix(a.r,color[0],eased),g:mix(a.g,color[1],eased),b:mix(a.b,color[2],eased)};
        p.settled=t===1;
      }
      const pos=screen(p.current);p.screen=pos;p.radius=p.kind==='result'?radius*2.2:radius;
      if(pos.x< -15||pos.y< -15||pos.x>width+15||pos.y>height+15)continue;
      const cell=Math.floor(pos.x/32)+4096*Math.floor(pos.y/32);if(!grid.has(cell))grid.set(cell,[]);grid.get(cell).push(p);
      if(p.kind==='seed')continue;
      const layer=p.kind==='result'?2:p.kind==='base'?1:0,c=p.current;
      const packed=(Math.round(c.r)<<16)|(Math.round(c.g)<<8)|Math.round(c.b),key=layer*0x1000000+packed;
      let batch=batches.get(key);if(!batch){batch={layer,color:'#'+packed.toString(16).padStart(6,'0'),points:[]};batches.set(key,batch);}batch.points.push(p);
    }
    waveforms.update(now,{zoom,scale,width,height,transitioning:t<1});
    // Use the same interpolated camera positions as the dots: links stay attached
    // through lens changes, interrupted transitions, zoom and pan. Only the exact
    // retrieval results are connected, never approximate 2D or comparison peers.
    const seed=points.get(result.seed.id);
    if(seed?.screen){
      ctx.lineWidth=1;ctx.globalAlpha=.55*(1-waveforms.reveal*.75);
      for(const track of result.results){
        const neighbour=points.get(track.id);if(!neighbour?.screen)continue;
        const c=neighbour.current;ctx.strokeStyle=`rgb(${Math.round(c.r)},${Math.round(c.g)},${Math.round(c.b)})`;
        ctx.beginPath();ctx.moveTo(seed.screen.x,seed.screen.y);ctx.lineTo(neighbour.screen.x,neighbour.screen.y);ctx.stroke();
      }
    }
    // Batch matching colours instead of creating a DOM element per song. Colour
    // interpolation survives interrupted changes just like position does.
    for(const batch of [...batches.values()].sort((a,b)=>a.layer-b.layer)){
      ctx.fillStyle=batch.color;ctx.globalAlpha=opacity(batch.layer===2?'result':batch.layer===1?'base':'background');
      ctx.beginPath();for(const p of batch.points){const r=p.radius*(1-(p.waveReveal||0));if(r<.3)continue;ctx.moveTo(p.screen.x+r,p.screen.y);ctx.arc(p.screen.x,p.screen.y,r,0,Math.PI*2);}ctx.fill();
    }
    waveforms.draw(ctx,width,height);
    ctx.globalAlpha=1;
    for(const[id,c]of cards){const p=points.get(id);if(p?.screen)c.style.transform=`translate(${p.screen.x}px,${p.screen.y}px)`;c.classList.toggle('playing',playingId===id);const waveVisible=waveforms.isVisible(id);c.classList.toggle('wave-visible',waveVisible);c.querySelector('.spatial-marker').tabIndex=waveVisible?-1:0;}
    const sounding=points.get(playingId);beacon.hidden=!sounding?.screen||waveforms.isVisible(playingId);
    if(sounding?.screen){const p=sounding.screen,c=sounding.current;beacon.style.transform=`translate(${p.x}px,${p.y}px)`;beacon.style.setProperty('--beacon-color',sounding.kind==='seed'?'#f59e0b':`rgb(${Math.round(c.r)},${Math.round(c.g)},${Math.round(c.b)})`);beacon.style.setProperty('--beacon-size',((sounding.kind==='seed'?11:sounding.radius)+3)*2+'px');}
    clusterLabels.update({signature:densityKey(),groups:result.clusters,grouping:result.grouping,modes:densityLayers.get(densityKey())?.fields[0]?.modes,visible:showDensity&&t===1,screen,width,height});
    if(openId)placeCard(cards.get(openId));
    if(t<1||(showDensity&&densityT<1))schedule();
  }
  function focus(id,on){focusedId=on?id:null;/* Hover never promotes a non-neighbour to full opacity. */}
  function closeCard(immediate=false){
    clearTimeout(closeTimer);if(immediate)touchPreview=false;else if(touchPreview)return;
    const close=()=>{const c=cards.get(openId);if(!immediate&&(c?.matches(':hover')||waveforms.isHovered(openId)))return;if(c){const panel=c.querySelector('.spatial-content');if(panel.matches(':popover-open'))panel.hidePopover();c.classList.remove('expanded');c.querySelector('.spatial-marker').setAttribute('aria-expanded','false');if(c.dataset.transient){c.remove();cards.delete(openId);}}openId=null;};
    if(immediate)close();else closeTimer=setTimeout(close,180);
  }
  function placeCard(c){
    if(!c)return;const p=points.get(c.track.id)?.screen;if(!p)return;
    const panel=c.querySelector('.spatial-content'),panelWidth=Math.min(220,width-30),reserve=146;
    c.style.setProperty('--popup-width',panelWidth+'px');panel.style.maxHeight=Math.min(300,height-80-reserve)+'px';
    const floating=panel.matches(':popover-open'),header=65;
    panel.style.left=(clamp(19,15-p.x,width-15-p.x-panelWidth)+(floating?p.x:0))+'px';
    panel.style.top=(clamp(-25,header-p.y,height-reserve-p.y-(panel.offsetHeight||190))+(floating?p.y:0))+'px';
  }
  function openCard(id,fromWave=false){
    clearTimeout(closeTimer);if(isBusy()||(drag&&!fromWave))return;
    const p=points.get(id);if(!p)return;
    if(openId!==id){closeCard(true);openId=id;}
    const c=cards.get(id)||ensureCard(trackFor(p),p.kind,p,true);
    c.classList.add('expanded');c.querySelector('.spatial-marker').setAttribute('aria-expanded','true');
    const panel=c.querySelector('.spatial-content');if(panel.showPopover&&!panel.matches(':popover-open'))panel.showPopover();
    placeCard(c);hydrate(c.track,c);
  }
  function cardContent(track,kind){
    const content=node('div','spatial-content');if('popover'in content)content.popover='manual';content.id='preview-'+track.id;content.setAttribute('aria-label',`${track.title} preview`);
    const top=node('div','spatial-top'),dismiss=node('button','preview-close','×');dismiss.type='button';dismiss.setAttribute('aria-label','Close track preview');dismiss.onclick=e=>{e.stopPropagation();closeCard(true);document.activeElement?.blur();};
    top.append(node('span','spatial-kind',kind==='seed'?'Starting song':kind==='result'?`Neighbour ${String(track.rank).padStart(2,'0')}`:kind==='base'?'Full-space neighbour':'Explore this song'),dismiss);content.append(top);
    const body=node('div','spatial-body'),text=node('div','spatial-text'),title=node('h3','spatial-title',track.title);
    text.append(title,node('span','spatial-artist',track.artist));body.append(text,playButton(track));content.append(body);
    const tags=node('div','spatial-tags');for(const attr of(track.attributes||[]).slice(0,2))tags.append(node('span','spatial-attribute',attr.label));content.append(tags);
    const details=node('div','spatial-details');details.append(highlight(track.caption,track.attributes));
    if(kind!=='seed'){
      const next=node('button','spatial-next');next.type='button';
      const star=document.createElementNS('http://www.w3.org/2000/svg','svg');star.setAttribute('viewBox','-12 -12 24 24');star.setAttribute('aria-hidden','true');const path=document.createElementNS(star.namespaceURI,'path');path.setAttribute('d',STAR);star.append(path);next.append(star,node('span',null,'Use as starting song'));
      next.onclick=e=>{e.stopPropagation();if(!isBusy())chooseSeed(track);};details.append(next);
    }content.append(details);return content;
  }
  function trackFor(p){return trackIndex.get(p.id)||{...(getTrack?.(p.id)||metadataCache.get(p.id)||{id:p.id,title:p.title,artist:p.artist,audio:`/api/audio/${p.id}`,start:0,end:30}),cluster:p.cluster};}
  async function hydrate(track,c){
    if(!track||(track.caption&&(!loadTrack||Array.isArray(track.attributes))))return;
    const epoch=metadataEpoch;
    try{
      let full;if(loadTrack)full=await loadTrack(track.id);else {full=metadataCache.get(track.id);if(!full){const response=await fetch('/api/track/'+encodeURIComponent(track.id));if(!response.ok)return;full=await response.json();metadataCache.set(track.id,full);}}
      if(epoch!==metadataEpoch)return;Object.assign(track,full);
      if(c.isConnected&&c.track?.id===track.id){c.querySelector('.card-caption')?.replaceWith(highlight(track.caption,track.attributes));if(full.attributes)c.querySelector('.spatial-tags').replaceChildren(...full.attributes.slice(0,2).map(a=>node('span','spatial-attribute',a.label)));placeCard(c);}
    }catch{}
  }
  function ensureCard(track,kind,p,transient=false){
    const c=node('article',`map-card ${kind}`);c.track=track;c.dataset.track=track.id;c.dataset.cluster=p.cluster;if(transient)c.dataset.transient='true';c.style.setProperty('--cluster',palette[p.cluster%palette.length]);
    const marker=node('button','spatial-marker');marker.setAttribute('aria-label',`${kind==='seed'?'Starting song: ':''}${track.title} — ${track.artist}. Show preview`);marker.setAttribute('aria-expanded','false');marker.setAttribute('aria-controls','preview-'+track.id);
    if(kind==='seed'){
      const icon=document.createElementNS('http://www.w3.org/2000/svg','svg');icon.setAttribute('viewBox','-12 -12 24 24');icon.setAttribute('aria-hidden','true');icon.setAttribute('class','seed-star');const path=document.createElementNS(icon.namespaceURI,'path');path.setAttribute('d',STAR);icon.append(path);marker.append(icon);
    }
    marker.onclick=e=>{
      e.stopPropagation();
      // Touch taps are resolved after the map has ruled out a drag or pinch.
      if(e.pointerType==='touch'||(e.detail&&performance.now()<suppressTapUntil))return;
      openCard(track.id);
    };marker.onfocus=()=>openCard(track.id);
    c.append(marker,cardContent(track,kind));
    c.addEventListener('focusin',()=>openCard(track.id));c.addEventListener('focusout',e=>{if(!c.contains(e.relatedTarget))closeCard();});
    if(p.screen)c.style.transform=`translate(${p.screen.x}px,${p.screen.y}px)`;
    $('#map-cards').append(c);cards.set(track.id,c);return c;
  }
  function hit(x,y){
    if(y<54||y>height-130)return;
    const waveform=waveforms.hit(x,y);
    const cx=Math.floor(x/32),cy=Math.floor(y/32);let best=null,dist=Infinity;
    for(let i=-1;i<=1;i++)for(let j=-1;j<=1;j++)for(const p of grid.get(cx+i+4096*(cy+j))||[]){const d=(p.screen.x-x)**2+(p.screen.y-y)**2;if(d<Math.max(10,(p.radius||0)+2)**2&&d<dist){dist=d;best=p;}}
    // A small dot beside a waveform still needs its own tap target.
    if(best&&!waveforms.isVisible(best.id)&&dist<=(best.radius+2)**2)return best;
    return waveform||best;
  }
  function render(r,options={}){
    const focusId=playingId||r.seed.id;
    const previousFocus=points.get(focusId)?.screen;
    const remaining=Math.max(0,duration-elapsed);
    const viewChanged=!result||result.signature!==r.signature||result.method!==r.method;
    closeCard(true);metadataEpoch++;result=r;compare=!!options.compare;activeGroup=null;trackIndex.clear();
    for(const t of[r.seed,...r.results,...r.baseline,...(r.representatives||[])])trackIndex.set(t.id,t);
    const bright=new Set(r.results.map(t=>t.id)),base=new Set(compare?r.baseline.map(t=>t.id):[]),old=new Map(points);points.clear();
    for(const p of r.plot){
      const previous=old.get(p.id),color=rgb[p.cluster%palette.length];
      const from=previous?.current?{...previous.current}:{x:p.x,y:p.y,r:color[0],g:color[1],b:color[2]};
      points.set(p.id,{...p,kind:p.id===r.seed.id?'seed':bright.has(p.id)?'result':base.has(p.id)?'base':'background',from,current:{...from}});
    }
    for(const c of cards.values())c.remove();cards.clear();
    for(const t of[r.seed,...r.results,...(compare?r.baseline:[])]){if(cards.has(t.id))continue;const p=points.get(t.id);if(p)ensureCard(t,p.kind,p);}
    const key=densityKey();if(densityCache.has(key))setDensity(key,densityCache.get(key));
    else densityWorker.postMessage({key,points:r.plot,groups:r.clusters||[]});
    viewport();
    waveforms.layout(scale);
    const target=points.get(focusId);
    if(viewChanged && zoom>1.05 && target && previousFocus){
      const a=anchor(target);
      glide(zoom,previousFocus.x-width/2-(a.x-width/2)*zoom,previousFocus.y-height/2-(a.y-height/2)*zoom);
    }
    elapsed=0;lastFrame=null;duration=old.size&&motionEnabled?(viewChanged?850:remaining):0;
    $('#map-empty').hidden=true;$('#map-title').textContent=r.method==='base'?'Full embedding space':`${r.category.name} space`;
    $('#map-explanation').textContent='Zoom in to listen · waveform: play / pause · ⓘ details · ☆ starting song';
    $('#cluster-legend').replaceChildren();resize();
  }
  canvas.addEventListener('pointermove',e=>{if(drag||e.pointerType==='touch')return;const rect=stage.getBoundingClientRect(),p=hit(e.clientX-rect.left,e.clientY-rect.top);canvas.style.cursor=p?'pointer':'grab';waveforms.hover(p&&zoom>=1.6?p.id:null);});
  canvas.addEventListener('pointerleave',()=>waveforms.hover(null));
  function approach(event,factor){
    const rect=stage.getBoundingClientRect();
    zoomAt((destination?.z||zoom)*factor,event.clientX-rect.left-width/2,event.clientY-rect.top-height/2);
  }
  stage.addEventListener('wheel',e=>{
    if(e.target.closest('.spatial-content'))return;
    e.preventDefault();
    const delta=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?height:1);
    approach(e,Math.exp(-delta*(e.ctrlKey?.009:.0015)));
  },{passive:false});
  stage.addEventListener('dblclick',e=>{
    if(!e.target.closest('button,.spatial-content,.music-wave'))approach(e,1.9);
  });
  let lastTap=null;
  function touchPose(){
    const [a,b]=[...touches.values()],rect=stage.getBoundingClientRect();
    return{x:(a.x+b.x)/2-rect.left-width/2,y:(a.y+b.y)/2-rect.top-height/2,distance:Math.max(1,Math.hypot(b.x-a.x,b.y-a.y))};
  }
  stage.addEventListener('pointerdown',e=>{
    if(e.target.closest('.spatial-content,.wave-action')){if(e.pointerType==='touch'&&!touches.size)suppressTapUntil=0;return;}
    const marker=e.pointerType==='touch'&&e.target.closest('.spatial-marker');
    if(marker)e.preventDefault(); // Delay focus until we know it's a tap.
    else if(e.target.closest('button:not(.wave-play)'))return;
    if(destination)schedule();
    destination=null;clearTimeout(longPressTimer);longPressed=false;
    closeCard(true);
    if(e.pointerType==='touch'){
      touches.set(e.pointerId,{x:e.clientX,y:e.clientY});
      if(touches.size>=2){
        if(touches.size===2){pinch={...touchPose(),zoom,pan:{...pan}};drag=null;moved=true;for(const id of touches.keys())stage.setPointerCapture(id);}
        return;
      }
    }
    const bounds=stage.getBoundingClientRect();drag={x:e.clientX,y:e.clientY,px:pan.x,py:pan.y,marker,id:e.target.closest('.music-wave,.map-card')?.dataset.track||hit(e.clientX-bounds.left,e.clientY-bounds.top)?.id};moved=false;canvas.style.cursor='grabbing';
    if(e.pointerType==='touch'&&drag.id&&zoom>=1.6)longPressTimer=setTimeout(()=>{if(drag&&!moved&&!pinch){longPressed=true;waveforms.inspect(drag.id);}},500);
  });
  window.addEventListener('pointermove',e=>{
    if(touches.has(e.pointerId))touches.set(e.pointerId,{x:e.clientX,y:e.clientY});
    if(pinch&&touches.size>=2){
      const pose=touchPose(),next=clamp(pinch.zoom*pose.distance/pinch.distance,.55,16),ratio=next/pinch.zoom;
      pan={x:pose.x-(pinch.x-pinch.pan.x)*ratio,y:pose.y-(pinch.y-pinch.pan.y)*ratio};zoom=next;moved=true;schedule();return;
    }
    if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
    if(Math.abs(dx)+Math.abs(dy)>5){moved=true;clearTimeout(longPressTimer);}
    if(moved){pan={x:drag.px+dx,y:drag.py+dy};schedule();}
  });
  function endPointer(e,cancelled=false){
    clearTimeout(longPressTimer);
    const wasTouch=touches.delete(e.pointerId);
    if(wasTouch&&pinch){
      schedule();
      suppressTapUntil=performance.now()+400;
      if(touches.size>=2)pinch={...touchPose(),zoom,pan:{...pan}};
      else{pinch=null;const remaining=touches.values().next().value;drag=remaining?{x:remaining.x,y:remaining.y,px:pan.x,py:pan.y}:null;}
      moved=true;return;
    }
    if(!drag)return;const {id:tappedId,marker}=drag;drag=null;canvas.style.cursor='grab';
    if(wasTouch&&!cancelled&&!moved&&!longPressed&&!tappedId){
      if(lastTap&&performance.now()-lastTap.time<340&&Math.hypot(e.clientX-lastTap.x,e.clientY-lastTap.y)<35){
        approach(e,1.9);lastTap=null;return;
      }
      lastTap={time:performance.now(),x:e.clientX,y:e.clientY};
    }
    if(!cancelled&&!moved&&!longPressed&&performance.now()>suppressTapUntil){const rect=stage.getBoundingClientRect(),p=points.get(tappedId)||hit(e.clientX-rect.left,e.clientY-rect.top);if(p){if(!marker&&(zoom>=1.6||waveforms.isVisible(p.id))){waveforms.activate(p.id);touchPreview=false;}else{openCard(p.id);touchPreview=wasTouch;}}else waveforms.select(null);}
    if(moved)schedule();
    if(moved||longPressed)suppressTapUntil=performance.now()+200;
  }
  window.addEventListener('pointerup',e=>endPointer(e));
  window.addEventListener('pointercancel',e=>endPointer(e,true));
  stage.addEventListener('click',e=>{if(performance.now()<suppressTapUntil){e.preventDefault();e.stopPropagation();}},true);
  document.addEventListener('pointerdown',e=>{if(!stage.contains(e.target))closeCard(true);});
  stage.addEventListener('keydown',e=>{if(e.key==='Tab')touchPreview=false;if(e.key==='Escape'){closeCard(true);document.activeElement?.blur();}});
  slider.oninput=()=>zoomAt(2**Number(slider.value));
  $('#reset-map').onclick=fit;
  $('#zoom-in').onclick=()=>zoomAt((destination?.z||zoom)*1.4);
  $('#zoom-out').onclick=()=>zoomAt((destination?.z||zoom)/1.4);
  $('#groups-toggle').onclick=()=>{showDensity=!showDensity;$('#groups-toggle').setAttribute('aria-pressed',String(showDensity));schedule();};
  const motionToggle=$('#motion-toggle');
  function updateMotionControl(){
    canvas.dataset.motion=motionEnabled?'on':'off';
    if(motionToggle){motionToggle.setAttribute('aria-checked',String(motionEnabled));motionToggle.querySelector('.motion-state').textContent=motionEnabled?'On':'Off';}
  }
  if(motionToggle)motionToggle.onclick=()=>{
    motionEnabled=!motionEnabled;localStorage.setItem('music-lenses-map-motion',motionEnabled?'on':'off');
    if(!motionEnabled){elapsed=duration;densityElapsed=1000;}updateMotionControl();schedule();
  };
  updateMotionControl();
  function watchResolution(){const query=matchMedia(`(resolution: ${window.devicePixelRatio||1}dppx)`);query.addEventListener('change',()=>{resize();watchResolution();},{once:true});}
  watchResolution();new ResizeObserver(resize).observe(stage);window.addEventListener('resize',resize);document.addEventListener('themechange',schedule);
  return{render,focus,fit,locate,setStudy(study,hidden){closeCard(true);$('#study-map-cover').hidden=!(study&&hidden);stage.classList.toggle('blind',study&&hidden);},clear(){closeCard(true);beacon.hidden=true;result=null;waveforms.clear();clusterLabels.clear();densityLayers.clear();points.clear();cards.clear();trackIndex.clear();$('#map-cards').replaceChildren();$('#cluster-legend').replaceChildren();schedule();}};
}
