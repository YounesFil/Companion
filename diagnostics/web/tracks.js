// Camera-relative depth uses the same inverse-distance scale as the matte.
// These are view coordinates, never metres or evidence about unseen surfaces.
const clamp=(x,lo,hi)=>Math.max(lo,Math.min(x,hi));
export const depthOffset=z=>(1/Math.max(.45,z)-1)*185;
export const rangeFor=(value,plane)=>1/(1+clamp((value-plane)/185,-.28,.42));

export function center(box) {
  return {x:(box.left+box.right)/2,y:(box.top+box.bottom)/2};
}

export function predict(p,dt) {
  const horizon=clamp(dt,0,.32)*(p.reliability ?? 1);
  return {x:p.x+clamp((p.vx||0)*horizon,-.09,.09),
    y:p.y+clamp((p.vy||0)*horizon,-.09,.09)};
}

function overlap(a,b) {
  const area=p=>(p.right-p.left)*(p.bottom-p.top);
  const shared=Math.max(0,Math.min(a.right,b.right)-Math.max(a.left,b.left))*
    Math.max(0,Math.min(a.bottom,b.bottom)-Math.max(a.top,b.top));
  return shared/(area(a)+area(b)-shared);
}

// Per-category suppression can leave several names for the same pixels.
// Keep one spatial observation and retain the alternatives as evidence.
export function consolidate(boxes) {
  const regions=[];
  for (const box of [...boxes].sort((a,b)=>b.confidence-a.confidence)) {
    const match=regions.find(p=>overlap(p,box)>.8 &&
      similarity(p.appearance,box.appearance)>.9);
    if (match) match.labels.push(box.label);
    else regions.push({...box,labels:[box.label]});
  }
  return regions;
}

function similarity(a,b) {
  if (!a || !b || a.length!==b.length) return null;
  return a.reduce((sum,value,i)=>sum+value*b[i],0);
}

// Long gaps require mutual, distinctive appearance matches. A recovered
// identity carries preferences across the gap, never positional evidence.
export function recover(history,boxes,stamp,aspect) {
  const options=[];
  for (const old of history) for (const box of boxes) {
    const age=stamp-old.seen;
    if (old.label!==box.label || age>=2 || age<=0) continue;
    const affinity=similarity(old.appearance,box.appearance);
    if (affinity===null || affinity<.82) continue;
    const q=center(box);
    const offset=Math.hypot((q.x-old.x)*aspect,q.y-old.y);
    const scale=(box.right-box.left)*(box.bottom-box.top)/
      ((old.right-old.left)*(old.bottom-old.top));
    if (offset>Math.min(.55,.09+.45*age) || scale<.45 || scale>2.2) continue;
    options.push({old,box,affinity});
  }
  return new Map(options.filter(p=>!options.some(q=>p!==q &&
    (p.box===q.box || p.old===q.old) && q.affinity>=p.affinity-.08))
    .map(({box,old})=>[box,{old,continuous:false,recovered:true}]));
}

// Estimate displacement from observations. Projection is used for assignment
// and aim only. A prediction cannot refresh a track or authorize contact.
export function associate(previous,observations,stamp,aspect) {
  const candidates=[];
  for (const old of previous) {
    const dt=stamp-old.seen, origin=center(old);
    const predicted=predict({...old,...origin},dt);
    for (const box of observations) {
      if (old.label!==box.label) {
        const related=box.labels?.includes(old.label) || old.aliases?.has(box.label);
        if (!related || dt>.35 || overlap(old,box)<.3 ||
            !(similarity(old.appearance,box.appearance)>.8)) continue;
      }
      const q=center(box);
      const residual=Math.hypot((q.x-predicted.x)*aspect,q.y-predicted.y);
      const change=Math.abs(old.bottom-old.top-box.bottom+box.top)
        +aspect*Math.abs(old.right-old.left-box.right+box.left);
      const dz=Number.isFinite(old.z) && Number.isFinite(box.z) ? Math.abs(old.z-box.z) : 0;
      const affinity=similarity(old.appearance,box.appearance);
      if (affinity!==null && affinity<.42) continue;
      const cost=residual+.4*change+.16*dz+.09*(1-(affinity ?? 1));
      if (cost<.22) candidates.push({old,box,cost,dt,origin,q,change,residual});
    }
  }
  const matches=new Map(),used=new Set();
  for (const pair of candidates.sort((a,b)=>a.cost-b.cost)) {
    const {old,box,dt,origin,q,change,residual}=pair;
    if (matches.has(box) || used.has(old)) continue;
    const shift=Math.hypot((q.x-origin.x)*aspect,q.y-origin.y);
    const continuous=dt<.6 && change<.16 && residual<.04+.34*dt && shift<.036+.7*dt;
    // Follow sustained motion promptly. A reversal or a pause invalidates
    // momentum, even when the appearance still matches.
    const dx=q.x-origin.x,dy=q.y-origin.y;
    const reversing=dx*(old.vx||0)*aspect**2+dy*(old.vy||0)<0;
    const gain=box.label ? .7 : .65;
    const velocity=(v,d)=>continuous ? (1-gain)*(v||0)+gain*d/Math.max(.05,dt) : 0;
    const reliability=!continuous ? 0 : Math.min(reversing ? .35 : 1,shift/.01,.28/dt);
    matches.set(box,{old,continuous,residual,reliability,still:continuous && shift+.4*change<.038,
      vx:velocity(old.vx,q.x-origin.x),vy:velocity(old.vy,q.y-origin.y)});
    used.add(old);
  }
  return matches;
}
