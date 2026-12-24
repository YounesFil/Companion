// Camera-relative depth uses the same inverse-distance scale as the matte.
// These are view coordinates, never metres or evidence about unseen surfaces.
const clamp=(x,lo,hi)=>Math.max(lo,Math.min(x,hi));
export const depthOffset=z=>(1/Math.max(.45,z)-1)*185;
export const rangeFor=(value,plane)=>1/(1+clamp((value-plane)/185,-.28,.42));

export function center(box) {
  return {x:(box.left+box.right)/2,y:(box.top+box.bottom)/2};
}

export function predict(p,dt) {
  const horizon=clamp(dt,0,.32);
  return {x:p.x+clamp((p.vx||0)*horizon,-.09,.09),
    y:p.y+clamp((p.vy||0)*horizon,-.09,.09)};
}

// Estimate displacement from observations. Projection is used for assignment
// and aim only. A prediction cannot refresh a track or authorize contact.
export function associate(previous,observations,stamp,aspect) {
  const candidates=[];
  for (const old of previous) {
    const dt=stamp-old.seen, origin=center(old);
    const predicted=predict({...origin,vx:old.vx,vy:old.vy},dt);
    for (const box of observations) {
      if (old.label!==box.label) continue;
      const q=center(box);
      const residual=Math.hypot((q.x-predicted.x)*aspect,q.y-predicted.y);
      const change=Math.abs(old.bottom-old.top-box.bottom+box.top)
        +aspect*Math.abs(old.right-old.left-box.right+box.left);
      const dz=Number.isFinite(old.z) && Number.isFinite(box.z) ? Math.abs(old.z-box.z) : 0;
      const cost=residual+.4*change+.16*dz;
      if (cost<.22) candidates.push({old,box,cost,dt,origin,q,change,residual});
    }
  }
  const matches=new Map(),used=new Set();
  for (const pair of candidates.sort((a,b)=>a.cost-b.cost)) {
    const {old,box,dt,origin,q,change,residual}=pair;
    if (matches.has(box) || used.has(old)) continue;
    const shift=Math.hypot((q.x-origin.x)*aspect,q.y-origin.y);
    const continuous=dt<.6 && change<.16 && residual<.04+.34*dt && shift<.036+.7*dt;
    const velocity=(v,d)=>continuous ? .35*(v||0)+.65*d/Math.max(.05,dt) : 0;
    matches.set(box,{old,continuous,residual,still:continuous && shift+.4*change<.038,
      vx:velocity(old.vx,q.x-origin.x),vy:velocity(old.vy,q.y-origin.y)});
    used.add(old);
  }
  return matches;
}
