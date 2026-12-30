// Camera-relative depth uses the same inverse-distance scale as the matte.
// These are view coordinates, never metres or evidence about unseen surfaces.
const clamp=(x,lo,hi)=>Math.max(lo,Math.min(x,hi));
export const depthOffset=z=>(1/Math.max(.45,z)-1)*185;
export function rangeFor(value,plane,map) {
  const shift=(value-plane)/185;
  // A scene-scaled stream already encodes inverse range. Applying the
  // single-frame contrast bounds here would flatten distant surfaces.
  if (map?.world?.sceneRange) return value>0 ? 1/(1+shift) : null;
  return 1/(1+clamp(shift,-.28,.42));
}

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

// Up to two observations per worker. Find the least-cost one-to-one
// assignment, allowing either measurement to begin a new trajectory.
// Coordinates, velocity and scale are the only history, never face features.
export class PairTracker {
  constructor() {
    this.next=1;
    this.visible=[];
  }

  update(points,t,aspect) {
    if (points.length>2) throw new RangeError("Expected at most two observations");
    const previous=this.visible.filter(p=>t>p.t && t-p.t<.24);
    const costs=points.map(q=>previous.map(p=>{
      const dt=t-p.t;
      const predicted=predict(p,dt);
      const radius=Math.max(q.size,p.size);
      const reach=radius+dt;
      const distance=Math.hypot((predicted.x-q.x)*aspect,predicted.y-q.y);
      const scale=Math.abs(Math.log(q.size/p.size));
      const side=q.right==null ? 0 : Math.abs(p.right-q.right);
      return distance/reach+scale*.5+side;
    }));
    const choices=[-1,...previous.keys()];
    const assignments=[];
    for (const a of choices) for (const b of points.length===2 ? choices : [-1]) {
      if (a===b && a!==-1) continue;
      const ids=[a,b];
      const cost=costs.reduce((s,row,i)=>s+(ids[i]===-1 ? 1 : row[ids[i]]),0);
      assignments.push({ids,cost});
    }
    assignments.sort((a,b)=>a.cost-b.cost);
    const best=assignments[0];
    this.visible=points.map((q,i)=>{
      const index=best.ids[i];
      const ambiguous=assignments.some(a=>a.ids[i]!==index && a.cost-best.cost<.05);
      const old=!ambiguous && previous[index];
      if (!old) return {...q,id:this.next++,since:t,t,vx:0,vy:0};
      const velocity=k=>.5*(old["v"+k]+(q[k]-old[k])/(t-old.t));
      return {...q,id:old.id,since:old.since,t,vx:velocity("x"),vy:velocity("y")};
    });
    return this.visible;
  }
}


// Keep pose evidence authoritative for contact. A standalone face supplies
// a current gaze target and exclusion region, never a shoulder or silhouette.
export function supplementHeads(subjects, boxes, width, height, limit=2, faces) {
  const result=subjects.slice();
  for (const box of boxes) {
    const x=(box.originX+box.width/2)/width, y=(box.originY+box.height/2)/height;
    const w=box.width/width, h=box.height/height;
    if (!(w>0 && h>0 && x>0 && x<1 && y>0 && y<1)) continue;
    const match=result.findIndex(({head,pose})=>{
      if (!head) return Math.abs(x-pose.face.x)<w && Math.abs(y-pose.face.y)<h;
      const dx=Math.abs(x-(head.left+head.right)/2);
      const dy=Math.abs(y-(head.top+head.bottom)/2);
      return dx<Math.max(w,head.right-head.left)/2 && dy<Math.max(h,head.bottom-head.top)/2;
    });
    const head={left:x-w/2,right:x+w/2,top:y-h/2,bottom:y+h/2};
    if (match<0) {
      if (result.length<limit) result.push({head});
    } else if (!result[match].head) {
      // A narrow profile may have a nose and mask but no reliable ear pair.
      result[match]={...result[match],head};
    }
    if (match>=0) faces?.add(match);
  }
  return result;
}

// A physical pose can disappear or switch subjects while another detector
// still sees the same head. Only attention can borrow this short history.
export class PersonTracks {
  constructor() {
    this.next=1;
    this.tracks=[];
    this.visible=new Map();
  }

  missing(id,t) {
    return this.tracks.some(p=>p.id===id && p.hidden && t-p.t<.48);
  }

  update(points,t,aspect,camera) {
    const history=this.tracks.filter(p=>t>p.t && t-p.t<.48);
    const candidates=[];
    for (const p of history) {
      const dt=t-p.t;
      const registered=camera && camera.origin===p.camera?.origin;
      const dx=registered ? camera.x-p.camera.x : 0;
      const dy=registered ? camera.y-p.camera.y : 0;
      for (const q of points) {
        const same=p.owner===q.owner && p.start===q.start;
        if (!same && !(q.size && p.size)) continue;
        const size=Math.max(.045,q.size || p.size || .1);
        const scale=q.size && p.size ? Math.abs(Math.log(q.size/p.size)) : 0;
        const x=q.x-p.x-dx,y=q.y-p.y-dy;
        const horizon=Math.min(.2,dt);
        const error=Math.hypot(aspect*(x-horizon*p.vx),y-horizon*p.vy);
        const cost=error/(size+.25*dt)+.28*scale+(same ? 0 : .18);
        if (cost<1 && scale<1) candidates.push({p,q,cost,x,y,dx,dy,dt});
      }
    }
    // Require agreement in both directions. A tie starts a new trajectory.
    const matches=new Map();
    for (const a of candidates) {
      if (candidates.some(b=>a!==b && (a.p===b.p || a.q===b.q) && b.cost<a.cost+.09)) continue;
      matches.set(a.q,a);
    }
    this.visible.clear();
    const current=points.map(q=>{
      const a=matches.get(q), p=a?.p;
      const velocity=k=>p ? .6*p["v"+k]+.4*a[k]/Math.max(.03,a.dt) : 0;
      const id=p?.id ?? "person"+Math.max(this.next,q.owner);
      if (!p) this.next=Math.max(this.next,q.owner)+1;
      const previous=p?.interest && {...p.interest,
        x:p.interest.x+a.dx,y:p.interest.y+a.dy};
      const track={...q,id,t,camera,size:q.size || p?.size,since:p?.since ?? t,
        vx:velocity("x"),vy:velocity("y"),previous};
      this.visible.set(q.owner,id);
      return track;
    });
    const dormant=history.filter(p=>!current.some(q=>q.id===p.id) &&
      !points.some(q=>!q.size && Math.hypot((q.x-p.x)*aspect,q.y-p.y)<(p.size || .1)));
    for (const p of dormant) p.hidden=true;
    this.tracks=[...current,...dormant].slice(0,8);
    return current;
  }
}
