// World axes follow the unmirrored camera: x right, y down, z away.
// Relative joint coordinates are local to the hand, not camera distances.
const sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]];
const length=v=>Math.hypot(...v);
const distance=(a,b)=>length(sub(a,b));
const clamp=x=>Math.min(1,Math.max(0,x));

export function reconstruct(joints,right) {
  if (joints?.length!==21 || !Number.isFinite(right) ||
      !joints.every(p=>p?.length===3 && p.every(Number.isFinite))) return null;
  const [a,b,c]=sub(joints[5],joints[17]);
  const [u,v,w]=sub(joints[9],joints[0]);
  const cross=[b*w-c*v,c*u-a*w,a*v-b*u];
  const area=length(cross);
  if (area<.00045 || Math.abs(right-.5)<.12) return null;
  const normal=cross.map(n=>n*(right>.5 ? 1 : -1)/area);
  const extension=[5,9,13,17].map(i=>{
    const chain=distance(joints[i],joints[i+1])+distance(joints[i+1],joints[i+2])+
      distance(joints[i+2],joints[i+3]);
    return distance(joints[i],joints[i+3])/Math.max(chain,1e-5);
  });
  return {joints,normal,extension,area,side:right>.5 ? "R" : "L"};
}

// Solve x_i - u_i*z_i = u_i*Z - X (and y) for camera translation.
// Centering eliminates X,Y. Unknown intrinsics make range a relative cue.
export function translation(points,joints,aspect,focal=.9) {
  const rows=[0,5,9,13,17].map(i=>{
    const u=(points[i].x-.5)/focal,v=(points[i].y-.5)/(aspect*focal);
    const [x,y,z]=joints[i];
    return [u,v,x-u*z,y-v*z];
  });
  const mean=rows[0].map((_,i)=>rows.reduce((sum,row)=>sum+row[i],0)/rows.length);
  let weight=0,numerator=0;
  for (const [u,v,x,y] of rows) {
    weight+=(u-mean[0])**2+(v-mean[1])**2;
    numerator+=(u-mean[0])*(x-mean[2])+(v-mean[1])*(y-mean[3]);
  }
  const z=numerator/weight;
  if (!(z>.08 && z<3 && weight>.0001)) return null;
  const x=mean[0]*z-mean[2],y=mean[1]*z-mean[3];
  const error=rows.reduce((sum,[u,v,a,b])=>sum+(a+x-u*z)**2+(b+y-v*z)**2,0);
  return Math.sqrt(error/rows.length)<.022 ? {x,y,z} : null;
}

export function palmSurface(points,shape,aspect) {
  if (!shape || points?.length!==21 || !points.every(p=>Number.isFinite(p.x+p.y))) return null;
  const {normal,extension,side}=shape;
  const up=-normal[1];
  const open=extension.filter(x=>x>.79).length;
  if (up<.55 || open<3) return null;
  const base=[5,9,13,17].map(i=>points[i]);
  const mean=k=>base.reduce((sum,p)=>sum+p[k],0)/4;
  const wrist=points[0];
  const x=.38*wrist.x+.62*mean("x");
  const y=.38*wrist.y+.62*mean("y");
  const span=Math.max(...[0,5,9,13,17].map(i=>points[i].x))-
    Math.min(...[0,5,9,13,17].map(i=>points[i].x));
  if (span*aspect<.065 || x<.07 || x>.93 || y<.29 || y>.94) return null;
  const slope=Math.max(-.5,Math.min(.5,normal[0]/up))*aspect;
  return {kind:"palm",id:"palm-"+side,x,y:y-.014,slope,width:span,height:.08,
    position:translation(points,shape.joints,aspect),
    wrist,normal,confidence:.45*up+.30*open/4+.25*clamp(span*aspect/.15),
    size:Math.max(.145,Math.min(.245,span*aspect*1.55))};
}

export class Supports {
  constructor() { this.clear(); }

  clear() {
    this.outcomes=new Map();
    this.visited=new Set();
    this.tracks=[];
    this.chosen=this.proposal=null;
    this.start=-Infinity;
    this.last=-Infinity;
  }

  observe(surfaces,t,aspect) {
    if (t<=this.last) return;
    this.last=t;
    const next=[];
    for (const p of surfaces) {
      const old=this.tracks.find(q=>q.id===p.id);
      const dt=old ? t-old.t : Infinity;
      const delta=old ? Math.hypot((p.x-old.x)*aspect,p.y-old.y) : 0;
      const speed=delta/Math.max(.04,dt);
      const rangeChange=old?.position && p.position ? Math.log(old.position.z/p.position.z) : 0;
      const same=dt<.2 && delta<.08 && speed<1.15 && Math.abs(rangeChange)<.28;
      const a=same ? Math.min(.95,.28+delta*14) : 1;
      const smooth=k=>same ? old[k]+a*(p[k]-old[k]) : p[k];
      const vx=same ? .65*old.vx+.35*(p.x-old.x)*aspect/dt : 0;
      const vy=same ? .65*old.vy+.35*(p.y-old.y)/dt : 0;
      next.push({...p,t,rangeChange,vx,vy,x:smooth("x"),y:smooth("y"),slope:smooth("slope"),size:smooth("size"),
        since:same ? old.since : t, speed:same ? .55*old.speed+.45*speed : 0});
    }
    this.tracks=next;
  }

  available(t) {
    return this.tracks.filter(p=>t>=p.t && t-p.t<.18 && p.t-p.since>=.34 &&
      p.confidence>.61 && p.speed<(this.chosen===p.id ? .86 : .42));
  }

  // Beta posterior for durable contact at a site. Forget across scene cuts.
  record(p,success,t) {
    if (!p?.id) return;
    const old=this.outcomes.get(p.id) || {good:1,bad:1};
    if (this.outcomes.size>=16 && !this.outcomes.has(p.id))
      this.outcomes.delete(this.outcomes.keys().next().value);
    this.outcomes.set(p.id,{good:old.good+Number(success),bad:old.bad+Number(!success),t});
  }

  expectation(id,t) {
    const o=this.outcomes.get(id);
    return o ? (o.good-o.bad)/(o.good+o.bad)*Math.exp(-Math.max(0,t-o.t)/45) : 0;
  }

  // Each physical adapter supplies a feasible patch. Selection uses the
  // same utility for all patches and has no gesture-to-action table.
  select(candidates,flight,t) {
    // A newly sampled foothold may belong to the same physical support.
    // Keep the approach while it is feasible. Other kinds of support can
    // still compete in flight. Blocked points are absent from candidates.
    if (flight.selected?.geometric && (!flight.landed || !flight.learned)) {
      const occupied=candidates.find(p=>p.id===flight.selected.id);
      if (occupied && flight.landed) {
        this.chosen=this.proposal=occupied.id;
        this.start=t;
        return occupied;
      }
      if (occupied) candidates=candidates.filter(p=>!p.geometric || p===occupied);
    }
    const {energy,curiosity,trust,rest}=flight.drives;
    const aspect=flight.aspect;
    const scores=candidates.map(p=>{
      const distance=Math.hypot((p.x-flight.x.p)*aspect,p.y-flight.y.p);
      const occupied=p.id===this.chosen;
      const novelty=p.geometric || this.visited.has(p.id) ? 0 : 1-clamp((t-p.since)/9);
      const quality=p.confidence ?? .82;
      const social=p.wrist ? trust : 0;
      const score=.32*this.expectation(p.id,t)+.55*quality+.18*energy-.16*distance-.22*(p.speed || 0)+
        (occupied ? .16+.18*(1-energy)+.24*rest :
          novelty*(.22+.42*curiosity)+social*.34);
      return {p,score};
    }).sort((a,b)=>b.score-a.score);
    const current=scores.find(s=>s.p.id===this.chosen);
    let best=scores[0];
    if (!best) {
      this.visited.clear();
      this.chosen=this.proposal=null;
      return null;
    }
    if (current && best.score<current.score+.06) best=current;
    if (best.p.id!==this.proposal) {
      this.proposal=best.p.id;
      this.start=t;
    }
    if (current && best!==current && t-this.start<.24) return current.p;
    if (current && best!==current) this.visited.add(current.p.id);
    for (const id of this.visited) if (!candidates.some(p=>p.id===id)) this.visited.delete(id);
    this.chosen=best.p.id;
    return best.p;
  }
}
