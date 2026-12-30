// Minimum-cost rectangular assignment. Each track also has a private
// unmatched column, so a weak edge cannot force a bad match.
export function assignment(costs,limit) {
  const n=costs.length;
  if (!n) return [];
  const m=costs[0].length;
  const u=new Float64Array(n+1),v=new Float64Array(m+n+1);
  const row=new Int32Array(v.length),prev=new Int32Array(v.length);
  for (let i=1;i<=n;i++) {
    const used=new Uint8Array(v.length);
    const slack=new Float64Array(v.length).fill(Infinity);
    row[0]=i;
    let j=0;
    do {
      used[j]=1;
      const a=row[j];
      let delta=Infinity,next=0;
      for (let k=1;k<v.length;k++) {
        if (used[k]) continue;
        const cost=k<=m ? costs[a-1][k-1] : k===m+a ? limit : Infinity;
        const d=cost-u[a]-v[k];
        if (d<slack[k]) {slack[k]=d;prev[k]=j;}
        if (slack[k]<delta) {delta=slack[k];next=k;}
      }
      for (let k=0;k<v.length;k++) {
        if (used[k]) {u[row[k]]+=delta;v[k]-=delta;}
        else slack[k]-=delta;
      }
      j=next;
    } while (row[j]);
    do {
      row[j]=row[prev[j]];
      j=prev[j];
    } while (j);
  }
  const matches=[];
  for (let j=1;j<=m;j++) if (row[j]) matches.push([row[j]-1,j-1]);
  return matches;
}

function detection(box) {
  const w=box.right-box.left,h=box.bottom-box.top;
  return {w,h,x:(box.left+box.right)/2,y:box.top+.18*h,clipped:box.clipped || box.top===0,
    z:box.z,appearance:box.appearance,confidence:box.confidence};
}

function residual(p,q,t,camera) {
  const dt=t-p.t;
  const registered=camera && camera.origin===p.camera?.origin;
  const dx=q.x-p.x-(registered ? camera.x-p.camera.x : 0);
  const dy=q.y-p.y-(registered ? camera.y-p.camera.y : 0);
  const ex=Math.abs(dx-p.vx*Math.min(.4,dt)),ey=Math.abs(dy-p.vy*Math.min(.4,dt));
  const w=(p.w+q.w)/2,h=(p.h+q.h)/2;
  const overlap=Math.max(0,Math.min(p.w,q.w,w-ex))*Math.max(0,Math.min(p.h,q.h,h-ey));
  const iou=overlap/(q.w*q.h+p.w*p.h-overlap);
  const scale=Math.abs(Math.log(q.h/p.h));
  const distance=Math.hypot(ex/(w+.12*dt),ey/(h+.1*dt));
  const color=p.appearance && q.appearance ?
    Math.sqrt(Math.max(0,1-p.appearance.reduce((s,x,i)=>s+x*q.appearance[i],0))) : .3;
  const invalid=scale>.65 || distance>1.25 || (dt>.4 && color>.55);
  return {dx,dy,cost:invalid ? Infinity : .45*(1-iou)+.34*distance+.36*color+.2*scale};
}

// One scene, no faces or persistent identifiers. Weak detections may
// continue a recent trajectory, but cannot initiate or revive a visit.
export class Crowd {
  tracks=[];
  observations=[];
  next=1;
  stamp=-Infinity;

  missing(id,t) {
    return this.tracks.some(p=>p.id===id && p.t<this.stamp && t-p.t<.85);
  }

  update(boxes,t,camera) {
    if (t<=this.stamp) return [];
    // Retain the raw proposals, including weak detections that cannot
    // initiate a track. A missing track alone says little about visibility.
    this.observations.push({t,boxes:boxes.map(({left,right,top,bottom})=>
      ({left,right,top,bottom}))});
    if (this.observations.length>3) this.observations.shift();
    const previousStamp=this.stamp;
    this.stamp=t;
    const live=this.tracks.filter(p=>t-p.t<.85);
    const seen=new Set(),current=[];
    const points=boxes.map(detection).filter(q=>q.w>0 && q.h>0);
    for (const strong of [true,false]) {
      const candidates=points.filter(q=>(q.confidence>=.45)===strong);
      const prior=live.filter(p=>!seen.has(p) && (strong || (p.hits>=2 && t-p.t<.3)));
      const edges=prior.map(p=>candidates.map(q=>residual(p,q,t,camera)));
      const used=new Set();
      for (const [i,j] of assignment(edges.map(r=>r.map(e=>e.cost)),strong ? .84 : .6)) {
        const p=prior[i],q=candidates[j],e=edges[i][j];
        const dt=t-p.t;
        const gap=p.t!==previousStamp;
        const velocity=(v,d)=>gap ? 0 : .55*v+.45*d/Math.max(.06,dt);
        current.push({...q,t,camera,id:p.id,since:p.since,hits:p.hits+1,
          reliability:gap ? 0 : Math.min(1,p.hits/3,q.confidence/.6),
          appearance:strong ? q.appearance ?? p.appearance : p.appearance,
          vx:velocity(p.vx,e.dx),vy:velocity(p.vy,e.dy),previous:p.interest});
        seen.add(p);
        used.add(q);
      }
      if (strong) for (const q of candidates) if (!used.has(q))
        current.push({...q,id:"personB"+this.next++,t,camera,since:t,hits:1,vx:0,vy:0});
    }
    this.tracks=[...current,...live.filter(p=>!seen.has(p))].slice(0,36);
    return current.filter(p=>p.hits>=2);
  }

  // Keep a single detector's face as an occlusion boundary. A full pose
  // also supplies collision events, so check it against recent body scans.
  portrait(sample,t) {
    const scans=this.observations.filter(s=>s.t<=t && t-s.t<=.35);
    if (scans.length<2) return sample;
    const {head,heads,pose}=sample;
    const supported=(box,nose)=>{
      if (box?.detected) return true;
      const x=nose?.x ?? (box.left+box.right)/2;
      const y=nose?.y ?? (box.top+box.bottom)/2;
      return scans.some(s=>s.boxes.some(b=>
        x>=b.left && x<=b.right && y>=b.top && y<=b.bottom));
    };
    const visible=heads?.filter(h=>supported(h,h.owner===pose?.owner ? pose?.face : null));
    if ((head || pose) && !supported(head,pose?.face))
      return {pose:null,head:null,person:null,heads:visible};
    return {...sample,heads:visible};
  }
}
