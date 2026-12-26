import {associate,center,rangeFor,recover,consolidate} from "./tracks.js";
import {contains} from "./layers.js";
// All coordinates are unmirrored. Nearness is an ordinal per-frame cue.
// Geometry, object colour signatures and short-lived IDs survive between depth samples.
const clamp = (x,a,b) => Math.max(a,Math.min(b,x));
const inside = (p,b) => p.x>b.left && p.x<b.right && p.y>b.top && p.y<b.bottom;
const distance = (a,b,aspect) => Math.hypot((a.x-b.x)*aspect,a.y-b.y);

export function foreground(depth, person, hands, head, plane=143) {
  const {width:w,height:h,data}=depth;
  const open=new Uint8Array(data.length);
  for (let i=0;i<data.length;i++) {
    if (data[i]<190) continue;
    const x=(i%w+.5)/w, y=(Math.floor(i/w)+.5)/h;
    if (person && person.data[Math.floor(y*person.height)*person.width+Math.floor(x*person.width)]>48) continue;
    if (head && inside({x,y},head)) continue;
    if (hands.some(hand=>hand.some(p=>Math.abs(x-p.x)<.048 && Math.abs(y-p.y)<.08))) continue;
    open[i]=1;
  }
  const boxes=[], queue=new Int32Array(data.length);
  for (let i=0;i<open.length;i++) {
    if (!open[i]) continue;
    let total=0,n=0, l=w,r=0,t=h,b=0;
    function visit(j) {
      if (open[j]) {
        open[j]=0;
        queue[n++]=j;
      }
    }
    visit(i);
    for (let k=0;k<n;k++) {
      const j=queue[k], x=j%w, y=Math.floor(j/w);
      total+=data[j];
      l=Math.min(l,x); r=Math.max(r,x);
      t=Math.min(t,y); b=Math.max(b,y);
      if (x) visit(j-1);
      if (x<w-1) visit(j+1);
      visit(j-w);
      visit(j+w);
    }
    const width=(r-l+1)/w, height=(b-t+1)/h;
    if (width<.035 || height<.07 || width>.52 || width*height>.32 ||
        n<.5*(r-l+1)*(b-t+1)) continue;
    boxes.push({left:l/w,right:(r+1)/w,top:t/h,bottom:(b+1)/h,area:n,z:rangeFor(total/n,plane)});
  }
  return boxes.sort((a,b)=>b.area-a.area).slice(0,8);
}

export class Space {
  constructor() {
    this.nextId=1;
    this.clear();
  }

  clear() {
    this.event=this.motionCue=this.layer=this.context=null;
    this.palmTrail=[];
    this.waveTime=-Infinity;
    this.objects=[];
    this.activity=[];
    this.dormant=[];
    this.activityStamp=-Infinity;
    this.head=null;
    this.people=[];
    this.peopleStamp=-Infinity;
    this.stamp=this.headStamp=-Infinity;
    this.cover=null;
  }

  protect(head,stamp,heads=[]) {
    if (stamp>this.peopleStamp) {
      this.people=heads;
      this.peopleStamp=stamp;
    }
    if (!head || stamp<=this.headStamp) return;
    this.head=head;
    this.headStamp=stamp;
  }

  update(boxes,stamp,aspect) {
    if (stamp<=this.stamp) return;
    this.stamp=stamp;
    const unused=new Set(this.objects.filter(o=>stamp-o.seen<2));
    const current=[];
    const matches=associate(unused,boxes,stamp,aspect);
    for (const box of boxes) {
      const {old:match,continuous,still,vx=0,vy=0}=matches.get(box) || {};
      unused.delete(match);
      const track={...box,id:match?.id ?? this.nextId++,seen:stamp,vx,vy,
        since:continuous ? match.since : stamp,
        origin:continuous ? match.origin : center(box),
        stationary:still ? match.stationary+1 : 1,
        hits:continuous ? match.hits+1 : 1};
      if (continuous && match.hits>=2 && distance(track.origin,center(box),aspect)>.065) {
        this.event={id:track.id,time:stamp,...center(box)};
        track.origin=center(box);
      }
      current.push(track);
    }
    this.objects=current.concat([...unused]).slice(0,12);
  }

  // A recognition box invites inspection. It supplies neither a solid
  // obstacle nor a load-bearing surface without geometric evidence.
  observeActivity(boxes,stamp,aspect,depth,plane) {
    if (stamp<=this.activityStamp) return;
    this.activityStamp=stamp;
    boxes=consolidate(boxes);
    // Brief misses can preserve identity, never visibility. Current observations
    // take priority over unmatched predictions of the same category.
    const previous=[...this.activity,...this.dormant].filter(p=>stamp-p.seen<2);
    const active=this.activity.filter(p=>stamp-p.seen<.55);
    const pairs=associate(active,boxes,stamp,aspect);
    for (const [box,pair] of pairs) if (!pair.continuous) pairs.delete(box);
    const missed=boxes.filter(box=>!pairs.has(box));
    const history=this.dormant.filter(p=>stamp-p.seen<.55);
    for (const [box,pair] of associate(history,missed,stamp,aspect)) {
      if (pair.continuous && pair.residual<.085 &&
          history.filter(p=>p.label===box.label).length===1 &&
          boxes.filter(p=>p.label===box.label).length===1) pairs.set(box,pair);
    }
    const assigned=new Set([...pairs.values()].map(pair=>pair.old));
    const lost=previous.filter(p=>!assigned.has(p));
    const newBoxes=boxes.filter(box=>!pairs.has(box));
    for (const [box,pair] of recover(lost,newBoxes,stamp,aspect)) pairs.set(box,pair);
    this.activity=boxes.map(box=>{
      const {old,continuous,reliability=0,vx=0,vy=0}=pairs.get(box) || {};
      const p=center(box);
      let z;
      if (depth && Math.abs(stamp-depth.stamp)<.18) {
        const {width,height,data}=depth;
        const value=data[Math.floor(p.y*height)*width+Math.floor(p.x*width)];
        z=rangeFor(value,plane);
      }
      const reappeared=old && old.seen-old.since>=.3 && (!continuous || this.dormant.includes(old));
      const returned=reappeared ? stamp : old?.returned;
      // Co-observed alternatives can disappear for a frame during a label flip.
      const aliases=new Map(continuous ? old.aliases : []);
      for (const [name,time] of aliases) if (stamp-time>.5) aliases.delete(name);
      for (const label of box.labels) aliases.set(label,stamp);
      return {...box,...p,aliases,returned,id:old?.id ?? this.nextId++,seen:stamp,reliability,
        since:continuous ? old.since : stamp,vx,vy,z};
    });
    this.dormant=previous.filter(p=>!this.activity.some(q=>q.id===p.id)).slice(0,12);
  }

  observePalm(point,t) {
    if (!point) { this.palmTrail=[]; return; }
    const trail=this.palmTrail.filter(p=>t-p.t<.85).slice(-24);
    if (trail.length && (t-trail.at(-1).t>.18 ||
        distance(point,trail.at(-1),1)>.24)) trail.length=0;
    trail.push({...point,t});
    this.palmTrail=trail;
    // Require two opposite horizontal sweeps, not just a raised wrist.
    if (trail.length<5) return;
    const first=trail[0];
    for (const turn of trail.slice(2,-1)) {
      if (Math.abs(turn.x-first.x)>.075 && Math.abs(point.x-turn.x)>.075 &&
          (turn.x-first.x)*(point.x-turn.x)<0 && Math.abs(first.y-point.y)<.09) {
        this.waveTime=t;
        break;
      }
    }
  }

  snapshot(t) {
    return this.active(t).filter(o=>o.seen===this.stamp).map(o=>({id:o.id,...center(o),seen:o.seen,since:o.since,vx:o.vx,vy:o.vy,z:o.z}));
  }

  interpret(review,snapshot,t) {
    const activity=review.activity==="waving" && t-this.waveTime>1.5 ?
      "uncertain" : review.activity;
    const previous=this.context;
    const cell=p=>["top","middle","bottom"][Math.floor(p.y*3)]+"-"+
      ["left","center","right"][Math.floor(p.x*3)];
    const visible=this.snapshot(t);
    const matches=snapshot.filter(p=>cell(p)===review.cell &&
      visible.some(q=>p.id===q.id && (p.since!=null ? p.since===q.since : distance(p,q,1)<.09)));
    const target=matches.length===1 && review.item!=="unknown" ? matches[0] : null;
    const repeated=target && previous?.id===target.id && previous.item===review.item &&
      previous.relation===review.relation && t-previous.time<8;
    const palm=this.palmTrail.at(-1);
    const held=review.relation==="in hand";
    const plausible=!held || (palm && t-palm.t<.16 && target && distance(palm,target,1)<.22);
    this.context={time:t,activity,people:review.people,item:review.item,relation:review.relation,
      id:target?.id,confirmed:Boolean(repeated && plausible)};
    return this.context;
  }

  focus(t) {
    const cue=this.context;
    if (!cue?.confirmed || t-cue.time>6) return null;
    const live=this.snapshot(t).find(p=>p.id===cue.id);
    return live ? {...live,item:cue.item,relation:cue.relation} : null;
  }

  separated(p,t) {
    const layer=this.layer;
    return layer?.kind==="hand" && t-layer.t<.1 && t-layer.stamp<=.24 &&
      (layer.order==="front" || layer.order==="behind") && contains(layer,p,.055);
  }

  active(t) {
    return this.objects.filter(o=>o.hits>=2 && t-o.seen<.58);
  }

  // Expand obstacles by the projected body about its sole origin.
  barriers(t,size,aspect,ignore,support) {
    const layer=this.layer;
    const fresh=layer && t-layer.t<.1 && t-layer.stamp<=.24;
    const boxes=this.active(t).filter(o=>o.id!==ignore &&
      !(fresh && layer.kind==="object" && layer.order==="behind" && contains(layer,center(o))));
    if (fresh && layer.order==="contact" && layer.kind==="hand" &&
        !(support?.wrist && contains(layer,support,.05))) boxes.push(layer);
    if (this.head && t-this.headStamp<.42) boxes.unshift(this.head);
    if (t-this.peopleStamp<.42) {
      for (const p of this.people) if (p.owner!==this.head?.owner) boxes.push(p);
    }
    return boxes.map(b=>({
      left:b.left-.47*size/aspect,right:b.right+.47*size/aspect,
      top:b.top-.04*size,bottom:b.bottom+size,
    }));
  }

  hidingPlace(t,size,aspect,from,id) {
    const height=size/1.2;
    const options=[];
    for (const b of this.active(t)) {
      if (id!=null && b.id!==id) continue;
      if (b.seen!==this.stamp || t-b.seen>.46 || b.stationary<3 ||
          b.right-b.left<.9*height/aspect || b.bottom-b.top<height) continue;
      const p=center(b);
      p.y+=height*.48;
      if (p.y>.91 || this.barriers(t,size,aspect,b.id).some(a=>inside(p,a))) continue;
      options.push({...p,id:b.id,cost:distance(p,from,aspect)});
    }
    return options.sort((a,b)=>a.cost-b.cost)[0] ?? null;
  }
}

// Slab intersection checks the swept segment, including between render ticks.
function crosses(p,q,b) {
  let lo=0, hi=1;
  for (const [a,d,min,max] of [[p.x,q.x-p.x,b.left,b.right],[p.y,q.y-p.y,b.top,b.bottom]]) {
    if (Math.abs(d)<1e-8) {
      if (a<=min || a>=max) return false;
    } else {
      const u=(min-a)/d,v=(max-a)/d;
      lo=Math.max(lo,Math.min(u,v));
      hi=Math.min(hi,Math.max(u,v));
    }
  }
  return lo<hi;
}

export function clearPath(p,q,boxes) {
  return !boxes.some(b=>!inside(p,b) && crosses(p,q,b));
}

// Shortest visible corner route in the projected view. If a moving obstacle
// envelops the body, exit on the nearest free side before resuming the goal.
export function steer(p,goal,boxes,size,aspect) {
  const margin=Math.min(.28,.48*size/aspect);
  const valid=q=>q.x>=margin && q.x<=1-margin && q.y>=size && q.y<=.94 &&
    !boxes.some(b=>inside(q,b));
  const length=(a,b)=>distance(a,b,aspect);
  const occupied=boxes.find(b=>inside(p,b));
  const blocked=boxes.find(b=>inside(goal,b));
  if (occupied || blocked) {
    const b=occupied || blocked, origin=occupied ? p : goal;
    const x=clamp(origin.x,margin,1-margin), y=clamp(origin.y,size,.94);
    const exits=[{x:b.left-.018,y},{x:b.right+.018,y},{x,y:b.top-.025},{x,y:b.bottom+.025}];
    return exits.filter(q=>valid(q) && clearPath(p,q,boxes))
      .sort((a,b)=>length(p,a)-length(p,b))[0] || p;
  }
  if (clearPath(p,goal,boxes)) return goal;
  const nodes=[p,goal];
  for (const b of boxes) {
    for (const x of [b.left-.018,b.right+.018]) {
      for (const y of [b.top-.025,b.bottom+.025]) {
        if (valid({x,y})) nodes.push({x,y});
      }
    }
  }
  const costs=nodes.map(()=>Infinity), first=[], done=new Set();
  costs[0]=0;
  while (true) {
    let i=-1;
    for (let j=0;j<nodes.length;j++) {
      if (!done.has(j) && costs[j]<(costs[i] ?? Infinity)) i=j;
    }
    if (i<0) return p;
    if (i===1) return first[i];
    done.add(i);
    for (let j=1;j<nodes.length;j++) {
      if (done.has(j)) continue;
      const cost=costs[i]+length(nodes[i],nodes[j]);
      if (cost>=costs[j] || !clearPath(nodes[i],nodes[j],boxes)) continue;
      costs[j]=cost;
      first[j]=first[i] || nodes[j];
    }
  }
}
