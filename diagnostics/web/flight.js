import {advanceFlight,bodyHeight,CameraPath,fixation,footprintShift,plane,receiverBelow,registerDepth,supportRange} from "./spatial.js";
import {bodyEstimate} from "./trajectory.js";
import {predict} from "./tracks.js";
import {Supports} from "./affordance.js";
import {Space, steer, clearPath} from "./space.js";

// The flight volume is camera-relative. x and y are projected sole positions
// in the image, z is distance relative to the nominal focal plane.
const clamp = (v, low, high) => Math.min(high, Math.max(low, v));
const blend = (a, b, rate, dt) => a + (b - a) * (1 - Math.exp(-rate * dt));
const ageLimit = 0.1;
function flightBounds(size,aspect,z) {
  const margin=Math.min(.36,.56*size/(aspect*z));
  return {left:margin,right:1-margin,top:size/z+.04,bottom:.86};
}
const shoulderSize=(span,aspect)=>clamp((span ?? .5)*aspect*.29,.08,.32);
const deskLease = .58;
const duration = 1.3;
const support = {x: .5, y: .76, slope: 0, confidence: 1};

// Exact critically damped response for one constant goal over this interval.
function settle(axis, target, omega, dt) {
  const delta = axis.p - target;
  const b = axis.v + omega * delta;
  const decay = Math.exp(-omega * dt);
  axis.p = target + (delta + b * dt) * decay;
  axis.v = (axis.v - omega * b * dt) * decay;
}

// Scale the response with displacement, in image-height units. Tiny changes
// inside the stationary band leave the planted foot exactly where it was.
function track(held, next, band, dt, moving=false) {
  const delta = Math.abs(next - held);
  if (delta <= band) return held;
  const speed = moving ? 42 : 3.4 + 48 * clamp((delta / band - 1.7) / 8, 0, 1) ** 2;
  return blend(held, next, speed, dt);
}

export class Flight {
  constructor(live = false) {
    this.live = live;
    this.space = new Space();
    this.supports=new Supports();
    this.drives={energy:.8,curiosity:.6,trust:.5,rest:0};
    this.selected=null;
    this.pursuit=null;
    this.scoutAt=null;
    this.scan=null;
    this.confirmation=null;
    this.sites=new Map();
    this.camera=new CameraPath();
    this.unstableSites=[];
    this.recover=null;
    this.hover = {x:.76,y:.51};
    this.aspect = 16/9;
    this.x = {p: live ? .76 : .5, v: 0};
    this.y = {p: live ? .5 : support.y, v: 0};
    this.z = {p: 1, v: 0};
    this.scale = live ? .245 : .53;
    this.flight = Number(live);
    this.landed = !live;
    this.mode = "auto";
    this.bank = this.angle = this.crouch = 0;
    this.sampleTime = this.stableFrom = this.launchTime = -Infinity;
    this.happyUntil = this.alertUntil = this.blockUntil = this.touchTime = -Infinity;
    this.perch = null;
    this.textureTime = -Infinity;
    this.side = this.raw = this.span = this.motionSpot = null;
    this.desk = this.candidate = this.contact = null;
    this.rigid = null;
    this.rigidHistory=new Map();
    this.deskTime = this.deskStart = this.followUntil = -Infinity;
    this.preference = "auto";
    this.pose = null;
    this.command = this.pointer = null;
  }

  lift(now,reason="action") {
    if (this.landed) {
      this.lastRelease=reason;
      this.landed = false;
      if (this.candidate) this.candidate.planted=false;
      this.contact = null;
      this.y.v = -.63;
      this.launchTime = now;
    }
  }

  loseSupport(now,reason="unstable") {
    if (this.contact==="shoulder" && this.selected) {
      this.recover={id:this.selected.id,x:this.x.p,y:this.y.p,until:now+1.05};
    }
    if (this.landed && now-this.touchTime<2) {
      this.supports.record(this.selected,false,now);
      if (this.contact==="desk" && this.selected) {
        const {x,y}=this.selected;
        this.unstableSites=[...this.unstableSites.slice(-7),{x,y,t:now}];
      }
    }
    // Drop the contact immediately. A missed sample gives no evidence for a
    // launch impulse or a trip back across the room to the initial station.
    this.hover={x:this.x.p,y:clamp(this.y.p-.065,.33,.83)};
    this.lift(now,reason);
    this.y.v=-.14;
  }

  get projectedSize() {
    return this.scale/this.z.p;
  }

  enableSpatial() {
    this.spatial=true;
    this.scale=bodyHeight;
  }

  registerFrame(map,thumbnail,t) {
    if (!map || t-map.stamp>.46 || t<map.stamp) {
      this.depthView=null;
      return;
    }
    this.sceneRange=!!map.world?.sceneRange;
    this.depthView=registerDepth(map,thumbnail,this.camera.between(map.reference,thumbnail));
    this.enableSpatial();
  }

  confirm(stamp, matches) {
    if (stamp <= this.sampleTime || stamp < this.textureTime) return;
    this.confirmation=matches && typeof matches==="object" ? matches : null;
    this.textureTime = matches && this.perch ? stamp : -Infinity;
  }

  corroborated(now) {
    return now >= this.textureTime && now-this.textureTime < .06 &&
      now-this.sampleTime < (this.confirmation ? .21 : .16);
  }

  // Track each side independently so a disappearing patch cannot reset
  // the age of a second, already observed landing site.
  trackSites(pose,stamp,possible,person,witness) {
    for (const side of ["right","left"]) {
      const old=this.sites.get(side);
      const options=[pose?.[side],...pose?.bands?.[side] || []].filter(possible);
      const cost=p=>{
        const prior=side===this.side && witness || old;
        const deviation=prior ? Math.abs(p.x-prior.x)*this.aspect+Math.abs(p.y-prior.y) : 0;
        const offset=Math.abs((p.offset ?? 0)-(old?.offset ?? .04));
        return deviation+offset*.55-.04*p.confidence;
      };
      // If the fit drops out, the current segmentation must still show
      // free air and solid clothing across both feet. Never renew this way.
      if (!options.length && old && this.contact==="shoulder" && side===this.side && pose?.bands && person && stamp-old.fitTime<.19 &&
          possible(old) && !pose.hands.some(q=>Math.hypot((q.x-old.x)*this.aspect,q.y-old.y)<.15)) {
        const {width,height,data}=person;
        const visible=[-.13,0,.13].every(offset=>{
          const dx=offset*this.projectedSize/this.aspect;
          const i=Math.floor((old.x+dx)*width)+width*Math.floor((old.y+dx*old.slope)*height);
          return data[i-2*width]<80 && data[i+2*width]>175;
        });
        if (visible) options.push(old);
      }
      const p=options.sort((a,b)=>cost(a)-cost(b))[0];
      const gap=stamp-old?.t;
      if (!p) {
        this.sites.delete(side);
        continue;
      }
      const same=old && gap<.21 && Math.abs(old.x-p.x)<.07 && Math.abs(old.y-p.y)<.062;
      const vx=same ? .72*old.vx+.28*(p.x-old.x)*this.aspect/gap : 0;
      const vy=same ? .72*old.vy+.28*(p.y-old.y)/gap : 0;
      this.sites.set(side,{...p,fitTime:p===old ? old.fitTime : stamp,t:stamp,since:same ? old.since : stamp,vx,vy,
        speed:Math.hypot(vx,vy),id:"shoulder-"+side,kind:"shoulder"});
    }
  }

  observe(pose, stamp, now, head, person, heads, witness) {
    if (!this.live || stamp <= this.sampleTime || stamp > now || now-stamp > ageLimit) return;
    if (pose?.owner!=null && pose.owner!==this.owner) {
      if (this.contact==="shoulder") this.loseSupport(now,"personChanged");
      this.owner=pose.owner;
      this.perch=this.raw=this.recover=this.side=null;
      this.sites.clear();
    }
    const gap = stamp - this.sampleTime;
    const continuous = gap<=ageLimit || this.corroborated(now) ||
      (this.raw?.measured && gap<=.15 && this.perch);
    this.confirmation=null;
    this.textureTime = -Infinity;
    this.sampleTime = stamp;
    this.pose = pose;
    if (pose && !head) {
      const {face,span}=pose;
      head={owner:pose.owner,since:pose.since,left:face.x-.23*span,right:face.x+.23*span,
        top:face.y-.4*span*this.aspect,bottom:face.y+.24*span*this.aspect};
    }
    this.space.protect(head,stamp,heads);
    const extent=this.spatial ? this.projectedSize : Math.max(this.landed ? this.scale : 0,shoulderSize(pose?.span,this.aspect));
    const safe=this.space.barriers(now,extent*(this.landed ? 1 : 1.07),this.aspect);
    const possible = point => point && point.confidence >= .44 &&
      point.x > .08 && point.x < .92 && point.y > .27 && point.y < .94 &&
      !safe.some(b=>point.x>b.left && point.x<b.right && point.y>b.top && point.y<b.bottom);
    const cloth=this.contact==="shoulder" && continuous && this.perch && witness;
    this.trackSites(pose,stamp,possible,person,cloth);
    const home=this.recover?.until>now ? this.recover : null;
    let side=this.side;
    if (!this.sites.has(side) || (!this.landed && !this.selected && this.sites.size>1)) {
      const value=p=>Math.min(.55,stamp-p.since)+.2*p.confidence-.22*p.speed+
        this.supports.expectation(p.id,now)-.32*Math.abs(this.x.p-p.x)+.06*Number(p===this.sites.get(side))+
        .95*Number(home?.id===p.id);
      side=[...this.sites].sort((a,b)=>value(b[1])-value(a[1]))[0]?.[0];
    }
    const next = this.sites.get(side);
    this.span = pose ? (this.span && continuous ?
      track(this.span, pose.span, .009, gap) : pose.span) : null;
    const current = this.raw;
    this.raw = next;
    const moved = current && next &&
      (Math.abs(next.y-current.y) > .062 || Math.abs(next.x-current.x) > .07);
    const rising = next && current && gap > 0 &&
      current.y - next.y > Math.max(.025, gap * .86);
    if (!next || moved || rising || !continuous || this.side !== side) {
      if (this.landed && this.contact === "shoulder") {
        if ((rising || moved) && this.side===side) this.lift(now,"motionLoss");
        else this.loseSupport(now);
        this.alertCause="support";
        this.alertUntil = now + .55;
        this.blockUntil = Math.max(this.blockUntil,now+(this.recover?.until>now ? .28 : .8));
      }
      this.perch = null;
      this.stableFrom = this.side!==side && continuous ? this.sites.get(side)?.since ?? stamp : stamp;
    }
    this.side = side;
    if (!next) return;
    const old = this.perch;
    const aspect = this.aspect;
    if (old && Math.hypot((old.x-next.x)*aspect,old.y-next.y) > .012) {
      this.followUntil = stamp+.08;
    }
    const moving = stamp < this.followUntil;
    this.perch = {
      kind: "shoulder",
      vx:this.sites.get(side).vx,vy:this.sites.get(side).vy,
      x: old ? track(old.x, next.x, .0026/aspect, gap, moving) : next.x,
      y: old ? track(old.y, next.y, .0024, gap, moving) : next.y,
      slope: old ? track(old.slope, next.slope, .055*aspect, gap) : next.slope,
    };
    if (cloth && old && next.measured && possible({...next,...cloth})) {
      // The segmented band constrains height, but its center can slide
      // sideways between poses. Transport along the measured tangent.
      const dx=cloth.x-next.x;
      const edge=next.y+next.slope*dx;
      if (Math.abs(dx)<=.07*pose.span && Math.abs(edge-cloth.y)<.025) {
        this.perch.x=cloth.x;
        this.perch.y=blend(cloth.y,edge,8,gap);
        this.perch.vx=(cloth.x-old.x)*aspect/gap;
        this.perch.vy=(cloth.y-old.y)/gap;
      }
    }
  }

  footprint(frame) {
    const p=this.candidate;
    if (this.contact!=="desk" || !p) return null;
    const flow=this.camera.between(this.contactFrame ?? this.supportMap?.reference,frame);
    if (!flow) return null;
    const x=(this.contactFrame ? this.x.p : p.x)+flow.x,y=(this.contactFrame ? this.y.p : p.y)+flow.y;
    return x>0 && x<1 && y>0 && y<1 ? {x,y,depth:p.depth} : null;
  }

  registerSupport(depth) {
    const previous=this.supportMap;
    this.supportMap=depth;
    const p=this.candidate;
    if (!p?.planted || p.geometric || !previous) return;
    const flow=this.camera.between(previous.reference,depth.reference);
    if (flow) {
      p.transported=true;
      p.x+=flow.x;
      p.y+=flow.y;
    }
    if (!depth.patches?.some(q=>q.site && q.site===p.site)) p.site=undefined;
  }

  observeSites(patches,stamp,now) {
    if (!this.live || stamp<=this.deskTime || stamp>now || now-stamp>deskLease) return;
    for (const [id,old] of this.rigidHistory) {
      if (stamp-old.observedAt>deskLease) this.rigidHistory.delete(id);
    }
    this.rigid=new Map();
    for (const p of patches) {
      if (p.continuation) {
        const pin=this.selected;
        if (this.contact==="desk" && pin?.geometric && stamp>=this.touchTime &&
            now-pin.observedAt<2*deskLease && Math.abs(p.depth-pin.depth)<.055 &&
            Math.hypot((p.x-this.x.p)*this.aspect,p.y-this.y.p)<.09) {
          this.rigid.set(pin.site,{...pin,...p,slope:p.slope*this.aspect,confirmed:false});
        }
        continue;
      }
      if (!p.geometric || !p.site || p.confidence<.6) continue;
      const old=this.rigidHistory.get(p.site);
      const continuous=old && stamp-old.observedAt<=deskLease &&
        Math.abs(p.depth-old.depth)<.12 && Math.hypot((p.x-old.x)*this.aspect,p.y-old.y)<.12;
      const since=continuous ? old.since : stamp;
      // Estimate image velocity at measurement time. Repeated renders of
      // the same depth result do not supply independent motion evidence.
      const gap=continuous ? stamp-old.observedAt : 0;
      const velocity=axis=>gap>0 ?
        blend(old["v"+axis] ?? 0,(p[axis]-old[axis])/gap,8,gap) : 0;
      const site={...p,kind:"desk",id:"surface-"+p.site,since,
        vx:velocity("x"),vy:velocity("y"),
        observedAt:stamp,slope:p.slope*this.aspect,ready:stamp-since>=.34};
      this.rigid.set(p.site,site);
      this.rigidHistory.set(p.site,site);
    }
    this.deskTime=stamp;
    this.desk=null;
    this.candidate=this.rigid.get(this.selected?.site) ?? null;
    if (this.contact==="desk" && !this.candidate?.ready) this.loseSupport(now,"planeLoss");
  }

  observeDesk(patch, stamp, now) {
    if (!this.live || stamp <= this.deskTime || stamp > now || now-stamp > deskLease) return;
    this.rigid=null;
    this.rigidHistory.clear();
    const previous = this.candidate;
    const supportValid = !patch?.revalidated || (previous?.planted &&
      stamp-previous.observedAt<=(patch.localFit ? 1.2 : .35) && previous.x===patch.x && previous.y===patch.y);
    const usable = supportValid && patch && patch.confidence >= .6 && patch.width >= .13 &&
      patch.height >= .08 && patch.x > .1 && patch.x < .9 &&
      patch.y >= .52 && patch.y <= .91 && Math.abs(patch.slope) < .4;
    const pinned=patch?.site && patch.site===previous?.site;
    const same = usable && previous && stamp-this.deskTime <= deskLease &&
      Math.abs(previous.x-patch.x) < (pinned ? .09 : .044) &&
      Math.abs(previous.y-patch.y) < (pinned ? .08 : .042) &&
      Math.abs(previous.depth-patch.depth) < .12;
    this.deskTime = stamp;
    if (!same) {
      if (this.contact === "desk") this.loseSupport(now,"planeLoss");
      this.desk = null;
      this.deskStart = stamp;
      this.candidate = usable && !patch.revalidated && !patch.continuation ? {...patch, observedAt:stamp, anchorDepth:patch.depth, anchorSlope:patch.slope, kind:"desk", slope:patch.slope*this.aspect} : null;
      return;
    }
    // Keep the original spot within the observed footprint while the plane
    // persists. Winner changes outside that patch require a fresh approach.
    if (pinned) {
      // Transport supplies fast motion. Use the map for drift correction
      // when both measurements refer to the same physical site.
      const dt=stamp-previous.sampledAt;
      const gain=previous.transported && dt>0 ? 1-Math.exp(-dt/deskLease) : 1;
      previous.x+=gain*(patch.x-previous.x);
      previous.y+=gain*(patch.y-previous.y);
    }
    previous.sampledAt=stamp;
    previous.transported=false;
    if (!patch.revalidated && !patch.continuation) {
      previous.observedAt=stamp;
      previous.anchorDepth=patch.depth;
      previous.anchorSlope=patch.slope;
    }
    previous.site=patch.site;
    previous.depth = patch.depth;
    previous.slope = .85*previous.slope + .15*patch.slope*this.aspect;
    // A single available surface can win every ranking. After short failed
    // contacts, require longer continuous evidence at that location.
    this.unstableSites=this.unstableSites.filter(p=>now-p.t<15);
    const failures=this.unstableSites.filter(p=>
      Math.hypot((p.x-previous.x)*this.aspect,p.y-previous.y)<.16).length;
    const nearby=this.unstableSites.filter(p=>
      Math.hypot((p.x-previous.x)*this.aspect,p.y-previous.y)<.38).length;
    // Recent failed approaches indicate that ranked planes are changing
    // across this view. Wait for stronger evidence at marginal sites.
    const uncertainty=clamp((.8-patch.confidence)/.2,0,1);
    const unstable=Math.min(1,this.unstableSites.length/2);
    const required=.34+.65*Math.min(3,failures)+.18*Math.min(3,nearby);
    if (stamp-this.deskStart >= required+unstable*uncertainty*.55) {
      this.desk=previous;
    }
  }

  point(x, y, now, manual=true) {
    this.pointer = {x, y, manual, until: now + 1.6};
  }

  coverOption(t) {
    return this.space.hidingPlace(t,this.projectedSize,this.aspect,{x:this.x.p,y:this.y.p},this.space.cover?.id);
  }

  toggleCover(t) {
    if (this.space.cover) {
      this.space.cover=null;
      return;
    }
    const option=this.coverOption(t);
    if (!option) return;
    this.command=null;
    this.space.cover={...option,until:t+10,started:t};
    this.lift(t);
  }

  act(kind, now, point) {
    this.pursuit=null;
    this.space.cover=null;
    if (kind === "fly" || kind === "auto") {
      this.mode = kind;
      this.command = null;
      if (kind === "fly") this.lift(now);
      return;
    }
    this.command = {kind, start: now, point};
    this.happyUntil = now + 1.6;
    this.lift(now);
  }

  supportingWrist(p,t) {
    return this.supports.available(t).some(q=>q.wrist &&
      Math.hypot((q.wrist.x-p.x)*this.aspect,q.wrist.y-p.y)<.145);
  }

  // Expand the visible hand by the character footprint about its soles.
  // The pose model has three fingertip landmarks for each wrist. When it
  // loses them, keep the original conservative wrist-only clearance.
  wristBounds(p) {
    const s=this.projectedSize, a=this.aspect;
    if (!p.tips) return {left:p.x-.17/a,right:p.x+.17/a,
      top:p.y+.4*s-.17,bottom:p.y+.4*s+.17};
    const points=[p,...p.tips];
    const xs=points.map(q=>q.x),ys=points.map(q=>q.y);
    const pad=Math.max(...p.tips.map(q=>Math.hypot((q.x-p.x)*a,q.y-p.y)))/4;
    return {left:Math.min(...xs)-(.47*s+pad)/a,right:Math.max(...xs)+(.47*s+pad)/a,
      top:Math.min(...ys)-.04*s-pad,bottom:Math.max(...ys)+s+pad};
  }

  closeWrist(t) {
    if (!this.pose || t-this.sampleTime>ageLimit) return;
    return this.pose.hands.find(p=>{
      if (this.supportingWrist(p,t) || this.space.separated(p,t)) return false;
      if (!p.tips) return Math.hypot((p.x-this.x.p)*this.aspect,
        p.y-this.y.p+this.projectedSize*.4)<.17;
      const b=this.wristBounds(p);
      return this.x.p>b.left && this.x.p<b.right && this.y.p>b.top && this.y.p<b.bottom;
    });
  }

  wristBarriers(t) {
    if (!this.pose || t-this.sampleTime>ageLimit) return [];
    return this.pose.hands.filter(p=>!this.supportingWrist(p,t) && !this.space.separated(p,t))
      .map(p=>this.wristBounds(p));
  }

  chooseSupport(t,shoulderReady) {
    const candidates=[];
    if (this.preference!=="desk" && shoulderReady) {
      const p=this.perch;
      const lead=clamp(t-this.sampleTime,0,.08);
      const tracked=this.confirmation && this.corroborated(t);
      const x=tracked ? this.confirmation.x : p.x+clamp(p.vx*lead,-.012,.012)/this.aspect;
      const y=tracked ? this.confirmation.y : p.y+clamp(p.vy*lead,-.012,.012);
      candidates.push({...p,x,y,id:"shoulder-"+this.side,since:this.stableFrom,
        confidence:this.raw.confidence});
    }
    if (this.preference!=="shoulder" && this.rigid) {
      const blocked=this.space.barriers(t,this.projectedSize,this.aspect);
      for (const p of this.rigid.values()) {
        if (p.continuation && (this.contact!=="desk" || this.selected?.site!==p.site ||
            t-p.observedAt>=2*deskLease)) continue;
        if (p.ready && !blocked.some(b=>p.x>b.left && p.x<b.right && p.y>b.top && p.y<b.bottom))
          candidates.push(p);
      }
    } else if (this.preference!=="shoulder" && this.desk) {
      candidates.push({...this.desk,id:"desk",since:this.deskStart});
    }
    if (this.preference==="auto") {
      for (const q of this.supports.available(t)) {
        const head=this.space.head;
        const reach=q.size*.48/this.aspect;
        if (head && t-this.space.headStamp<.42 && q.x>head.left-reach &&
            q.x<head.right+reach && q.y>head.top && q.y<head.bottom+q.size) continue;
        candidates.push(q);
      }
    }
    const selected=this.supports.select(candidates,this,t);
    if (this.rigid) this.desk=this.candidate=selected?.geometric ? selected : null;
    return selected;
  }

  estimate(point,t,lead=0) {
    return bodyEstimate(point,t,this.camera.poses.get(this.camera.last),lead);
  }

  // Search the clear ring around a target for a viewpoint reachable without
  // entering it. Replanning favors the current side to avoid oscillation.
  viewpoint(target,t,prior) {
    const size=this.scale, aspect=this.aspect;
    const start={x:this.x.p,y:this.y.p};
    const distance=(p,q)=>Math.hypot((p.x-q.x)*aspect,p.y-q.y);
    const aim=target.body ? this.estimate(target,t) : predict(target,t-(target.t ?? t)+.18);
    const view=this.depthView;
    const sceneRange=view?.world?.sceneRange ?? this.sceneRange;
    const measured=sceneRange && !Number.isFinite(target.z) ?
      fixation(aim,plane,view,aspect)?.range : target.z;
    const z=Number.isFinite(measured) ? (sceneRange ? measured : clamp(measured,.78,1.32)) : prior?.z;
    const nearest=Math.min(1,z ?? 1,this.z.p);
    const boxes=this.space.barriers(t,size*1.1/nearest,aspect);
    boxes.push(...this.wristBarriers(t));
    const bounds=flightBounds(size,aspect,z ?? 1);
    // A clear endpoint must still leave room for the approaching subject.
    // This is a planning exclusion only. The body box cannot supply a mask.
    if (target.body) {
      const next=this.estimate(target,t,.18);
      const rx=Math.min(target.body.w/2,.14/aspect)+.47*size/aspect;
      const ry=Math.min(.12,target.body.h*.15);
      boxes.push({left:Math.min(aim.x,next.x)-rx,right:Math.max(aim.x,next.x)+rx,
        top:Math.min(aim.y,next.y)-ry,bottom:Math.max(aim.y,next.y)+ry+size});
    }
    const r=Math.max(.23,size*1.12)/nearest;
    let best=null, cost=Infinity, fallback=null, fallbackCost=Infinity;
    // A close face or a large foreground object can cover the entire
    // preferred ring. Search farther out before abandoning an observation.
    for (const radius of [r,r*1.45,r*1.95]) {
      for (let i=0;i<16;i++) {
        const a=i*Math.PI/8;
        const q={x:aim.x+radius*Math.cos(a)/aspect,y:aim.y+radius*Math.sin(a)+size*.44,z};
        if (q.y<bounds.top || q.y>bounds.bottom || q.x<bounds.left || q.x>bounds.right ||
            boxes.some(b=>q.x>b.left && q.x<b.right && q.y>b.top && q.y<b.bottom)) continue;
        const travel=distance(start,q);
        const penalty=prior ? distance(q,prior)*2 : Math.abs(travel-.33);
        const score=penalty+.25*travel+.09*Math.max(0,Math.sin(a));
        if (!clearPath(start,q,boxes)) {
          if (score<fallbackCost) {fallback=q;fallbackCost=score;}
        } else if (score<cost) {best=q;cost=score;}
      }
      if (best) return best;
    }
    if (!fallback || distance(start,fallback)>1.1) return null;
    const waypoint=steer(start,fallback,boxes,size,aspect);
    return waypoint!==start ? fallback : null;
  }

  // Choose a second viewing angle for a stationary subject. Sample the
  // arc in image-height units and reject routes that cross a barrier.
  nextView(target,t,goal,curiosity) {
    if (curiosity<.35 || target.motion>.55) return null;
    const aspect=this.aspect;
    const dx=(goal.x-target.x)*aspect,dy=goal.y-target.y-this.scale*.44;
    const radius=Math.hypot(dx,dy);
    if (radius<.16) return null;
    let best=null,score=-Infinity;
    for (const sign of [-1,1]) {
      const angle=sign*(.58+.65*curiosity);
      const path={radius,start:t,heading:Math.atan2(dy,dx),angle,z:goal.z};
      let cost=0,from=goal;
      for (let i=1;i<=5;i++) {
        const q=this.followView(target,t,path,i/5,from);
        if (!q) {cost=Infinity;break;}
        cost+=Math.abs(q.x-.5)*.2+Math.abs(q.y-.55)*.1;
        from=q;
      }
      if (-cost>score) {best=path;score=-cost;}
    }
    return best;
  }

  followView(target,t,path,progress=clamp((t-path.start)/.85,0,1),from={x:this.x.p,y:this.y.p}) {
    const {aspect,scale}=this;
    const a=path.heading+path.angle*progress*progress*(3-2*progress);
    const q={x:target.x+path.radius*Math.cos(a)/aspect,
      y:target.y+path.radius*Math.sin(a)+scale*.44,z:path.z};
    const bounds=flightBounds(scale,aspect,q.z ?? 1);
    const boxes=this.space.barriers(t,scale*1.1/Math.min(1,q.z ?? 1,this.z.p),aspect);
    boxes.push(...this.wristBarriers(t));
    if (q.x<bounds.left || q.x>bounds.right || q.y<bounds.top || q.y>bounds.bottom ||
        !clearPath(from,q,boxes)) return null;
    return q;
  }

  // Score short, collision-free glides around observed activity. A sparse
  // visit history keeps the next viewpoint distinct even in an empty room.
  survey(t) {
    this.scoutAt ??= t+1.4;
    const from={x:this.x.p,y:this.y.p};
    if (t>=this.scoutAt) {
      const interest=this.space.focus(t) || this.motionSpot || this.pose?.hands[0] ||
        this.pose?.face || this.space.active(t).map(o=>({x:(o.left+o.right)/2,y:o.top}))[0];
      const boxes=this.space.barriers(t,this.scale*1.1,this.aspect);
      const distance=(a,b)=>Math.hypot((a.x-b.x)*this.aspect,a.y-b.y);
      const options=[];
      for (const x of [.16,.33,.5,.67,.84]) for (const y of [.38,.56,.74]) {
        const p={x,y};
        const d=distance(p,from);
        if (d<.19 || d>.84 || y<this.scale+.04 ||
            boxes.some(b=>x>b.left && x<b.right && y>b.top && y<b.bottom) ||
            !clearPath(from,p,boxes)) continue;
        const novelty=Math.min(.55,...(this.visits || []).map(q=>distance(q,p)));
        const approach=interest ? Math.abs(distance(p,interest)-.34) : 0;
        const cost=Math.abs(d-(.28+.23*this.drives.energy))+.7*approach-
          novelty*(.38+.55*this.drives.curiosity);
        options.push({p,cost,d});
      }
      const best=options.sort((a,b)=>a.cost-b.cost)[0];
      this.scoutAt=t+1;
      if (best) {
        const duration=best.d/(.12+.09*this.drives.energy);
        this.scan={start:t+.38,duration,from,to:best.p};
        this.scoutAt=t+.38+duration+1.7+2*(1-this.drives.curiosity);
        this.visits=[...(this.visits || []).slice(-3),best.p];
        if (!(this.pointer?.until>t)) this.point(best.p.x,best.p.y,t,false);
      }
    }
    if (!this.scan) return 1;
    const {start,duration,from:a,to:b}=this.scan;
    const u=clamp((t-start)/duration,0,1), f=u*u*(3-2*u);
    this.hover={x:a.x+f*(b.x-a.x),y:a.y+f*(b.y-a.y)-.038*Math.sin(Math.PI*u)};
    if (u===1) this.scan=null;
    return 1+.09*Math.sin(Math.PI*u);
  }

  step(now, seconds, aspect) {
    this.aspect = aspect;
    const dt = clamp(seconds, 0, .06);
    const t = now;
    if (this.live && now - this.sampleTime > ageLimit) {
      this.pose = null;
      const recent=this.raw?.measured && now-this.sampleTime<.15 &&
        this.raw.speed<.25;
      if (!recent && !this.corroborated(now)) {
        this.perch = this.side = this.raw = this.span = null;
        if (this.contact === "shoulder") this.loseSupport(now,"expired");
      }
    }
    if (now-this.deskTime > deskLease) {
      this.rigid=null;
      this.desk = this.candidate = null;
      if (this.contact === "desk") this.loseSupport(now,"expired");
    }
    const body = this.pose;
    const stage = !this.live;
    const recovery=this.recover?.until>now && this.perch;
    const nearby=recovery && this.recover.id===this.raw.id &&
      Math.hypot((this.recover.x-this.perch.x)*aspect,this.recover.y-this.perch.y)<.09;
    const shoulderReady=this.perch && (!recovery || nearby) &&
      this.sampleTime-this.stableFrom>=(nearby ? .2 : .38);
    const old=this.selected;
    let patch=stage ? support : this.chooseSupport(t,shoulderReady);
    this.selected=patch;
    if (this.contact && old?.id!==patch?.id) {
      if (patch) this.lift(now,"transfer");
      else this.loseSupport(now);
    }

    const view=this.depthView;
    if (patch && this.spatial) {
      patch=this.selected={...patch};
      let shift=view?.shift;
      if (patch.geometric && this.deskTime===view?.stamp) {
        shift=footprintShift(this.supportMap?.reference,this.camera.last,patch,shift) ?? shift;
      }
      if (shift && patch.kind==="desk" && this.deskTime===view.stamp) {
        patch=this.selected={...patch,x:patch.x+shift.x,y:patch.y+shift.y};
      }
      if (patch.kind==="desk" && this.contact==="desk" && this.contactFrame && this.camera.last) {
        // Attach the displayed sole to the previous video frame. Expiring a
        // depth map must never restore coordinates from its capture time.
        const step=this.camera.between(this.contactFrame,this.camera.last);
        const x=this.x.p+(step?.x ?? 0),y=this.y.p+(step?.y ?? 0);
        const linked=shift && patch.site && patch.site===old.site && this.deskTime===view.stamp;
        // For a reconstructed point, correct accumulated camera flow over
        // the measurement interval instead of the longer expiry period.
        const interval=patch.geometric ? Math.max(dt,t-this.deskTime) : deskLease;
        const gain=linked && dt>0 ? 1-Math.exp(-dt/interval) : 0;
        patch=this.selected={...patch,x:x+gain*(patch.x-x),
          y:y+gain*(patch.y-y)};
      }
      if (this.contact==="desk" && (patch.x<=0 || patch.x>=1 || patch.y<=0 || patch.y>=1)) {
        this.loseSupport(t,"outOfView");
        this.desk=this.candidate=null;
        patch=this.selected=null;
      }
      const measured=view && patch && supportRange(view,patch);
      const prior=old && old.id===patch?.id ? old.range : null;
      if (patch) patch.range=measured==null ? prior ?? this.z.p :
        prior==null ? measured : blend(prior,measured,12,dt);
    }
    const size = this.spatial ? bodyHeight : stage ? .53 : patch?.size ?? (patch?.kind === "desk" ? .225 :
      shoulderSize(this.span,aspect));
    this.scale = blend(this.scale, size, 5, dt);
    const hand = body?.hands.find(p => p.y < body.face.y + .1);
    const near = this.closeWrist(now);
    if (near) {
      this.alertCause="hand";
      this.alertUntil = now + .44;
      this.blockUntil = now + .68;
    }
    if (near) this.command = null;
    const event = this.command;
    const elapsed = event ? now - event.start : Infinity;
    if (elapsed >= duration) this.command = null;
    const phase = clamp(elapsed / duration, 0, 1);
    const arc = Math.sin(Math.PI * phase);
    let cover=this.space.cover;
    const target=cover && this.coverOption(t);
    if (target) {
      cover.x=target.x;
      cover.y=target.y;
    }
    if (cover && (near || t>=cover.until || !target)) {
      cover=this.space.cover=null;
    }
    if (near || cover || this.command || this.mode!=="auto" || patch?.wrist ||
        now>this.pursuit?.until) this.pursuit=null;
    const visit=this.pursuit?.moving && !this.pursuit.suspended ? this.pursuit : null;
    const preparing=this.pursuit && !this.landed;
    if (preparing && !visit) {
      this.pursuit.hold ??= {x:this.x.p,y:this.y.p};
      this.hover=this.pursuit.hold;
    }
    const ready = !preparing && !visit && !cover && Boolean(patch) && this.mode === "auto" && !this.command && now > this.blockUntil;
    let settled = ready && patch;
    const idle = {x: .5 + .29*Math.sin(.71*t), y: .38 + .15*Math.cos(.93*t)};
    const cursor = this.pointer?.until > now ? this.pointer : null;
    const interest=this.supports.tracks.find(p=>now-p.t<.18 && now-p.since<1.2);
    // A free scan can yield to a stable observed object. Explicit pointing
    // and an ongoing investigation retain their own targets.
    const observed=view && this.space.activity.find(p=>t-p.seen<.34 &&
      p.seen-p.since>=.16 && p.left>.005 && p.right<.995);
    const subject=cursor?.manual || cursor?.planned ? cursor : this.pursuit?.target || hand ||
      (cursor && !cursor.directed && observed && !body ? observed : cursor) || interest || body?.face || observed;
    const look=this.estimate(subject,t) || idle;
    const aim=subject && view && fixation(look,plane,view,aspect);

    const searching=this.live && !this.pursuit && !ready && !this.command && !cover && !near &&
      t>this.blockUntil && !this.perch && this.mode==="auto" && this.preference==="auto";
    if (!searching) this.scan=this.scoutAt=null;
    const range=searching ? this.survey(t) : 1;
    let x = stage ? .5 + .19*Math.sin(1.38*t) : this.hover.x;
    let y = stage ? .58 + .047*Math.sin(2.35*t) : this.hover.y + .004*Math.sin(2*t);
    let z = stage ? 1.12 + .067*Math.sin(1.2*t) : range;
    let spin = 0;
    if (settled) {
      x = patch.x;
      y = patch.y;
      // Clear the leading edge before settling the soles onto a new support.
      if (!this.landed && patch.wrist) {
        const lateral=Math.abs(this.x.p-x)*aspect;
        y-=Math.min(.12,lateral*.55);
      }
      z = patch.range ?? 1;
    } else {
      this.lift(now,visit ? "visit" : near ? "avoid" : "blocked");
      if (cover) {
        x=cover.x;
        y=cover.y;
        z=1.2;
        patch=null;
      } else if (visit) {
        // Reproject a planned offset between decision ticks, then let the
        // normal bounds and obstacle solver validate the resulting step.
        const anchor=visit.anchor;
        // Compensate for the damped controller lag only when steering.
        // Arrival and gaze refer to the present, never this intercept.
        const aim=anchor && this.estimate(visit.target,t,.18);
        x=visit.goal.x+(aim ? aim.x-anchor.x : 0);
        y=visit.goal.y+(aim ? aim.y-anchor.y : 0);
        z=visit.goal.z ?? visit.range;
        patch=null;
      } else if (this.command?.kind === "summon") {
        x = .5;
        y = .70 - .07*arc;
        z = stage ? .76 : .48;
      } else if (this.command?.kind === "spin") {
        const u = clamp((phase - .16) / .68, 0, 1);
        spin = 2*Math.PI * u*u*(3-2*u);
        x = this.command.point?.x ?? .5;
        y = .64 - .14*arc;
        z = stage ? 1.15 : .87;
      } else if (this.command?.kind === "chase") {
        x = this.command.point.x;
        y = this.command.point.y + this.scale * .4;
        z = .95 + .12*arc;
      } else if (near) {
        // Establish a refuge relative to the hand. Preserve the escape side
        // during a crossing and avoid snapping back to the old hover point.
        const side=this.refuge?.until>now ? this.refuge.side :
          this.x.p<.22 ? 1 : this.x.p>.78 ? -1 : this.x.p<near.x ? -1 : 1;
        this.refuge={side,until:now+.35};
        x=near.x+side*.32/aspect;
        y=Math.min(this.y.p,near.y-.06);
      }
      // A visible ground intersection behind the planned soles puts the
      // destination underground. Keep a body-relative clearance in flight.
      const floor=!cover && view && receiverBelow(view,{x,y,z},true);
      if (floor) y=Math.min(y,floor.y-.38*bodyHeight/z);
      const bounds=flightBounds(this.scale,aspect,z);
      x=clamp(x,bounds.left,bounds.right);
      y=clamp(y,bounds.top,bounds.bottom);
      if (near) this.hover={x,y};
    }
    const start={x:this.x.p,y:this.y.p};
    const bodySize=this.scale/Math.min(z,this.z.p);
    const boxes=stage ? [] : this.space.barriers(now,bodySize,aspect,cover?.id,settled && patch);
    if (visit) boxes.push(...this.wristBarriers(now));
    if (boxes.length) {
      // The filtered target can lag a fresh measurement into the head
      // margin. Replant only within one short, clear step on the same strip.
      const free=p=>!boxes.some(b=>p.x>b.left && p.x<b.right && p.y>b.top && p.y<b.bottom);
      const footstep=this.landed && settled && this.contact==="shoulder" && this.raw?.measured;
      const goal=footstep && !free(patch) && free(this.raw) ? this.raw : {x,y};
      const withinStep=footstep && free(goal) && clearPath(start,goal,boxes) &&
        Math.hypot((goal.x-start.x)*aspect,goal.y-start.y)<.045;
      const targetPoint=withinStep ? goal : {x,y};
      const next=withinStep ? goal : steer(start,targetPoint,boxes,bodySize,aspect);
      if (withinStep && goal===this.raw) {
        x=goal.x;
        y=goal.y;
        patch=this.selected={...patch,x,y,slope:goal.slope};
      }
      if (next!==targetPoint) {
        // An intermediate visibility-graph waypoint is part of the route.
        // Cancel only when the planner cannot take a step.
        if (visit && next===start) this.pursuit=null;
        if (this.landed) {
          this.loseSupport(t,"route");
          this.blockUntil=Math.max(this.blockUntil,t+.36);
        }
        settled=false;
        x=next.x;
        y=next.y;
        if (!this.command && !patch && !cover && !near) {
          this.hover={x,y};
          this.scan=null;
        }
      }
    }
    if (!this.landed) {
      // The critically damped response lags a moving goal by about 2/omega.
      // Match the short forecast near the target and limit speed on long legs.
      const remaining=Math.hypot((x-this.x.p)*aspect,y-this.y.p);
      const rate=visit ? clamp(2.25/Math.max(.01,remaining),2.25,10) : null;
      if (this.spatial) {
        const goal={x,y,z};
        if (settled && patch.geometric && patch.confirmed) {
          // Compensate for controller lag only while steering. Keep the
          // actual endpoint for visibility, collision and contact checks.
          const speed=Math.hypot(patch.vx*aspect,patch.vy);
          const lead=Math.min(2/8,bodySize/Math.max(speed,.001));
          const ahead={x:x+lead*patch.vx,y:y+lead*patch.vy};
          if (ahead.x>0 && ahead.x<1 && ahead.y>0 && ahead.y<1 && clearPath(start,ahead,boxes)) {
            goal.x=ahead.x;
            goal.y=ahead.y;
          }
        }
        advanceFlight(this,goal,aspect,rate ?? 8,dt,settle);
      } else {
        settle(this.x, x, rate ?? 8.4, dt);
        settle(this.y, y, rate ?? 10, dt);
        settle(this.z, z, 8, dt);
      }
      // Momentum can cut inside a corner even when the chosen segment is clear.
      if (!clearPath(start,{x:this.x.p,y:this.y.p},boxes)) {
        this.x.p=start.x;
        this.y.p=start.y;
        this.x.v=this.y.v=0;
      }
      const dx = Math.abs(this.x.p - x);
      // An airborne approach can outlive the proposal that started it.
      // Require a recent sample at the feet before committing weight.
      const fresh=patch?.kind!=="desk" ||
        (now-this.deskTime<.28 && (!patch.geometric || (patch.confirmed && patch.loadable)));
      if (settled && fresh && clearPath(start,patch,boxes) && dx < .018 && Math.abs(this.y.p-patch.y) < .019 &&
          Math.abs(this.z.p-z) < .03 && Math.abs(this.y.v) < .2) {
        x=patch.x;
        y=patch.y;
        this.landed = true;
        this.contact = patch.kind;
        if (this.contact==="desk" && this.candidate) this.candidate.planted=true;
        this.touchTime = now;
        this.learned=false;
        this.recover=null;
        this.crouch = .94;
      }
    }
    if (this.landed) {
      if (!this.learned && now-this.touchTime>=2) {
        this.supports.record(patch,true,now);
        this.learned=true;
      }
      this.x.p = x;
      this.y.p = y;
      this.z.p = z;
      this.x.v = this.y.v = this.z.v = 0;
    }
    this.contactFrame=this.contact==="desk" ? this.camera.last : null;
    this.angle = blend(this.angle,
      this.landed ? -Math.atan(patch.slope/aspect) : 0, 19, dt);
    this.crouch = blend(this.crouch, 0, 9, dt);
    this.flight = blend(this.flight, Number(!this.landed), this.landed ? 16 : 23, dt);
    this.bank = blend(this.bank, clamp(this.x.v * aspect, -1, 1), 11, dt);
    const mood = now < this.alertUntil ? "alert" :
      (now < this.happyUntil || hand) ? "happy" : "curious";
    const status = this.landed ? (stage ? "Perched" : this.contact === "desk" ? "On surface" : this.contact==="palm" ? "On palm" : "On shoulder") :
      visit ? visit.arrived ? "Observing" : "Investigating" : this.command ? "Playing" : settled ? "Landing" : near ? "Dodging" :
      cover ? cover.concealed ? "Hiding" : "Seeking cover" : this.scan ? "Exploring" : hand ? "Watching hand" : "Flying";
    return {
      receiver:!this.landed && view ? receiverBelow(view,{x:this.x.p,y:this.y.p,z:this.z.p}) : null,
      spatial:!!this.spatial,fixation:aim || null,
      time: t, x: this.x.p, y: this.y.p, z: this.z.p,
      angle: this.angle - .32*this.bank + spin,
      balance:this.landed ? clamp((patch.vx || 0)*2,-1,1) : 0,
      brace:this.landed ? clamp((patch.speed || 0)*1.8,0,1) : 0,
      size: this.scale, flight: this.flight, bank: this.bank, crouch: this.crouch,
      gazeX: clamp((look.x - this.x.p) * 3.2, -1, 1),
      gazeY: clamp((this.y.p - this.projectedSize*.58 - look.y)*2.6, -1, 1),
      mood, status, patch, landed: this.landed,
    };
  }
}
