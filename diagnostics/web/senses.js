import {depthOffset,rangeFor} from "./tracks.js";
import {candidateViews, snapshotTargets} from "./goals.js";
import {plane as referencePlane,depthAt,registerDepth} from "./spatial.js";
import {reconstruct,palmSurface} from "./affordance.js";
import {decodeLayer, transport, depthOrder} from "./layers.js";
import {foreground} from "./space.js";
import {change, localMotion, selectPatch, clearFootprint, matte, visibleDepth, suggestion} from "./room.js";

const clock = () => performance.now() / 1000;

function surface(w,h) {
  return new OffscreenCanvas(w,h).getContext("2d", {alpha:false,willReadFrequently:true});
}

function sample(ctx, source) {
  const {width,height} = ctx.canvas;
  ctx.drawImage(source,0,0,width,height);
  return ctx.getImageData(0,0,width,height);
}

// Reserve initial frames for video and pose. Slow rendering delays the optional
// language pass and reduces depth and hand work without extending any lease.
export class AnalysisBudget {
  constructor(start) {
    this.start=start;
    this.last=start;
    this.recover=start;
    this.overruns=0;
  }

  draw(t) {
    const elapsed=t-this.last;
    this.last=t;
    this.overruns=elapsed>.051 ? this.overruns+1 : 0;
    if (this.overruns>=3 || elapsed>.18) this.recover=t+1.6;
  }

  interval(kind,t) {
    const age=t-this.start, limited=t<this.recover;
    if (kind==="hands") return limited ? .085 : .04;
    if (kind==="depth") return age<.42 ? Infinity : limited ? .32 : .19;
    return age<2.1 || limited ? Infinity : 4.8;
  }
}

// These lanes never wait for each other. At most one request per model can
// own input data. A cut or stop invalidates results even after fetch resolves.
export function sameContact(capture, flight) {
  return capture.kind && capture.kind===flight.contact && capture.touch===flight.touchTime &&
    Math.hypot((capture.x-flight.x.p)*flight.aspect,capture.y-flight.y.p)<.06;
}

export function confirmedMotion(motion,positions) {
  if (positions?.length!==6) return null;
  const dx=positions[4]-positions[0],dy=positions[5]-positions[1];
  if (Math.max(Math.abs(dx),Math.abs(dy))<9) return null;
  const measured=Math.abs(dx)>Math.abs(dy) ? dx>0 ? "right" : "left" : dy>0 ? "down" : "up";
  return measured===motion ? measured : null;
}

export function responseGoal(review, flight) {
  if (review.action==="approach" && !flight.pose) return "observe";
  if (review.action==="perch" && !flight.desk && !flight.perch && !flight.selected) return "observe";
  if (review.action==="rest" && !flight.landed) return "observe";
  return review.action;
}

// Test a grid over the projected core against the actual composite matte.
// A bounding box alone may describe an open frame or disconnected clutter.
export function concealed(mask,state) {
  if (!mask) return false;
  const height=state.size/(state.z ?? 1);
  let covered=0;
  for (let y=1;y<=9;y++) {
    for (let x=-3;x<=3;x++) {
      const u=Math.floor(state.x*mask.width+x*.1*height*mask.height);
      const v=Math.floor((state.y-y*.1*height)*mask.height);
      if (u>=0 && u<mask.width && mask.data[v*mask.width+u]>190) covered++;
    }
  }
  return covered>=58;
}

export function occludingHand(layer,state,map) {
  if (layer?.kind!=="hand" || layer.order!=="front" || !map) return false;
  const x=Math.floor(state.x*map.width),y=Math.floor((state.y-.035*state.size/(state.z ?? 1))*map.height);
  return Boolean(layer.mask[y*map.width+x]);
}

export function coveredFeet(mask,state) {
  if (!state.landed || !mask) return false;
  const {width,height,data}=mask;
  let covered=0;
  for (const sign of [-1,1]) {
    const dx=sign*.12*state.size/(state.z ?? 1)*height/width;
    const x=Math.floor((state.x+dx)*width);
    const y=Math.floor((state.y+dx*state.patch.slope-.035*state.size/(state.z ?? 1))*height);
    if (data[y*width+x]>190) covered++;
  }
  return covered===2;
}

// Only one target consumes SAM memory. Hands take priority over persistent
// foreground objects, followed by the head when no other target is present.
export function promptFor(space,hands,t,flight=null) {
  const hand=hands[0];
  let kind, box;
  if (hand?.length===21) {
    const xs=hand.map(p=>p.x), ys=hand.map(p=>p.y);
    kind="hand";
    box=[Math.min(...xs)-.025,Math.min(...ys)-.04,Math.max(...xs)+.025,Math.max(...ys)+.04];
  } else {
    const active=space.active(t);
    // Reserve the single segmentation slot for a potential occluder.
    // Cover and hands keep priority even outside the projected path.
    const relevant=box=>{
      if (!flight) return true;
      const {x,y,aspect,projectedSize:size}=flight;
      const endX=x.p+.24*x.v,endY=y.p+.24*y.v;
      return box.left<=Math.max(x.p,endX)+size/aspect &&
        box.right>=Math.min(x.p,endX)-size/aspect &&
        box.top<=Math.max(y.p,endY)+.5*size && box.bottom>=Math.min(y.p,endY)-1.5*size;
    };
    const object=active.find(o=>o.id===space.cover?.id) || active.find(relevant);
    const region=object || (t-space.headStamp<.14 && space.head && relevant(space.head) && space.head);
    if (!region) return "";
    kind=object ? "object" : "head";
    box=[region.left,region.top,region.right,region.bottom];
  }
  return [kind,...box.map(n=>Math.min(1,Math.max(0,n)).toFixed(4))].join(",");
}

// Match late depth replies against observations from their input frame.
// Empty detections are samples too. They invalidate an earlier positive.
export class SensorHistory {
  pose=[];
  hands=[];
  depth=[];

  // A detector can finish after a newer depth request. Read the nearest
  // observation in the detector image's coordinates, once for all subjects.
  depthFor(t,reference,camera) {
    const map=this.nearest("depth",t,.18);
    if (!map || map.reference===reference) return map;
    return registerDepth(map,reference,camera.between(map.reference,reference));
  }

  push(kind,t,value) {
    const q=this[kind];
    if (q.length && q.at(-1).t>=t) return;
    q.push({t,value});
    while (q.length>24 || t-q[0].t>.55) q.shift();
  }

  nearest(kind,t,window=.09) {
    let best;
    for (const p of this[kind]) {
      const dt=Math.abs(p.t-t);
      if (dt<window && (!best || dt<Math.abs(best.t-t))) best=p;
    }
    return best?.value;
  }
}

export class Senses {
  constructor(token, habitat, report, preview) {
    this.token = token;
    this.habitat = habitat;
    this.report = report;
    this.preview = preview;
    this.audit=surface(640,360);
    this.small = surface(160,90);
    this.detail = surface(96,64);
    this.input = surface(352,198);
    this.palms = surface(448,252);
    this.reset();
  }

  reset() {
    this.cameraHistory=[];
    this.samples=new SensorHistory();
    this.worker?.terminate();
    this.worker=null;
    this.ready=this.busy=this.busyPose=false;
    this.controller?.abort();
    this.controller=new AbortController();
    this.pending=new Set();
    this.registeredDepth=null;
    this.motionFrame=null;
    this.motionTime=-Infinity;
    this.last={objects:-Infinity,depth:-Infinity, interpret:-Infinity, hands:-Infinity, light:-Infinity};
    this.handStamp=this.personStamp=this.previousHandStamp=-Infinity;
    this.previousHands=[];
    this.current=this.source=this.blockedSince=this.suspect=null;
    this.fallback=false;
    this.sceneAfter=0;
    this.refinement=null;
    this.refineAfter=0;
    this.frames=[];
    this.retryAt=this.correctedUntil=0;
    this.registered=this.layer=this.view=this.depth=this.person=this.flight=this.attention=null;
    this.hands=[];
    this.lastMask="";
    this.masked=false;
    this.habitat.occlusion(null);
    this.preview(null);
    for (const ctx of [this.audit,this.small,this.detail,this.input,this.palms]) ctx.canvas.width=ctx.canvas.width;
  }

  cameraAt(t) {
    return this.cameraHistory.findLast(p=>p.t<=t+.001 && t-p.t<.05);
  }

  start(flight, attention, aspect) {
    this.reset();
    this.budget=new AnalysisBudget(clock());
    this.temporal=Boolean(document.querySelector('meta[name="temporal"]'));
    this.detectorReady=false;
    this.objects=Boolean(document.querySelector('meta[name="objects"]'));
    this.viewId=crypto.randomUUID();
    if (this.temporal) this.report("depth","Starting GPU depth");
    this.flight=flight;
    flight.enableSpatial();
    this.attention=attention;
    this.aspect=aspect;
    this.input.canvas.width=Math.min(352,Math.max(32,Math.round(352*aspect)));
    this.input.canvas.height=Math.min(352,Math.max(32,Math.round(352/aspect)));
    this.palms.canvas.height=Math.max(32,Math.round(448/aspect));
    const worker = this.worker = new Worker("/hand-worker.js",{type:"module"});
    const fail = () => {
      if (worker !== this.worker) return;
      worker.terminate();
      this.worker=null;
      this.ready=false;
      this.hands=[];
      this.report("hands","Hand tracking offline");
    };
    worker.onerror=fail;
    worker.onmessage=({data}) => {
      if (worker !== this.worker) return;
      if (data.kind==="failed") return fail();
      if (data.kind==="ready") {
        this.ready=true;
        this.report("hands","Watching for hands");
        return;
      }
      this.busy=false;
      const stamp=data.stamp/1000;
      if (stamp <= this.handStamp || clock()-stamp > .135) return;
      this.previousHands=this.hands;
      this.previousHandStamp=this.handStamp;
      this.handStamp=stamp;
      this.hands=data.hands;
      this.samples.push("hands",stamp,data.hands);
      const tracks=this.attention.observeHands(this.hands,data.sides,stamp,this.aspect);
      this.flight.space.observePalm(this.hands[0]?.[9],stamp);
      const surfaces=[];
      this.hands.forEach((points,i)=>{
        const joints=data.world[i]?.map(p=>[p.x,p.y,p.z]);
        let shape=reconstruct(joints,data.sides[i]);
        const gpu=this.refinement;
        if (shape && gpu && stamp-gpu.stamp<.16 && shape.side===gpu.shape.side &&
            Math.hypot(points[0].x-gpu.wrist.x,points[0].y-gpu.wrist.y)<.06 &&
            shape.normal.reduce((sum,n,k)=>sum+n*gpu.shape.normal[k],0)>.75) {
          const blend=(n,k)=>.65*n+.35*gpu.shape.normal[k];
          shape={...shape,normal:shape.normal.map(blend),
            extension:shape.extension.map((v,k)=>.65*v+.35*gpu.shape.extension[k])};
        }
        const patch=palmSurface(points,shape,this.aspect);
        if (patch && tracks[i]) surfaces.push({...patch,id:"palm-track-"+tracks[i].id});
      });
      this.flight.supports.observe(surfaces,stamp,this.aspect);
      if (data.detail) this.refine(data.detail,this.hands[0][0],stamp);
      const refined=this.refinement && stamp-this.refinement.stamp<.16;
      const status=surfaces.length ? "Open support" : this.hands.length ? "Tracking hand" : "Watching for hands";
      this.report("hands",status+(refined && this.hands.length ? " · CUDA" : ""));
    };
  }

  async refine({pixels,angle},wrist,stamp) {
    const {signal}=this.controller,pending=this.pending;
    pending.add("articulation");
    this.refineAfter=stamp+.08;
    try {
      const res=await fetch("/articulation",{method:"POST",body:pixels,cache:"no-store",
        headers:{"Content-Type":"application/octet-stream","X-Companion":this.token,
          "X-Width":"224","X-Height":"224"},
        signal:AbortSignal.any([signal,AbortSignal.timeout(15000)])});
      if (!res.ok) throw Error("Hand refinement unavailable");
      const {hand}=await res.json();
      if (signal.aborted || clock()-stamp>.16 || hand.confidence<.7) return;
      const c=Math.cos(angle),s=Math.sin(angle);
      const joints=hand.joints.map(([x,y,z])=>[c*x-s*y,s*x+c*y,z]);
      const shape=reconstruct(joints,hand.right);
      if (shape) this.refinement={shape,wrist,stamp};
    } catch {
      if (!signal.aborted) this.refineAfter=clock()+15;
    } finally { pending.delete("articulation"); }
  }

  observe(person, stamp) {
    if (stamp > this.personStamp && clock()-stamp < .135) {
      this.person=person;
      const space=this.flight.space;
      this.samples.push("pose",stamp,{person,head:space.headStamp===stamp ? space.head : null});
      this.personStamp=stamp;
    }
  }

  sample(source, ms) {
    const t=ms/1000;
    this.source=source;
    this.frameTime=t;
    const image=sample(this.small,source);
    this.current=image.data;
    if (t-this.motionTime>=.055) {
      const space=this.flight.space;
      const head=t-space.headStamp<.2 ? space.head : null;
      const spot=t-this.motionTime<.18 ?
        localMotion(this.motionFrame,image.data,head,this.flight.motionSpot) : null;
      this.flight.motionSpot=spot;
      this.motionFrame=image.data;
      this.motionTime=t;
      if (spot) {
        const mask=this.person;
        const sameFrame=mask && this.personStamp===this.flight.sampleTime && t-this.personStamp<.135;
        const onBody=sameFrame && mask.data[Math.floor(spot.y*mask.height)*mask.width+
          Math.floor(spot.x*mask.width)]>=128;
        const owner=onBody && this.flight.pose?.owner;
        this.attention.observeMotion(space,spot,t,this.aspect,owner ? this.attention.people.visible.get(owner) : null);
      }
    }
    if (t-this.last.light >= (this.busyPose ? .18 : .128)) {
      this.last.light=t;
      // At native resolution, retain the local noise and edge widths which
      // the room thumbnail averages away. Sample raw video under the model.
      const w=source.videoWidth || source.width, h=source.videoHeight || source.height;
      const focus=this.habitat.focus;
      const sx=Math.max(0,Math.min(w-96,Math.round(focus.x*w-48)));
      const sy=Math.max(0,Math.min(h-64,Math.round(focus.y*h-32)));
      this.detail.drawImage(source,sx,sy,96,64,0,0,96,64);
      this.habitat.sampleImage(image,t,this.detail.getImageData(0,0,96,64),h);
    }
    // Camera motion accumulates across the slower lighting interval.
    // Test continuity between consecutive inputs before resetting tracks.
    const {cut}=change(this.view,image.data);
    this.view=image.data;
    if (cut) {
      this.motionFrame=this.flight.motionSpot=null;
      this.controller.abort();
      this.controller=new AbortController();
      this.pending=new Set();
      this.flight.observeDesk(null,t,clock());
      this.flight.observe(null,t,clock());
      this.viewId=crypto.randomUUID();
      this.flight.space.clear();
      this.flight.scan=this.flight.scoutAt=this.flight.visits=null;
      this.flight.sites.clear();
      this.flight.camera.reset();
      this.flight.sceneRange=false;
      this.flight.depthView=null;
      this.cameraHistory=[];
      this.samples=new SensorHistory();
      this.flight.supportMap=null;
      this.flight.unstableSites=[];
      this.flight.recover=this.flight.pursuit=null;
      this.flight.supports.clear();
      this.frames=[];
      this.refinement=null;
      this.flight.command=null;
      this.attention.resetScene(clock(),true);
      this.layer=this.depth=this.person=null;
      this.previousHands=this.hands=[];
      this.suspect=this.blockedSince=null;
      this.report("check","");
      this.handStamp=this.personStamp=t;
      this.preview(null);
      this.flight.pointer=null;
      this.report("interpret","Checking scene");
    }
    this.flight.camera.push(this.current,t);
    this.cameraHistory.push(this.flight.camera.poses.get(this.current));
    if (this.cameraHistory.length>24) this.cameraHistory.shift();
    const handGap=this.hands.length ? this.budget.interval("hands",t) : this.busyPose ? .18 : .095;
    if (this.ready && !this.busy && t-this.last.hands>=handGap) {
      this.last.hands=t;
      this.busy=true;
      const {width,height}=this.palms.canvas;
      this.palms.drawImage(source,0,0,width,height);
      const bitmap=this.palms.canvas.transferToImageBitmap();
      const refine=this.temporal && t>=this.refineAfter && !this.pending.has("articulation");
      this.worker.postMessage({bitmap,stamp:ms,refine},[bitmap]);
    }
    let frame;
    if (this.objects && !this.pending.has("objects") && t-this.last.objects>=.09 &&
        t-this.budget.start>.5) {
      this.last.objects=t;
      frame=sample(this.input,source);
      this.run("objects",frame,t);
    }
    for (const route of ["depth","interpret"]) {
      if (route==="interpret" && !this.fallback) continue;
      const minimum=route==="depth" ? .36 : 8;
      const seeking=route==="depth" && this.flight.candidate;
      const interval=route==="depth" && this.temporal && t-this.budget.start>.42 ?
        (t<this.budget.recover ? .15 : .065) : seeking ? .18 : Math.max(this.budget.interval(route,t),this.busyPose ? minimum : 0);
      if (!Number.isFinite(interval)) continue;
      // Under load, keep the heavier VLM pass out of the pose startup window.
      if (this.busyPose && route==="interpret" && t-this.budget.start<5) continue;
      if (this.pending.has(route) || t-this.last[route]<interval) continue;
      this.last[route]=t;
      frame ??= sample(this.input,source);
      this.run(route,frame,t);
    }
  }

  async run(route, frame, stamp) {
    const {signal}=this.controller;
    const reference=this.current;
    const pending=this.pending;
    const temporal=this.temporal && route==="depth";
    const support=route==="depth" && this.flight.footprint(reference);
    const prompt=temporal ? promptFor(this.flight.space,stamp-this.handStamp<.135 ? this.hands : [],stamp,this.flight) : "";
    pending.add(route);
    try {
      const response=await fetch(temporal ? "/temporal" : "/"+route,{
        method:"POST",body:frame.data,cache:"no-store",
        headers:{"Content-Type":"application/octet-stream","X-Companion":this.token,
          "X-Width":String(frame.width),"X-Height":String(frame.height),
          ...(route==="objects" ? {"X-People":"1"} : {}),
          ...(support ? {"X-Footprint":[support.x,support.y,support.depth].join(",")} : {}),
          ...(temporal ? {"X-View":this.viewId,"X-Prompt":prompt} : {})},
        signal:AbortSignal.any([signal,AbortSignal.timeout(temporal || (route==="objects" && !this.detectorReady) ? 90000 : 6000)]),
      });
      if (signal.aborted || response.status===429) return;
      if (!response.ok) throw Error("Model unavailable");
      if (route==="objects") {
        const {objects,people}=await response.json();
        this.detectorReady=true;
        if (signal.aborted || clock()-stamp>.32) return;
        const plane=referencePlane;
        const map=this.samples.depthFor(stamp,reference,this.flight.camera);
        if (people) {
          // Subpixel predictions cannot establish a visible gap between
          // the subject and the edge of the actual detector input.
          for (const p of people) p.clipped=p.top*frame.height<1;
          if (map) {
            for (const p of people) {
              const value=depthAt(map,{x:(p.left+p.right)/2,y:p.top+.3*(p.bottom-p.top)});
              if (value!=null) p.z=rangeFor(value,plane,map);
            }
          }
          this.attention.observeBodies(people,stamp,this.cameraAt(stamp));
        }
        this.flight.space.observeActivity(objects,stamp,this.aspect,map,plane);
        this.attention.observeObjects(this.flight.space,stamp);
        return;
      }
      if (route==="depth") {
        const info=JSON.parse(response.headers.get("X-Depth"));
        const bytes=new Uint8Array(await response.arrayBuffer());
        const now=clock();
        if (signal.aborted || now-stamp>.45) return;
        this.depth={...info,...decodeLayer(info,bytes),reference,stamp};
        this.samples.push("depth",stamp,this.depth);
        const {person=null,head=null}=this.samples.nearest("pose",stamp) ?? {};
        const hands=this.samples.nearest("hands",stamp) ?? [];
        const space=this.flight.space;
        const plane=referencePlane;
        space.update(foreground(this.depth,person,hands,head,plane),stamp,this.aspect);
        this.attention.observeScene(space,info.world,stamp,[],null,head);
        this.flight.registerSupport(this.depth);
        if (info.world?.geometric) {
          const clear=info.patches.filter(p=>clearFootprint(p,person,hands));
          // A missing pose cannot refresh a site. A measured obstruction
          // must invalidate it immediately, even during a pose outage.
          if (clear.some(p=>p.continuation) || info.world.observed || !this.flight.rigid ||
              [...this.flight.rigid.values()].some(p=>!clearFootprint(p,person,hands))) {
            this.flight.observeSites(clear,stamp,now);
          }
          this.preview(this.depth,this.flight.candidate);
        } else {
          const desk=selectPatch(info.patches,this.flight.candidate,person,hands,this.depth);
          this.flight.observeDesk(desk,stamp,now);
          this.preview(this.depth,desk);
        }
        const label=info.world ? (info.world.hybrid ? "Hybrid · " : "StreamVGGT · ")+info.world.tracks+" tracks · "+(info.world.trusted ? info.world.mode : "pose uncertain")+" · " :
          temporal ? prompt ? "SAM + VDA · " : "VDA · " : "";
        this.report(route,label+Math.round((now-stamp)*1000)+" ms");
      } else {
        const {subject}=await response.json();
        const now=clock();
        if (signal.aborted) return;
        if (now-stamp>2.2 || change(reference,this.view).cut) {
          this.report(route,"Waiting for a fresh cue");
          return;
        }
        const goal=suggestion(subject,this.flight);
        const noticed=this.attention.consider(subject,goal,now);
        this.report(route,subject ? "Possible "+subject+(noticed ? " · "+goal : "") : "No clear cue");
      }
    } catch {
      if (!signal.aborted) {
        if (route==="objects") {
          this.objects=false;
          this.report("interpret","Object tracking unavailable");
        } else if (temporal) {
          this.temporal=false;
          this.report(route,"GPU depth unavailable · switching to CPU");
        } else {
          this.report(route,"Offline");
          this.last[route]=clock()+4;
        }
      }
    } finally {
      pending.delete(route);
    }
  }

  release(t, reason) {
    this.flight.lift(t,"review");
    this.flight.blockUntil=t+1.6;
    this.flight.alertUntil=t+.5;
    this.suspect=this.blockedSince=null;
    this.report("check",reason+" · lifting off");
  }

  // Draw the raw image and its finished transparent layer before the WebGL
  // drawing buffer is discarded. Never capture browser chrome or other tabs.
  review(state,t,layer) {
    if (this.habitat.corrected) {
      this.correctedUntil=t+1;
      this.report("check","Corrected foot alignment");
    } else if (this.correctedUntil && this.correctedUntil<t) {
      this.correctedUntil=0;
      this.report("check","");
    }
    if (!this.source || (this.fallback && t<this.retryAt) || t-this.frameTime>.12) return;
    const ctx=this.audit;
    const width=Math.min(352,Math.round(352*this.aspect));
    const height=Math.min(352,Math.round(352/this.aspect));
    const send=t>=this.retryAt && !this.pending.has("review") &&
      Number.isFinite(this.budget.interval("interpret",t));
    this.frames=this.frames.filter(f=>t-f.t<1.15);
    if (t-(this.frames.at(-1)?.t ?? -Infinity)<.38) return;
    if (ctx.canvas.width!==width) ctx.canvas.width=width;
    if (ctx.canvas.height!==height) ctx.canvas.height=height;
    ctx.drawImage(this.source,0,0,width,height);
    ctx.drawImage(layer,0,0,width,height);
    const palm=t-this.handStamp<.13 && this.hands.length===1 ? this.hands[0][9] : null;
    const data=ctx.getImageData(0,0,width,height).data;
    this.frames.push({data,t,palm,targets:snapshotTargets(this.attention,this.frameTime,this.flight)});
    if (this.frames.length>3) this.frames.shift();
    if (!send || this.frames.length<3) return;
    const positions=this.frames.every(f=>f.palm) ? this.frames.flatMap(({palm})=>
      [palm.x,palm.y].map(x=>Math.max(0,Math.min(100,Math.round(100*x))))) : [];
    const goals=this.attention.goals;
    const options=goals.alternatives(this.attention,this.flight,t);
    if (!options.length && t<this.sceneAfter) return;
    if (options.length && this.sceneAfter>0 && t>=this.sceneAfter) options.length=0;
    for (const o of options) {
      const target=this.frames[2].targets.get(o.id);
      if (target?.source) {
        o.row[1]=Math.max(0,Math.min(100,Math.round(100*target.x)));
        o.row[2]=Math.max(0,Math.min(100,Math.round(100*target.y)));
      }
    }
    const views=candidateViews(options,this.frames,this.flight,t);
    const capture={options,views,kind:this.flight.contact,touch:this.flight.touchTime,x:state.x,y:state.y,
      stamp:t,reference:this.current,tracks:this.flight.space.snapshot(t),positions};
    const batch=new Uint8Array(data.length*3);
    this.frames.forEach((frame,i)=>batch.set(frame.data,i*data.length));
    this.assess({width,height,data:batch},capture);
  }

  async assess(frame,capture) {
    const {signal}=this.controller;
    const pending=this.pending;
    pending.add("review");
    const goals=this.attention.goals;
    const question=capture.options?.length && goals.request(this.attention,capture.stamp,capture.options);
    const mode=capture.kind==="desk" ? "surface" : capture.kind || "flying";
    try {
      const {energy,curiosity,trust}=this.flight.drives || {};
      const drives=[energy,curiosity,trust].map(n=>Math.round(Math.max(0,Math.min(1,n))*100));
      const response=await fetch("/review",{method:"POST",body:frame.data,cache:"no-store",
        headers:{"Content-Type":"application/octet-stream","X-Companion":this.token,
          "X-Drives":capture.options?.length ? JSON.stringify(drives) : "",
          "X-Views":JSON.stringify(capture.views),
          "X-Tracks":JSON.stringify((capture.options || []).map(o=>o.row)),
          "X-Contact":mode,"X-Frames":"3","X-Palms":(capture.positions || []).join(","),"X-Width":String(frame.width),"X-Height":String(frame.height)},
        signal:AbortSignal.any([signal,AbortSignal.timeout(10000)])});
      if (signal.aborted) return;
      this.retryAt=clock()+1;
      if (response.status===429) return;
      if (!response.ok) throw Error("Reviewer unavailable");
      const {review,engine}=await response.json();
      if (signal.aborted) return;
      this.fallback=false;
      this.report("model","Qwen3-VL "+engine);
      if (!review) {
        goals?.trace?.("warming");
        this.report("interpret","Starting GPU");
        return;
      }
      const t=clock();
      if (t-capture.stamp>2.2 || change(capture.reference,this.current).cut) {
        goals?.trace?.("late");
        this.report("interpret","Discarded stale view");
        return;
      }
      if (this.attention.goals!==goals) return;
      if (review.objective) {
        if (!this.sceneAfter) this.sceneAfter=t;
        const proposed=goals.propose(review.objective,capture.options,capture.stamp,t);
        const plan=goals.proposal;
        const label=plan?.row[0]==="company" ? "face" : plan?.row[0];
        this.report("interpret",proposed ? "Proposed "+plan.action+" · "+label : "No visual target");
        return;
      }
      this.sceneAfter=t+(this.busyPose ? 4 : 1.9);
      const cue=review.activity && this.flight.space.interpret(review,capture.tracks || [],t);
      this.attention.contextualize(review.scene,review.focus,t,cue);
      const direction=confirmedMotion(review.motion,capture.positions);
      if (direction && this.hands.length===1 && t-this.handStamp<.13) {
        this.flight.space.motionCue={direction,point:this.hands[0][9],time:t};
      }
      const action=responseGoal(review,this.flight);
      const taken=this.attention.consider(review.scene+"/"+review.focus,action,t);
      const item=cue?.confirmed ? cue.item : review.focus;
      const activity=cue && cue.activity!=="uncertain" ? " · "+cue.activity+"?" : "";
      const people=review.people==="several" ? " · group?" : "";
      this.report("interpret",review.scene+" · "+item+people+(direction ? " · moving "+direction : activity)+(taken ? " · "+action : ""));
      const fault=review.fault;
      const suspect=sameContact(capture,this.flight) &&
        ["blocked","floating","intersecting"].includes(fault);
      if (suspect && this.suspect?.fault===fault && this.suspect.touch===capture.touch &&
          t-this.suspect.time<8) {
        this.release(t,"Repeated "+fault+" cue");
      } else {
        this.suspect=suspect ? {fault,touch:capture.touch,time:t} : null;
        if (!this.correctedUntil) this.report("check",suspect ? "Checking possible "+fault+" contact" :
          fault==="unclear" ? "Contact uncertain" : "");
      }
    } catch {
      if (signal.aborted) return;
      this.fallback=true;
      this.retryAt=clock()+15;
      goals?.trace?.("unavailable");
      this.report("model","SmolVLM · CPU");
      this.report("interpret","GPU unavailable");
    } finally {
      if (question && goals.question===question) goals.question=null;
      pending.delete("review");
    }
  }

  register(t) {
    const map=this.depth, flight=this.flight;
    if (map!==this.registeredDepth || this.registeredTime!==this.frameTime || !map || t-map.stamp>.46) {
      flight.registerFrame(map,this.current,t);
      this.registeredDepth=map;
      this.registeredTime=this.frameTime;
    }
    if (!map?.segment || t-map.stamp>.24 || t-this.frameTime>.1) {
      flight.space.layer=this.layer=this.registered=null;
      return;
    }
    if (this.registered!==map || this.registeredFrame!==this.frameTime) {
      this.registered=map;
      this.registeredFrame=this.frameTime;
      this.layer=transport(map,this.current,t);
    }
    const layer=this.layer;
    const plane=referencePlane+depthOffset(flight.z.p);
    if (layer) layer.order=depthOrder(layer,plane);
    flight.space.layer=layer;
  }

  composite(state, t) {
    this.budget.draw(t);
    if (this.depth && t-this.depth.stamp>.46) {
      this.depth=null;
      this.preview(null);
      this.report("depth","Waiting for depth");
    }
    if (t-this.last.light>.32) this.flight.motionSpot=null;
    if (t-this.handStamp>.135 && this.hands.length) {
      this.hands=[];
      this.report("hands","Watching for hands");
    }
    if (t-this.personStamp>.135) this.person=null;
    const space=this.flight.space;
    const head=t-space.headStamp<.22 ? space.head : null;
    const face=this.flight.pose?.face;
    const key=[this.flight.depthView?.stamp,this.layer?.order,this.frameTime,this.person && this.personStamp,
      head && space.headStamp,face?.x,face?.y,this.hands.length && Math.floor(t*30),this.handStamp,
      state.patch?.kind,Math.floor(state.z*10),state.landed].join("/");
    if (key===this.lastMask) return;
    this.lastMask=key;
    const people=t-space.peopleStamp<.22 ? space.people : [];
    const mask=matte({people,depth:this.flight.depthView,layer:this.layer,thumbnail:this.current,person:this.person,face,head,
      time:t,handStamp:this.handStamp,previousHands:this.previousHands,previousHandStamp:this.previousHandStamp,
      hands:this.hands,aspect:this.aspect,span:this.flight.span,state});
    this.habitat.occlusion(mask,visibleDepth(this.flight.depthView,this.current,this.layer));
    this.masked=Boolean(mask);
    const cover=space.cover;
    if (cover) {
      const arrived=Math.hypot((cover.x-state.x)*this.aspect,cover.y-state.y)<.03;
      cover.concealed=arrived && concealed(mask,state);
      if (!cover.concealed && t-cover.started>2.5) space.cover=null;
    }
    if (!coveredFeet(mask,state) || occludingHand(this.layer,state,this.depth)) this.blockedSince=null;
    else {
      this.blockedSince ??= t;
      if (t-this.blockedSince>.38) this.release(t,"Footing obscured");
    }
  }
}
