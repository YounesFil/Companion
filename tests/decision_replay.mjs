// Feed recorded model outputs to the real attention and flight controllers.
// Evaluation labels are consumed only after the trajectory has been produced.
import {createHash} from "node:crypto";
import {readFileSync} from "node:fs";
import {resolve} from "node:path";
import {pathToFileURL} from "node:url";

export async function controllers(directory) {
  const base=directory ? pathToFileURL(resolve(directory)+"/") : new URL("../diagnostics/web/",import.meta.url);
  const load=name=>import(new URL(name+".js",base));
  const [{Flight},{Attention},{foreground},{selectPatch}]=await Promise.all(
    ["flight","mind","space","room"].map(load));
  return {Flight,Attention,foreground,selectPatch};
}

export function readTrace(path) {
  const data=readFileSync(path);
  const hash=createHash("sha256").update(data).digest("hex");
  const trace=JSON.parse(data);
  if (trace.version!==1 || !(trace.fps>0) || !Number.isInteger(trace.frames) ||
      trace.frames<=0 || !trace.samples?.length) throw Error("Invalid perception trace");
  let previous=-1;
  for (const s of trace.samples) {
    s.depth=Buffer.from(s.depth,"base64");
    if (!Number.isInteger(s.frame) || s.frame<=previous || s.frame>=trace.frames ||
        s.depth.length!==14400) throw Error("Invalid sample");
    previous=s.frame;
  }
  return {...trace,hash};
}

// Frozen policy audit. Check gates in execution order without consuming RNG.
function legacyReason(a,f,p,t) {
  if (a.inquiry) return a.inquiry.id===p.id ? "engaged" : "other goal";
  if (f.command || f.space.cover || f.selected?.wrist) return "occupied";
  if (t<=a.cautionUntil || t<=f.blockUntil || t<f.alertUntil) return "caution";
  if (t<a.restUntil && f.landed) return "rest";
  if (t<a.nextInquiry) return "cooldown";
  if (a.energy<.29) return "energy";
  if (f.landed && t-f.touchTime<2) return "settling";
  if (f.pointer?.until>t) return "gaze";
  if (t-p.t>.35) return "stale";
  if (p.hits<3 || t-p.since<.32) return "evidence";
  const q=f.viewpoint(p,t);
  if (!q) return "blocked";
  const cost=Math.hypot((f.x.p-q.x)*f.aspect,f.y.p-q.y);
  if (cost<.13 || cost>1.1) return "distance";
  return "score";
}

export function replay(trace,modules,{seed=19,delay=3,geometry=true}={}) {
  const {Flight,Attention,foreground,selectPatch}=modules;
  const initial=seed, random=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
  const f=new Flight(true),a=new Attention(0,random),aspect=16/9;
  a.resetScene(0,true);
  const timeline=[],decisions=[];
  let index=0,previous=null;
  for(let i=0;i<Math.round(trace.frames*30/trace.fps);i++) {
    const t=i/30;
    while(index<trace.samples.length && trace.samples[index].frame/trace.fps<=(i-delay)/30+1e-8) {
      const sample=trace.samples[index++], stamp=sample.frame/trace.fps;
      const depth={width:160,height:90,stamp,data:sample.depth};
      if(geometry) {
        f.space.update(foreground(depth,null,[],null),stamp,aspect);
        a.observeScene(f.space,null,stamp,[],null,null);
        f.observeDesk(selectPatch(sample.patches,f.candidate,null,[],depth),stamp,t);
      }
      f.space.observeActivity(sample.objects,stamp,aspect,geometry ? depth : null,143);
      a.observeObjects(f.space,stamp);
    }
    if(i%3===0) {
      const candidates=f.space.activity.filter(o=>t-o.seen<=.32).map(o=>{
        const id="entity"+o.id,p=a.interests.get(id);
        return {id,label:o.label,hits:p?.hits||0,
          reason:!p ? "edge" : a.explain ? null : legacyReason(a,f,p,t)};
      });
      a.decide(f,t);
      for(const c of candidates) {
        if(f.pursuit?.id===c.id) c.reason="engaged";
        else if(a.explain && c.reason!=="edge") Object.assign(c,a.explain(c.id));
        else if(c.reason==="score" && f.pursuit) c.reason="outscored";
      }
      decisions.push({i,candidates});
    }
    const state=f.step(t,1/30,aspect),task=f.pursuit;
    const row={i,x:state.x,y:state.y,z:state.z,landed:state.landed,
      slow:!state.landed && Math.hypot(f.x.v*aspect,f.y.v)<.05,
      departed:Boolean(previous?.landed && !state.landed),
      start:task?.start,kind:task?.target.kind,aim:task && [task.target.x,task.target.y],
      moving:Boolean(task?.moving),arrived:Boolean(task?.arrived)};
    timeline.push(row);
    previous=row;
  }
  const digest=createHash("sha256").update(JSON.stringify([timeline,decisions])).digest("hex");
  return {seed:initial,delay,geometry,trace:trace.hash,digest,timeline,decisions};
}

if(process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) {
  const [, ,path,seed="19",delay="3",directory]=process.argv;
  if (!path || !Number.isInteger(+seed) || !Number.isInteger(+delay) || +delay<0)
    throw Error("Usage: node tests/decision_replay.mjs trace.json [seed] [delayFrames] [webDirectory]");
  console.log(JSON.stringify(replay(readTrace(path),await controllers(directory),{seed:+seed,delay:+delay})));
}
