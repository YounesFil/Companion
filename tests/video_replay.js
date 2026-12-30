// Appended only to the test server's stage module.
const localReplay=false;
const args=new URLSearchParams(location.search);
const clips=localReplay ? ["local"] : ["blocks","dog","johnny","vidyo","meeting","vidyo3","cups","coffee","juggle","foreman"];
const audit=benchAudit();
const fallback=localReplay ? "local" : "johnny";
const clip=audit ? "evaluation" : clips.includes(args.get("clip")) ? args.get("clip") : fallback;
const bench=args.has("bench");
const stats={samples:0,poses:0,candidates:0,accepted:0,draws:0,land:0,depart:0,
  planted:0,shoulder:0,desk:0,palm:0,hover:0,depth:0,hands:0,errors:0,inside:0,travel:0};
const ages=[],durations=[];
let began,prior,done=false,sourceVideo,timeline,inquiry;
const counted=new WeakSet();
const profiler=bench && typeof profileReplay==="function" ? profileReplay(args.get("lane")) : null;
async function replayStream() {
  sourceVideo?.pause();
  if (began!=null) {
    for (const key in stats) stats[key]=0;
    ages.length=durations.length=0;
    began=prior=undefined;
    done=false;
    if (timeline) timeline.clearRect(0,0,990,8);
  }
  sourceVideo=document.createElement("video");
  sourceVideo.muted=true;
  sourceVideo.loop=true;
  sourceVideo.src="/"+clip;
  await sourceVideo.play();
  return sourceVideo.captureStream();
}
function observeFrame(pose,stamp) {
  if (!began || done) return;
  ages.push(performance.now()-stamp);
  stats.samples++;
  if (pose) {
    stats.poses++;
    if (pose.profile) stats.profiles=(stats.profiles||0)+1;
    if (stats.poses===40) {
      for (const [i,j] of pose.joints.entries()) {
        stats["x"+i]=j.x; stats["y"+i]=j.y; stats["q"+i]=j.visibility;
      }
      stats.span=pose.span;
    }
  }
  if (pose?.bands && (pose.bands.left.length || pose.bands.right.length)) stats.bands=(stats.bands||0)+1;
  if (pose?.left || pose?.right) stats.candidates++;
}
const lift=Flight.prototype.lift;
Flight.prototype.lift=function(t,reason) {
  if (this.landed && this.live && !done) {
    const key=reason || "action";
    stats[key]=(stats[key]||0)+1;
  }
  return lift.call(this,t,reason);
};
function measure(s,t) {
  if (done) return;
  began ??= t;
  const dt=prior ? t-prior.time : 0;
  if (dt) durations.push(dt*1000);
  stats.draws++;
  if (motion.pose?.bands && motion.space.head) {
    const h=motion.space.head;
    const pad=.47*motion.scale/aspect;
    if ([motion.pose.left,motion.pose.right,...motion.pose.bands.left,...motion.pose.bands.right]
        .some(p=>p && (p.x<h.left-pad || p.x>h.right+pad))) stats.outside=(stats.outside||0)+dt;
  }
  if (motion.space.active(t).length) stats.objects=(stats.objects||0)+dt;
  if (motion.space.focus(t)) stats.labeled=(stats.labeled||0)+dt;
  if (t-motion.space.peopleStamp<.22 && motion.space.people.length>=2)
    stats.twoFaces=(stats.twoFaces||0)+dt;
  if (t-senses.handStamp<.135 && senses.hands.length===2)
    stats.twoHands=(stats.twoHands||0)+dt;
  if (attention.goals?.reason==="visual observation")
    stats.modelWatch=(stats.modelWatch||0)+dt;
  const task=motion.pursuit?.suspended ? null : motion.pursuit;
  profiler?.sample(t,task);
  if (task?.moving && Number.isFinite(task.target.z)) stats.ranged=(stats.ranged||0)+dt;
  if (task && task!==inquiry) stats.choices=(stats.choices||0)+1;
  if (task?.moving && !counted.has(task)) {
    counted.add(task);
    if (task.planned) stats.modelTrips=(stats.modelTrips||0)+1;
    stats.approach=(stats.approach||0)+1;
    const key=["movement","hand","detail","company"].includes(task.target.kind) ? task.target.kind : "object";
    stats[key]=(stats[key]||0)+1;
  }
  if (task?.arrived) stats.inspection=(stats.inspection||0)+dt;
  if (task?.arrived && !prior?.arrived) stats.arrived=(stats.arrived||0)+1;
  if (task?.moving && !prior?.moving && prior?.landed) stats.voluntary=(stats.voluntary||0)+1;
  if (senses.depth?.world?.cloud && $("cloud") && !$("geometry").hidden) stats.viewer=1;
  inquiry=task;
  if (motion.perch) stats.accepted++;
  if (s.landed && !prior?.landed) stats.land++;
  if (!s.landed && prior?.landed) stats.depart++;
  if (motion.contact==="shoulder" && !motion.pose) stats.blind=(stats.blind||0)+dt;
  if (s.landed) stats.longest=Math.max(stats.longest||0,t-motion.touchTime);
  if (s.landed) {stats.planted+=dt;stats[motion.contact]+=dt;}
  if (!s.landed && Math.hypot((s.x-.76)*aspect,s.y-.51)<.07) stats.hover+=dt;
  if (s.landed && motion.contact==="shoulder" && senses.person) {
    const {data,width,height}=senses.person;
    const i=Math.floor(s.x*width)+Math.floor(s.y*height)*width;
    if (data[i-3*width]<128 && data[i+3*width]>=128) stats.edge=(stats.edge||0)+dt;
  }
  if (senses.depth) stats.depth+=dt;
  if (senses.depth?.world) {
    stats.world=(stats.world||0)+dt;
    if (senses.depth.world.hybrid && motion.contact==="desk" && motion.selected?.site)
      stats.pinned=(stats.pinned||0)+dt;
    if (senses.depth.world.anchor) stats.anchor=(stats.anchor||0)+dt;
    if (senses.depth.world.tracks>=12) stats.tracked=(stats.tracked||0)+dt;
  }
  if (senses.temporal && senses.depth) stats.gpu=(stats.gpu||0)+dt;
  if (senses.hands.length) stats.hands+=dt;
  const h=motion.space.head;
  if (h && t-motion.space.headStamp<.24 && s.x>h.left && s.x<h.right &&
      s.y-s.size*.45>h.top && s.y-s.size*.45<h.bottom) stats.inside+=dt;
  if (prior && !s.landed && Math.hypot(motion.x.v*aspect,motion.y.v)<.05)
    stats.still=(stats.still||0)+dt;
  if (prior) stats.travel+=Math.hypot((prior.x-s.x)*aspect,prior.y-s.y);
  prior={...s,arrived:Boolean(task?.arrived),moving:Boolean(task?.moving)};
  if (timeline) {
    const end=(t-began)*50;
    timeline.fillStyle=task?.moving ? "#ab87ff" : s.landed ? "#38ab81" : "#a1a5b4";
    timeline.fillRect(Math.floor(end-dt*50),0,Math.ceil(dt*50)+1,8);
    $("hint").textContent="First 19.8 s · "+stats.planted.toFixed(1)+" s perched · "+stats.depart+" departures";
  }
  if (audit ? audit.time<Number(args.get("end")) : t-began<19.8) return;
  done=true;
  const p95=a=>a.sort((a,b)=>a-b)[Math.floor(a.length*.95)] || 0;
  Object.assign(stats,{elapsed:t-began,pose95:p95(ages),frame95:p95(durations),fps:stats.draws/(t-began)});
  for (const k in stats) stats[k]=Math.round(stats[k]*100)/100;
  if (profiler) profiler.send();
  else if (bench) post("metrics",{...stats,strip:Number(Boolean(timeline))});
  else $("hint").textContent="First 19.8 s · "+stats.planted+" s perched · "+(stats.longest || 0)+" s longest · "+(stats.approach||0)+" investigations";
}
if (bench) window.addEventListener("error",()=>{stats.errors++;});
$("capture").querySelector("span").textContent=localReplay ? "Play local clip" : "Play public clip";
$("choose").hidden=true;
$("powerButton").hidden=bench;
document.title="Companion · Public replay";
if (!bench || args.has("ui")) {
  const strip=document.createElement("canvas");
  strip.width=990;
  strip.height=8;
  strip.style.cssText="position:static;display:block;width:100%;height:8px;background:#78839626;border-radius:4px";
  strip.title="First 19.8 seconds. Violet indicates investigation, green contact and gray other flight.";
  strip.setAttribute("aria-label",strip.title);
  $("scene").after(strip);
  timeline=strip.getContext("2d");
  const link=document.querySelector("header a");
  const select=document.createElement("select");
  select.setAttribute("aria-label","Test footage");
  for (const id of clips) select.add(new Option(id,id,false,id===clip));
  select.onchange=()=>location.search="?clip="+select.value;
  link.before(select);
  if (location.port==="18771") {
    document.querySelector("header strong").textContent="Hybrid geometry";
    link.textContent="Try VDA";
    link.href="http://127.0.0.1:18769/?clip="+clip;
  } else if (location.port==="18769" || location.port==="18770") {
    const old=location.port==="18770";
    document.querySelector("header strong").textContent=old ? "Original replay" : "Updated replay";
    link.textContent=old ? "Try updated" : "Try original";
    link.href="http://127.0.0.1:"+(old ? 18769 : 18770)+"/?clip="+clip;
  } else link.hidden=true;
  $("hint").textContent="Public footage only · Press Play public clip to start.";
  const stopFeed=BrowserFeed.prototype.stop;
  BrowserFeed.prototype.stop=function() {
    sourceVideo?.pause();
    return stopFeed.call(this);
  };
}
if (bench) {
  let seed=19;
  Math.random=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
  setTimeout(()=>$("capture").click(),1200);
}

// Direct playback retains the decoded source timestamp, which captureStream
// replaces with a new media clock. No camera or microphone is opened.
function benchAudit() {
  if (!args.has("bench") || !args.has("end")) return null;
  const state={time:0,rows:[]};
  BrowserFeed.prototype.start=async function() {
    this.stop();
    const key=this.revision;
    sourceVideo=this.video;
    sourceVideo.src="/evaluation";
    sourceVideo.muted=true;
    const read=(stamp,info)=>{
      if (key!==this.revision || done) return;
      state.time=info.mediaTime;
      this.onFrame(sourceVideo,sourceVideo.videoWidth,sourceVideo.videoHeight,stamp,info.presentedFrames);
      this.callback=sourceVideo.requestVideoFrameCallback(read);
    };
    this.callback=sourceVideo.requestVideoFrameCallback(read);
    await sourceVideo.play();
  };
  return state;
}
