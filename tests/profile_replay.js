export function PersonVisits() {
  const counted=new WeakSet();
  let prior, start, last;
  this.count=0;
  this.sample=(time,task)=>{
    if (!task || task!==prior || time<last || time-last>.2) start=time;
    prior=task;
    last=time;
    if (task && time-start>=.5 && !counted.has(task)) {
      counted.add(task);
      this.count++;
    }
  };
}

// Loaded only by tests.video_replay --profile. Keep the same capture, controller,
// camera composition and model preparation for every lane.
function profileReplay(lane) {
  const visits=new PersonVisits();
  const timings = new Map();
  let observed, lastReason;
  const events=[];
  function event(stage,id,reason) {
    if (done || events.length>=256) return;
    events.push([Math.round(performance.now()-began*1000),stage,id??null,reason??null]);
  }
  let firstDepth, lastMap, modelArrivals = 0;
  let proposals=0, pins=0, recovered=0, trusted=0;
  function record(name, value) {
    if (!done && Number.isFinite(value)) {
      if (!timings.has(name)) timings.set(name, []);
      timings.get(name).push(value);
    }
  }
  const draw = habitat.draw.bind(habitat);
  habitat.draw = (state,live,...rest) => {
    if (live && lane === "pose") return;
    const start = performance.now();
    draw(state,live,...rest);
    if (live) record("submit",performance.now()-start);
  };
  if (lane === "render") portrait.sample = () => {};
  if (["pose","render","both"].includes(lane)) senses.sample = () => {};
  if (lane !== "full") senses.review = () => {};
  const run = senses.run.bind(senses);
  senses.run = async (route,...rest) => {
    if (lane === "depth" && route !== "depth") return;
    const start = performance.now();
    await run(route,...rest);
    record(route,performance.now()-start);
  };
  const assess = senses.assess.bind(senses);
  senses.assess = async (frame,capture) => {
    const start = performance.now();
    await assess(frame,capture);
    record(capture.options?.length ? "plan" : "scene",performance.now()-start);
  };
  return {
    sample(t,task) {
      if (audit) recordFrame(t);
      const p=attention.interests.get(task?.id);
      const goal=task?.goal;
      const close=task?.arrived && task.moving && !task.suspended && p?.kind==="company" &&
        p.since===task.since && t-p.t<.2 && goal &&
        Math.hypot(aspect*(motion.x.p-goal.x),motion.y.p-goal.y)<=.055 &&
        Math.abs(motion.z.p-(goal.z ?? task.range))<.07;
      visits.sample(sourceVideo.currentTime,close ? task : null);
      const goals=attention.goals;
      if (observed!==goals) {
        observed=goals;
        goals.trace=event;
        event("reset");
      }
      if (goals.reason!==lastReason) {
        lastReason=goals.reason;
        event("gate",null,lastReason);
      }
      const display=performance.now()/1000;
      if (senses.frameTime!=null) record("inputAge",1000*(display-senses.frameTime));
      if (senses.depth) {
        if (lastMap!==senses.depth) {
          record("firstUse",1000*(display-senses.depth.stamp));
          lastMap=senses.depth;
          if (lastMap.world?.trusted) trusted++;
          if (lastMap.patches?.length) proposals++;
          if (lastMap.patches?.some(p=>p.site)) pins++;
          if (lastMap.patches?.some(p=>p.recovered)) recovered++;
        }
        firstDepth ??= t-began;
        record("age",1000*(display-senses.depth.stamp));
      }
      if (task?.planned && task.arrived && !prior?.arrived) modelArrivals++;
    },
    async send() {
      // Keep each aggregate message within the workbench request limit.
      for (let i=0;i<events.length;i+=8)
        await post("metrics",{decisions:events.slice(i,i+8)});
      if (audit) {
        const batch=args.has("grid") ? 1 : args.has("contacts") ? 4 : 6;
        for (let i=0;i<audit.rows.length;i+=batch)
          await post("metrics",{frames:audit.rows.slice(i,i+batch)});
      }
      await post("metrics",this.report());
    },
    report() {
      const summary = {proposals,pins,recovered,trusted,personVisits:visits.count,modelArrivals,onTime:ages.filter(age=>age<=100).length};
      if (firstDepth != null) summary.firstDepth = +firstDepth.toFixed(3);
      for (const key of ["fps","elapsed","pose95","frame95","samples","poses","profiles","bands","planted",
        "depth","tracked","modelTrips","errors","inside","twoFaces"]) summary[key]=stats[key]||0;
      for (const [name,values] of timings) {
        values.sort((a,b)=>a-b);
        summary[name+"N"] = values.length;
        summary[name+"95"] = +values[Math.floor(values.length*.95)].toFixed(2);
      }
      return summary;
    },
  };
}

function recordFrame(t) {
  const task=motion.pursuit;
  const pose=t-motion.sampleTime<.2 && motion.pose;
  const recent=t-attention.crowd.stamp<.32;
  const signals=[
    !!pose, !!pose?.hands?.length, senses.hands.length>0 && t-senses.handStamp<.135,
    recent, recent && attention.crowd.tracks.some(p=>p.t===attention.crowd.stamp),
    [...attention.interests.values()].some(p=>p.kind==="company" && t-p.t<.2),
    motion.alertCause==="hand" && t<motion.alertUntil,
    !!(task?.moving && !task.suspended && task.target?.kind==="company"),
  ].reduce((bits,on,i)=>bits | (on ? 1<<i : 0),0);
  const person=task?.moving && task.id.startsWith("person") ? task : null;
  const p=attention.interests.get(person?.id);
  const visible=p && !person.suspended && p.since===person.since;
  const aim=visible ? motion.estimate(p,t) : null;
  const goal=person?.goal;
  const near=goal && Math.hypot((motion.x.p-goal.x)*aspect,motion.y.p-goal.y)<=.055 &&
    Math.abs(motion.z.p-(goal.z ?? person.range))<.07;
  const r=Math.round;
  const row=[r(t*1000),r(audit.time*1000),person ? r(person.start*1000) : null,
    aim ? r(aim.x*10000) : null,aim ? r(aim.y*10000) : null,
    visible ? r((t-p.t)*1000) : null,Number(!!near),Number(!!person?.studied),
    r(motion.x.p*10000),r(motion.y.p*10000),signals,task?.target?.kind ?? null];
  if (args.has("grid") && audit.previous!==audit.time) {
    audit.previous=audit.time;
    const map=motion.depthView;
    if (map) {
      const grid=[];
      for (let y=0;y<9;y++) for (let x=0;x<12;x++) {
        const offset=Math.floor((y+.5)*map.height/9)*map.width;
        grid.push(map.data[offset+Math.floor((x+.5)*map.width/12)]);
      }
      row.push(!!map.world?.sceneRange,grid,r(1000*(t-map.stamp)),motion.z.p);
    }
  }
  if (args.has("contacts")) {
    const chosen=motion.selected;
    row.push(motion.landed ? motion.contact : null,chosen?.kind ?? null,chosen?.site ?? null,
      motion.rigid?.size ?? Number(!!motion.candidate),motion.rigid ? [...motion.rigid.values()].filter(p=>p.ready).length : Number(!!motion.desk),
      motion.supportMap?.patches?.length ?? 0,r(motion.touchTime*1000),motion.lastRelease ?? null,
      chosen?.kind==="desk" ? [r(chosen.x*10000),r(chosen.y*10000)] : null);
  }
  audit.rows.push(row);
}
