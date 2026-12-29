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
      await post("metrics",this.report());
    },
    report() {
      const summary = {personVisits:visits.count,modelArrivals,onTime:ages.filter(age=>age<=100).length};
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
