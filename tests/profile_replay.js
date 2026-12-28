// Loaded only by tests.video_replay --profile. Keep the same capture, controller,
// camera composition and model preparation for every lane.
function profileReplay(lane) {
  const timings = new Map();
  let observed, lastReason;
  const events=[];
  function event(stage,id,reason) {
    if (done || events.length>=256) return;
    events.push([Math.round(performance.now()-began*1000),stage,id??null,reason??null]);
  }
  let firstDepth, modelArrivals = 0;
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
      if (senses.depth) {
        firstDepth ??= t-began;
        record("age",1000*(t-senses.depth.stamp));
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
      const summary = {modelArrivals,onTime:ages.filter(age=>age<=100).length};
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
