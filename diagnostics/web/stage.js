import {Habitat} from "./habitat.js";
import {Flight} from "./flight.js";
import {Senses} from "./senses.js";
import {Attention} from "./mind.js";
import {BrowserFeed, WindowsFeed, Portrait} from "./portrait.js";

const $ = id => document.getElementById(id);
const token = document.querySelector('meta[name="capability"]').content;
const owner = crypto.randomUUID().replaceAll("-", "");
const now = () => performance.now()/1000;
const scene = $("scene");
let habitat, motion, attention, senses;
let conserve=false, restoreAt=0;
let depthStatus="", lastJournal=0, lastSave=0;
const memoryKey="companion.interactions.v2";
let active = null, live = false, closed = false;
let aspect = 16/9, selected = "browser", nextChoice = 0;
let lastTick=0;
let lastDraw = now(), frames = 0, rateStart = lastDraw;
let lastStatus = "", statusTime = 0;
let closeUp = false, drag = null, turn = 0;
const feeds = {
  browser: new BrowserFeed($("video"), frame, failed),
  windows: new WindowsFeed($("native"), post, frame, failed),
};

async function post(route, body = {}, keepalive = false) {
  const response = await fetch("/" + route, {
    method:"POST", headers:{"Content-Type":"application/json", "X-Companion":token},
    body:JSON.stringify({owner, ...body}), keepalive, cache:"no-store",
    signal:keepalive ? undefined : AbortSignal.timeout(route==="prepare" ? 120000 : 12000),
  });
  if (!response.ok) {
    const result = await response.json();
    throw new Error(result.error || "Server changed. Reload this page.");
  }
  return response;
}

const portrait = new Portrait((pose, stamp, person, head, heads, witness) => {
  if (!live) return;
  ({pose,person,head,heads}=attention.crowd.portrait({pose,person,head,heads},stamp/1000));
  motion.observe(pose, stamp/1000, now(), head, person, heads, witness);
  if (heads && motion.sampleTime===stamp/1000) attention.observePeople(
    heads,stamp/1000,pose,aspect,senses.cameraAt(stamp/1000));
  senses.observe(person, stamp/1000);
  const status = !pose ? "Searching for pose" :
    now()-stamp/1000 > .1 ? "Slow tracking" :
    motion.perch ? "Shoulder visible" : "Pose detected";
  if (status !== lastStatus && now() > statusTime) {
    $("tracker").textContent = status;
    lastStatus = status;
    statusTime = now()+.45;
  }
  return motion.sampleTime===stamp/1000 ? motion.perch : null;
}, message => {
  $("tracker").textContent = message;
  lastStatus = message;
}, light => habitat.lighting(light), (ms, matches) => motion.confirm(ms/1000,matches));

function setAspect(value) {
  aspect = value;
  scene.style.aspectRatio = String(value);
  scene.style.setProperty("--aspect", value);
  scene.style.maxWidth = value < 1.6 ? "min(100%, " + value * 68 + "vh)" : "";
}

function report(key, message) {
  if (key==="depth") depthStatus=message;
  else if ($(key).textContent!==message) $(key).textContent=message;
}

// A second view of the reconstructed scene. Projection uses relative world
// coordinates, with the first camera's forward axis pointing into the room.
function drawWorld(world) {
  const panel=$("geometry");
  if (!panel) return;
  panel.hidden=!world?.cloud;
  const canvas=$("cloud");
  const ctx=canvas.getContext("2d");
  ctx.clearRect(0,0,canvas.width,canvas.height);
  if (panel.hidden) return;
  const {width:w,height:h}=canvas;
  const yaw=Number($("azimuth").value)*Math.PI/180;
  const co=Math.cos(yaw), si=Math.sin(yaw);
  const {center,span}=world;
  function project([x,y,z]) {
    x-=center[0];
    y-=center[1];
    z-=center[2];
    const depth=x*si+z*co;
    const scale=.81*Math.min(w,1.9*h)/Math.max(span*.45,span+.29*depth);
    return [w*.5+scale*(x*co-z*si),h*.5+scale*(y*.88-depth*.46)];
  }
  function dot(p,color,r) {
    const [x,y]=project(p);
    ctx.fillStyle=color;
    ctx.beginPath();
    ctx.arc(x,y,r,0,2*Math.PI);
    ctx.fill();
  }
  for (const p of world.cloud) dot(p,"#8976cd99",2.6);
  for (const p of world.landmarks) dot(p,"#64ebf1",3.6);
  if (world.pin) {
    dot(world.pin,"#f7bd5677",14);
    dot(world.pin,"#ffe5a8",6);
  }
}

$("azimuth")?.addEventListener("input",()=>drawWorld(senses?.depth?.world));

function preview(map, desk) {
  drawWorld(map?.world);
  const canvas=$("map");
  canvas.width=map?.width ?? 1;
  canvas.height=map?.height ?? 1;
  $("noMap").hidden=Boolean(map);
  if (!map) return;
  const ctx=canvas.getContext("2d");
  const image=ctx.createImageData(map.width,map.height);
  for (let i=0;i<map.data.length;i++) {
    const value=map.data[i];
    const k=4*i;
    image.data[k]=22+value*.78;
    image.data[k+1]=21+value*.84;
    image.data[k+2]=41+value*.76;
    image.data[k+3]=255;
  }
  ctx.putImageData(image,0,0);
  ctx.fillStyle="#53eeff";
  for (const [u,v] of map.world?.points || []) ctx.fillRect(u*map.width,v*map.height,2,2);
  if (desk) {
    ctx.strokeStyle=motion.desk ? "#43ffb1" : "#ffc383";
    ctx.lineWidth=2;
    ctx.strokeRect((desk.x-desk.width/2)*map.width,(desk.y-desk.height/2)*map.height,
      desk.width*map.width,desk.height*map.height);
  }
}

function storeHabits() {
  try {
    if ($("keep").checked) localStorage.setItem(memoryKey,JSON.stringify({preferences:attention.exportMemory(),history:attention.exportHistory()}));
    else localStorage.removeItem(memoryKey);
    localStorage.removeItem("companion.habits.v1");
    $("storage").hidden=true;
  } catch {
    $("keep").checked=false;
    $("storage").hidden=false;
    $("storage").textContent="Browser storage unavailable. Check site data to clear older habits.";
  }
}

$("keep").onchange=storeHabits;
$("forget").onclick=() => {
  $("keep").checked=false;
  attention=new Attention(now());
  if (live) {
    attention.resetScene(now(),true);
    senses.attention=attention;
  }
  storeHabits();
};
$("perching").onchange=() => {
  motion.preference=$("perching").value;
  if (motion.mode==="fly") $("flight").click();
};

function resize() {
  if (scene.clientWidth && scene.clientHeight) {
    habitat.resize(scene.clientWidth,scene.clientHeight,live || conserve);
  }
}

function journal(t) {
  if (t-lastJournal<.24) return;
  lastJournal=t;
  const info=attention.summary();
  report("mood",info.mood);
  report("focus",info.focus);
  report("recall",info.recollection);
  report("favorite","Favorite · "+info.favorite);
  for (const key of ["energy","curiosity","trust"]) $(key).value=info[key];
  if (live) {
    if (portrait.latency>45 || portrait.interval>79) restoreAt=t+4;
    const limited=t<restoreAt;
    if (conserve!==limited) {
      conserve=limited;
      resize();
    }
    senses.busyPose=conserve;
    const place=motion.supports.available(t).length ? "Palm ready" : motion.desk ? "Surface ready" : motion.candidate ? "Checking surface" : "No clear surface";
    const cover=motion.coverOption(t);
    $("hide").disabled=!motion.space.cover && !cover;
    $("hide").textContent=motion.space.cover ? "Come out" : "Hide";
    $("regions").textContent=motion.space.cover ? motion.space.cover.concealed ? "Behind cover" : "Seeking cover" :
      cover ? "Cover in view" : "No clear cover";
    report("support",place+" · "+depthStatus);
    if (portrait.ready && portrait.interval) {
      report("tracker",lastStatus+" · "+Math.round(portrait.latency)+" ms · "+
        Math.round(1000/portrait.interval)+" Hz");
    }
  }
  if ($("keep").checked && t-lastSave>10) {
    lastSave=t;
    storeHabits();
  }
}

function interact(kind, point) {
  const t=now();
  attention.remember(kind,t);
  motion.act(kind,t,point);
  if ($("keep").checked) storeHabits();
}

function resetMotion() {
  motion = new Flight(live);
  motion.drawFeedback=live;
  $("cover").hidden=!live;
  motion.preference=$("perching").value;
  if (!attention) {
    attention=new Attention(now());
    try {
      const saved=JSON.parse(localStorage.getItem(memoryKey));
      $("keep").checked=Boolean(saved && attention.importHistory(saved.history) &&
        attention.importMemory(saved.preferences));
      if (!$("keep").checked) attention=new Attention(now());
    } catch {
      $("keep").checked=false;
    }
  }
  attention.resetScene(now(),live);
  depthStatus="Measuring depth";
  report("model","Vision");
  report("check","");
  report("hands",live ? "Starting hands" : "Hand tracking idle");
  report("interpret",live ? "Checking scene" : "Idle");
  report("support",live ? "Looking for surfaces" : "Waiting for a camera");
  $("flight").querySelector("span").textContent = "Fly";
}

function inspect(enabled) {
  closeUp = enabled;
  drag = null;
  turn = 0;
  scene.classList.toggle("inspect", enabled);
  $("details").setAttribute("aria-pressed", String(enabled));
  $("details").querySelector("span").textContent = enabled ? "Done" : "Inspect";
  $("details").title = enabled ? "Return to the island" : "Inspect the glider";
  if (enabled) {
    motion.act("auto", now());
    $("flight").querySelector("span").textContent = "Fly";
  }
  attention.nextTrip = now()+9;
  controls();
}

function controls() {
  const starting = active && !live;
  const windows = selected === "windows";
  $("cameraControls").classList.toggle("active", Boolean(active));
  $("capture").querySelector("span").textContent = starting ? "Cancel" :
    live ? "Stop camera" : windows ? "Start Windows camera" : "Start camera";
  $("choose").disabled = Boolean(active);
  $("source").textContent = starting ? "Opening camera" : live ? "Camera on" : "Island";
  scene.classList.toggle("active", live);
  $("details").hidden = Boolean(active);
  $("valley").hidden = live;
  $("video").hidden = !live || windows;
  $("native").hidden = !live || !windows;
  $("hint").textContent = starting ? (windows ? "Opening device 0 locally…" : "Allow video in your browser’s camera prompt.") : closeUp ? "Drag across the scene to turn the glider." : live ? "Raise a hand or hold a shoulder in view. No audio or recording." :
    "Click anywhere in the scene to guide the glider.";
}

function frame(image, width, height, time) {
  if (!active || document.hidden || closed || !width || !height) return;
  if (!live || width/height !== aspect) {
    if (live) {
      portrait.reset();
      habitat.reset();
    }
    session=null;
    live = true;
    setAspect(width/height);
    resize();
    resetMotion();
    controls();
    senses.start(motion,attention,aspect);
    if (!portrait.worker) portrait.start();
  }
  portrait.scanTiles=time/1000-attention.bodyTime>.85;
  portrait.sample(image, width, height, time);
  senses.sample(image,time);
}

let opening=0;
function stop() {
  opening++;
  $("skipPrepare").hidden=true;
  active?.stop();
  active = null;
  live = false;
  if (decisionTrace) showDecisions(now());
  portrait.reset();
  senses.reset();
  conserve=false;
  resize();
  restoreAt=0;
  $("tracker").textContent = "";
  lastStatus = "";
  habitat.lighting(null);
  setAspect(16/9);
  resetMotion();
  controls();
}

function failed(message) {
  stop();
  $("notice").hidden = false;
  $("notice").textContent = message + " Use the arrow beside Start to change the camera source.";
}

function menu(open) {
  $("choices").hidden = !open;
  $("choose").setAttribute("aria-expanded", String(open));
}

$("choose").onclick = () => menu($("choices").hidden);
for (const option of document.querySelectorAll("[data-source]")) {
  option.onclick = () => {
    selected = option.dataset.source;
    for (const other of document.querySelectorAll("[data-source]")) {
      other.setAttribute("aria-pressed", String(other === option));
    }
    $("notice").hidden = true;
    menu(false);
    controls();
  };
}
document.addEventListener("click", event => {
  if (!event.target.closest("#cameraControls")) menu(false);
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape") menu(false);
});
$("capture").onclick = async () => {
  menu(false);
  $("notice").hidden = true;
  if (active) return stop();
  if (closeUp) inspect(false);
  active = feeds[selected];
  controls();
  if (document.querySelector('meta[name="temporal"]')) {
    const request=++opening;
    $("source").textContent="Preparing GPU";
    $("hint").textContent="Loading local models before video starts. The first load may take a minute.";
    $("skipPrepare").hidden=false;
    try {
      await Promise.race([post("prepare"),new Promise(resolve=>{
        $("skipPrepare").onclick=resolve;
      })]);
    } catch {
      // A slow or missing optional model must not disable normal capture.
    }
    if (request!==opening || !active || document.hidden || closed) return;
    $("skipPrepare").hidden=true;
    $("skipPrepare").onclick=null;
    controls();
  }
  active.start();
};
$("details").onclick = () => inspect(!closeUp);
$("flight").onclick = () => {
  const auto = motion.mode === "auto";
  interact(auto ? "fly" : "auto");
  $("flight").querySelector("span").textContent = auto ? (live ? "Auto" : "Land") : "Fly";
};
$("call").onclick = () => {
  if (closeUp) inspect(false);
  interact("summon");
};
$("hide").onclick = () => motion.toggleCover(now());
$("spin").onclick = () => interact("spin", {x:motion.x.p});
$("full").onclick = () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else $("stage").requestFullscreen().catch(() => {
    $("notice").hidden = false;
    $("notice").textContent = "Fullscreen is unavailable in this browser.";
  });
};

function position(event) {
  const rect = scene.getBoundingClientRect();
  return {x:(event.clientX-rect.left)/rect.width, y:(event.clientY-rect.top)/rect.height};
}
$("render").onpointerdown = event => {
  if (!closeUp) return;
  drag = {x:event.clientX, turn};
  $("render").setPointerCapture(event.pointerId);
};
$("render").onlostpointercapture = () => { drag = null; };
$("render").onpointermove = event => {
  if (drag) {
    turn = drag.turn + (event.clientX-drag.x)*9 / scene.clientWidth;
    return;
  }
  const p = position(event);
  motion.point(p.x, p.y, now());
};
$("render").onclick = event => {
  if (closeUp) return;
  const point = position(event);
  motion.point(point.x, point.y, now());
  interact("chase", point);
  const spark = $("spark");
  spark.style.left = (point.x*100)+"%";
  spark.style.top = (point.y*100)+"%";
  spark.hidden = false;
  const effect = spark.animate([
    {opacity:1,scale:1}, {opacity:0,scale:4},
  ], {duration:780, easing:"ease-out"});
  effect.onfinish = () => { spark.hidden = true; };
};

$("powerButton").onclick = () => $("shutdown").showModal();
$("cancel").onclick = () => $("shutdown").close();
$("quit").onclick = async () => {
  $("shutdown").close();
  stop();
  try {
    await post("shutdown");
    closed = true;
    $("waiting").hidden = false;
    $("waiting").textContent = "Server stopped. Restart the local server and reload this page.";
    document.querySelector("main").inert = true;
    $("powerButton").disabled = true;
  } catch {
    $("notice").hidden = false;
    $("notice").textContent = "Server unavailable. Reload the page after restarting Companion.";
  }
};
function leave() {
  if ($("keep").checked) storeHabits();
  if (active) stop();
  else portrait.reset();
  frames = 0;
  rateStart = now();
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden) leave();
  else if (!closed && !active) {
    lastDraw = rateStart = now();
    portrait.start();
  }
});
window.addEventListener("pagehide", leave);

// Optional session counters stay in the page. No frame or track history.
const measureLive=new URLSearchParams(location.search).has("measure");
const decisionTrace=new URLSearchParams(location.search).has("decisions") ?
  document.createElement("output") : null;
if (decisionTrace) {
  decisionTrace.className="decision-trace";
  decisionTrace.setAttribute("aria-live","off");
  $("hint").parentElement.after(decisionTrace);
}

// Diagnostic text stays outside the composited video and the reviewer input.
let tracedGoals;
function showDecisions(t) {
  const goals=live && attention.goals;
  if (goals!==tracedGoals) {
    if (tracedGoals) tracedGoals.trace=null;
    tracedGoals=goals;
    decisionTrace.replaceChildren();
    decisionTrace.hidden=!goals;
    if (!goals) return;
    const history=[];
    goals.trace=(stage,id,reason)=>{
      const entry=[stage,id,reason].filter(Boolean).join(" ");
      history.push(entry);
      if (history.length>5) history.shift();
      decisionTrace.lastChild.textContent=history.join("  →  ");
    };
    decisionTrace.append(document.createElement("strong"),document.createElement("span"));
  }
  if (!goals) return;
  const current=[...attention.interests.values()].filter(p=>t-p.t<=.35);
  const task=motion.pursuit;
  const status=task ? [task.planned ? "Model" : "Local",task.id,
    task.suspended ? "reacquiring" : task.arrived && task.stableFrom!=null ? "at viewpoint" :
      task.moving ? "in flight" : "watching"].join(" · ") : goals.reason;
  decisionTrace.firstChild.textContent=current.length+" current targets · "+status;
}
// Draw current observations separately so the model never sees diagnostic labels.
const overlay=new URLSearchParams(location.search).has("tracks") ? document.createElement("canvas") : null;
if (overlay) {
  overlay.style.pointerEvents="none";
  overlay.setAttribute("aria-hidden","true");
  $("render").after(overlay);
}

function showTracks(t) {
  overlay.hidden=!live || closeUp;
  if (overlay.hidden) return;
  const width=Math.round(720*motion.aspect),height=720;
  if (overlay.width!==width || overlay.height!==height) {
    overlay.width=width;
    overlay.height=height;
  }
  const ctx=overlay.getContext("2d");
  ctx.clearRect(0,0,width,height);
  ctx.font="bold 16px system-ui";
  ctx.lineWidth=2;
  const label=(x,y,text,id)=>{
    const chosen=id && attention.goals.proposal?.id===id;
    ctx.fillStyle=ctx.strokeStyle=chosen ? "#ffc667" : "#94efd9";
    const title=chosen ? text+" · "+attention.goals.proposal.action : text;
    const w=ctx.measureText(title).width+16;
    x=Math.max(0,Math.min(width-w,x));
    y=Math.max(26,Math.min(height,y));
    ctx.fillRect(x,y-26,w,26);
    ctx.fillStyle="#102321";
    ctx.fillText(title,x+8,y-7);
  };
  if (t-motion.space.peopleStamp<.22) for (const p of motion.space.people) {
    const id=attention.people.visible.get(p.owner);
    label(p.left*width,p.top*height,id || "Face",id);
    ctx.strokeRect(p.left*width,p.top*height,(p.right-p.left)*width,(p.bottom-p.top)*height);
  }
  for (const p of attention.crowd.tracks) {
    if (p.t!==attention.crowd.stamp || t-p.t>.25 || p.hits<2) continue;
    const x=(p.x-.5*p.w)*width,y=(p.y-.18*p.h)*height;
    label(x,y,p.id,p.id);
    ctx.strokeRect(x,y,p.w*width,p.h*height);
  }
  for (const p of attention.handTracks) if (t-p.t<.135) {
    label(p.x*width,p.y*height-14,"Hand "+p.id,"hand"+p.id);
    ctx.beginPath();
    ctx.arc(p.x*width,p.y*height,10,0,2*Math.PI);
    ctx.stroke();
  }
}

let session;
function updateSession(state,t,dt) {
  if (!measureLive || !live) return;
  session ??= {start:t,next:t,coverage:0,contact:0,exits:0,plans:0,watch:0};
  if (session.landed && !state.landed) session.exits++;
  session.landed=state.landed;
  if (state.landed) session.contact+=dt;
  if (motion.depthView) session.coverage+=dt;
  if (motion.pursuit?.planned && motion.pursuit.start!==session.lastPlan) {
    session.plans++;
    session.lastPlan=motion.pursuit.start;
  }
  if (attention.goals.reason==="visual observation") session.watch+=dt;
  if (t<session.next) return;
  session.next=t+.5;
  const secs=v=>v.toFixed(1)+" s";
  $("session").textContent=[secs(t-session.start)+" elapsed",secs(session.coverage)+" depth",
    secs(session.contact)+" perched",session.exits+" departures",
    (t-motion.space.peopleStamp<.22 ? motion.space.people.length : 0)+" faces",
    (t-senses.handStamp<.135 ? senses.hands.length : 0)+" hands",
    secs(session.watch)+" visual watch",session.plans+" model trips"].join(" · ");
}

function animate(ms) {
  if (closed) return;
  requestAnimationFrame(animate);
  // The animation callback timestamp can precede an observation delivered
  // on this turn. Use the same monotonic clock as inference completion.
  const t = now();
  const dt = Math.max(0,t-lastDraw);
  if (document.hidden || ms-lastTick<1000/80 || !dt) return;
  lastTick=ms;
  lastDraw = t;
  if (live) senses.register(t);
  if (t >= nextChoice) {
    if (closeUp) attention.nextTrip = t+10;
    attention.decide(motion,t);
    if (decisionTrace) showDecisions(t);
    nextChoice = t+(live ? .075 : .11);
  }
  if (live) attention.goals.follow(attention,motion,t);
  const state = motion.step(t,dt,aspect);
  if (live) attention.goals.observe(attention,motion,t);
  state.energy=attention.energy;
  state.curiosity=attention.curiosity;
  if (attention.restUntil > t && state.landed && state.mood === "curious") state.mood = "sleepy";
  if (live) senses.composite(state,t);
  journal(t);
  habitat.draw(state, live, Math.min(dt,.06), closeUp, turn);
  if (overlay) showTracks(t);
  updateSession(state,t,dt);
  if (live) senses.review(state,t,$("render"));
  const label = state.mood === "sleepy" ? "Resting" : state.status;
  if ($("behavior").textContent !== label) $("behavior").textContent = label;
  frames++;
  if (t-rateStart >= .8) {
    $("fps").textContent = Math.round(frames/(t-rateStart))+" render fps";
    frames = 0;
    rateStart = t;
  }
}

try {
  habitat = new Habitat($("render"), $("valley"));
  senses = new Senses(token,habitat,report,preview);
  new ResizeObserver(resize).observe(scene);
  resetMotion();
  controls();
  $("waiting").hidden = true;
  requestAnimationFrame(animate);
  portrait.start();
} catch (error) {
  console.error(error);
  $("waiting").textContent = "The 3D renderer could not start. Check WebGL 2 support.";
  $("capture").disabled = true;
}
