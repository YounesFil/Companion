"use strict";

const $ = id => document.getElementById(id);
const canvas = $("image");
const ctx = canvas.getContext("2d", {alpha: false});
const token = document.querySelector('meta[name="capability"]').content;
const owner = crypto.randomUUID().replaceAll("-", "");
const count = Number($("seek").max) + 1;
const fps = 30;
const hasViewer = document.documentElement.dataset.viewer === "yes";

let ended = false;
let webcam = false;
let cameraId = null;
let opening = false;
let layer = "color";
let playing = !matchMedia("(prefers-reduced-motion: reduce)").matches;
let index = 0;
let generation = 1;
let revision = 0;
let anchorTime = performance.now();
let anchorIndex = 0;
let previousTick = null;
let lastFrame = null;
let busy = false;
let pending = true;
let sample = null;
let skips = 0;
let draws = [];

function post(route, body, keepalive = false) {
  return fetch("/" + route, {
    method: "POST", headers: {"Content-Type": "application/json", "X-Companion": token},
    body: JSON.stringify(body), cache: "no-store", keepalive,
    signal: keepalive ? undefined : AbortSignal.timeout(12000),
  });
}

async function check(response) {
  if (!response.ok) {
    const result = await response.json();
    throw new Error(result.error || "The session changed. Reload this page.");
  }
}

function notice(message = "") {
  $("notice").hidden = !message;
  $("notice").textContent = message;
}

function controls() {
  const motion = !webcam && $("scene").value !== "chart";
  const active = cameraId !== null || opening;
  $("test").ariaPressed = String(!webcam);
  $("webcam").ariaPressed = String(webcam);
  $("scene").hidden = webcam;
  $("devices").hidden = !webcam;
  $("device").disabled = active;
  $("motion").hidden = !motion;
  $("captureInfo").hidden = !webcam;
  $("layers").hidden = !motion;
  $("color").ariaPressed = String(layer === "color");
  $("depth").ariaPressed = String(layer === "depth");
  $("legend").hidden = layer !== "depth";
  $("transport").hidden = webcam;
  $("cameraBar").hidden = !webcam;
  $("live").hidden = !webcam || !active;
  if (!active) $("backend").textContent = "—";
  $("live").lastChild.textContent = lastFrame ? "Camera on" : "Opening camera";
  $("activate").classList.toggle("stop", active);
  $("activate").textContent = active ? "Stop camera" : "Start camera";
  $("cameraHint").textContent = active ? "Stops when you leave this tab." :
    "Raw input · Use Live companion for the creature.";
  $("timeLabel").textContent = webcam ? "Since first arrival" : "Simulation time";
  $("rateLabel").textContent = webcam ? "Capture rate" : "Source rate";
  $("rerun").hidden = !hasViewer || !motion;
  $("rerun").href = "/orbit.html?scene=" + $("scene").value;
  $("rerun").title = "Open the complete generated loop in a new tab";
  $("hint").textContent = webcam ? "Unmirrored preview · No audio" :
    motion ? "Click the preview to inspect a pixel." : "Each bar position marks one frame.";
  canvas.classList.toggle("inspect", motion);
  $("toggle").title = playing ? "Pause (Space)" : "Play (Space)";
  $("toggle").setAttribute("aria-label", playing ? "Pause" : "Play");
  $("toggle").querySelector("use").setAttribute("href", playing ? "#pause" : "#play");
  if (!playing && !webcam) $("draw").textContent = "Paused";
}

function clearFrame(message) {
  ctx.fillStyle = "#111217";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  $("placeholder").hidden = false;
  $("placeholder").textContent = message;
  for (const id of ["frame", "time", "draw", "skips", "rate", "latency", "height",
                    "velocity", "hits", "phase", "age", "resolution"]) $(id).textContent = "—";
  $("probe").hidden = true;
  skips = 0;
  lastFrame = null;
  draws = [];
}

function setPlayback(run, position = index, pixel = null) {
  revision++;
  playing = run;
  index = (position + count) % count;
  sample = pixel;
  $("probe").hidden = true;
  anchorTime = performance.now();
  anchorIndex = index;
  previousTick = null;
  draws = [];
  $("draw").textContent = "—";
  pending = true;
  controls();
}

function selectInput(useCamera) {
  if (webcam) stopCamera();
  generation++;
  webcam = useCamera;
  layer = "color";
  clearFrame(webcam ? "Camera off" : "Preparing scene…");
  notice();
  setPlayback(!webcam && !matchMedia("(prefers-reduced-motion: reduce)").matches, 0);
}

function changeLayer(name) {
  if (webcam || $("scene").value === "chart" || layer === name) return;
  layer = name;
  setPlayback(playing, index, sample);
}

async function startCamera() {
  if (!$("device").reportValidity()) return;
  notice();
  const key = ++revision;
  opening = true;
  clearFrame("Opening camera…");
  controls();
  try {
    const response = await post("start", {owner, device: $("device").valueAsNumber});
    await check(response);
    const {generation: id} = await response.json();
    if (revision !== key || document.hidden) {
      await post("stop", {owner, generation: id}, true);
      return;
    }
    cameraId = id;
  } catch (error) {
    if (revision === key) {
      clearFrame("Camera off");
      notice(error.message);
    }
  } finally {
    if (revision === key) {
      opening = false;
      controls();
    }
  }
}

function stopCamera() {
  revision++;
  if (cameraId !== null) {
    post("stop", {owner, generation: cameraId}, true).catch(() => {
      notice("Connection lost. The camera lease expires automatically.");
    });
  }
  opening = false;
  cameraId = null;
  clearFrame("Camera off");
  controls();
}

function display(frame, bitmap, started, tick) {
  if (canvas.width !== frame.width || canvas.height !== frame.height) {
    canvas.width = frame.width;
    canvas.height = frame.height;
  }
  ctx.drawImage(bitmap, 0, 0);
  const now = performance.now();
  $("placeholder").hidden = true;
  $("resolution").textContent = frame.width + " × " + frame.height;
  if (webcam) {
    if (!lastFrame) $("live").lastChild.textContent = "Camera on";
    skips += frame.index - (lastFrame?.index ?? -1) - 1;
    $("backend").textContent = frame.backend;
    $("rate").textContent = frame.captureRate ? frame.captureRate.toFixed(1) + " fps" : "—";
    $("age").textContent = frame.arrivalAge.toFixed(1) + " ms";
  } else {
    if (previousTick !== null) skips += Math.max(0, tick - previousTick - 1);
    previousTick = tick;
    index = frame.index;
    $("seek").value = index;
    $("seek").style.setProperty("--fill", 100 * index / (count - 1) + "%");
    $("clock").textContent = (index / fps).toFixed(3);
    $("rate").textContent = fps + " fps";
    if (frame.phase) {
      $("phase").textContent = frame.phase;
      $("height").textContent = frame.heightM.toFixed(3) + " m";
      $("velocity").textContent = frame.speed.toFixed(2) + " m/s";
      $("hits").textContent = frame.hits;
      if (frame.rgb) {
        $("probe").hidden = false;
        $("probe").textContent = "(" + frame.x + ", " + frame.y + ")  ·  RGB " +
          frame.rgb.join(" ") + "  ·  " + (frame.z ? frame.z.toFixed(3) + " m" : "No depth");
      }
    }
  }
  lastFrame = frame;
  $("frame").textContent = String(frame.index).padStart(3, "0");
  $("frame").title = "Generation " + frame.generation;
  $("time").textContent = (webcam ? frame.elapsed : index / fps).toFixed(3) + " s";
  $("time").title = frame.clock + " · " + frame.timeNs + " ns";
  $("latency").textContent = (now - started).toFixed(1) + " ms";
  $("latency").title = "Server preparation " + frame.prepareMs.toFixed(2) + " ms";
  $("skips").textContent = skips;
  draws.push(now);
  if (draws.length > 31) draws.shift();
  if (draws.length > 5 && (webcam || playing)) {
    $("draw").textContent = ((draws.length-1)*1000 / (now-draws[0])).toFixed(1) + " fps";
  }
  $("connection").classList.remove("offline");
  $("connection").querySelector("span").textContent = "Local session";
  notice();
}

async function update(now) {
  if (ended) return;
  requestAnimationFrame(update);
  if (busy || document.hidden || (webcam && cameraId === null)) return;
  const elapsed = Math.max(0, now - anchorTime) * Number($("speed").value);
  const tick = playing ? anchorIndex + Math.floor(elapsed * fps / 1000) : index;
  if (!webcam && !pending && tick === previousTick) return;
  const key = revision;
  const started = performance.now();
  busy = true;
  pending = false;
  try {
    const response = webcam ?
      await post("live", {owner, generation: cameraId, after: lastFrame?.index ?? -1}) :
      await post("fixture", {
        scene: $("scene").value, index: tick % count, generation, layer, ...sample,
      });
    await check(response);
    if (key !== revision || response.status === 204) return;
    const frame = JSON.parse(response.headers.get("X-Frame"));
    const bitmap = await createImageBitmap(await response.blob());
    try {
      if (key === revision) display(frame, bitmap, started, tick);
    } finally {
      bitmap.close();
    }
  } catch (error) {
    if (key !== revision) return;
    if (webcam) stopCamera();
    else {
      playing = false;
      previousTick = index;
      controls();
    }
    const offline = error instanceof TypeError || error.name === "TimeoutError";
    if (offline) {
      $("connection").classList.add("offline");
      $("connection").querySelector("span").textContent = "Disconnected";
    }
    notice(offline ? "Local server unavailable. Restart the local server and reload this page." : error.message);
  } finally {
    busy = false;
  }
}

$("webcam").onclick = () => { if (!webcam) selectInput(true); };
$("test").onclick = () => { if (webcam) selectInput(false); };
$("activate").onclick = () => cameraId !== null || opening ? stopCamera() : startCamera();
$("scene").onchange = () => selectInput(false);
$("depth").onclick = () => changeLayer("depth");
$("color").onclick = () => changeLayer("color");
$("toggle").onclick = () => setPlayback(!playing);
$("next").onclick = () => setPlayback(false, index + 1);
$("previous").onclick = () => setPlayback(false, index - 1);
$("reset").onclick = () => { skips = 0; setPlayback(playing, 0); };
$("seek").oninput = () => setPlayback(false, $("seek").valueAsNumber);
$("speed").onchange = () => setPlayback(playing);
$("powerButton").onclick = () => $("shutdown").showModal();
$("cancel").onclick = () => $("shutdown").close();
$("quit").onclick = async () => {
  $("shutdown").close();
  if (webcam) stopCamera();
  revision++;
  try {
    await check(await post("shutdown", {owner}));
    ended = true;
    document.querySelector("main").inert = true;
    $("powerButton").disabled = true;
    $("connection").classList.add("offline");
    $("connection").querySelector("span").textContent = "Server stopped";
    clearFrame("Restart the local server and reload this page.");
    notice();
  } catch {
    notice("Could not reach the server. Check the launch window.");
  }
};
$("help").onclick = () => $("shortcuts").showModal();
$("dismiss").onclick = () => $("shortcuts").close();
$("fullscreen").onclick = () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else $("monitor").requestFullscreen().catch(() => notice("Fullscreen is unavailable here."));
};

canvas.onclick = event => {
  if (webcam || !lastFrame || $("scene").value === "chart") return;
  const box = canvas.getBoundingClientRect();
  const scale = Math.min(box.width / canvas.width, box.height / canvas.height);
  const x = Math.floor((event.clientX - box.left - box.width/2) / scale + canvas.width/2);
  const y = Math.floor((event.clientY - box.top - box.height/2) / scale + canvas.height/2);
  if (x >= 0 && y >= 0 && x < canvas.width && y < canvas.height) {
    setPlayback(false, index, {x, y});
  }
};

document.addEventListener("keydown", event => {
  if (ended || event.ctrlKey || event.metaKey || event.altKey || document.querySelector("dialog[open]") ||
      event.target.matches("input, select")) return;
  const key = event.key.toLowerCase();
  if (key === "f") $("fullscreen").click();
  if (webcam) return;
  if (key === " ") {
    event.preventDefault();
    if (!event.repeat) setPlayback(!playing);
  } else if (key === "arrowleft") $("previous").click();
  else if (key === "arrowright") $("next").click();
  else if (key === "r") $("reset").click();
  else if (key === "d") changeLayer(layer === "color" ? "depth" : "color");
  else if (key === "escape") setPlayback(playing);
});

window.addEventListener("pagehide", () => { if (webcam) stopCamera(); });
document.addEventListener("visibilitychange", () => {
  if (ended) return;
  if (document.hidden && webcam) stopCamera();
  else if (!document.hidden && !webcam) setPlayback(playing, index, sample);
});

controls();
requestAnimationFrame(update);
