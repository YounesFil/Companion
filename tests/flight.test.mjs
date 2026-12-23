import test from "node:test";
import assert from "node:assert/strict";
import {Flight} from "../diagnostics/web/flight.js";
import {Attention} from "../diagnostics/web/mind.js";
import {BrowserFeed} from "../diagnostics/web/portrait.js";

const ratio = 16/9;
const person = (x = .74, y = .62) => ({
  face: {x:.5,y:.37}, hands:[], span:.52,
  right: {x,y,confidence:.82,slope:.22}, left:null,
});

function follow(flight, pose, fps=30) {
  for (let i=0; i<=fps*2; i++) {
    const t = i/fps;
    flight.observe(pose, t, t);
    flight.step(t,1/fps,ratio);
  }
  return flight;
}

test("landing needs a sustained observation, then preserves the moving support", () => {
  const f = new Flight(true);
  f.observe(person(), 0, 0);
  assert.equal(f.step(.05, .05, ratio).landed,false);
  follow(f, person());
  assert.equal(f.landed,true);
  f.observe(person(.742,.615), 2.04, 2.04);
  const state = f.step(2.04,.04,ratio);
  assert.equal(state.landed,true);
  assert.equal(state.x, state.patch.x);
  assert.equal(state.y, state.patch.y);
  assert.ok(state.y < .62 && state.y > .615);
  assert.ok(state.angle < 0);
});

test("loss, abrupt motion, and stale data each release a perch", () => {
  for (const pose of [null,person(.74,.56),person(.44,.62)]) {
    const f = follow(new Flight(true),person());
    f.observe(pose,2.03,2.04);
    assert.equal(f.step(2.04,.04,ratio).landed,false);
  }
  const f = follow(new Flight(true),person());
  f.observe(person(),2.015,2.14);
  assert.equal(f.step(2.14,.03,ratio).landed,false);
});

test("older or future input cannot overwrite an accepted measurement", () => {
  const f = follow(new Flight(true),person());
  f.observe(null,1.9,2.02);
  f.observe(null,2.2,2.02);
  assert.equal(f.step(2.03,.03,ratio).landed,true);
});

test("absent, low-confidence and cropped patches leave flight enabled", () => {
  for (const p of [null, {...person(),right:null},person(.98),person(.4,.1),
                   {...person(),right:{...person().right,confidence:.3}}]) {
    assert.equal(follow(new Flight(true),p).landed,false);
  }
});

test("motion at different frame rates converges to the same resting position", () => {
  for (const hz of [24,30,60,120]) {
    const f = follow(new Flight(true),person(),hz);
    assert.equal(f.landed, true);
    assert.deepEqual([f.x.p,f.y.p,f.z.p],[.74,.62,1]);
  }
});

test("a nearby hand interrupts play and blocks landing", () => {
  const f = follow(new Flight(true),person());
  f.act("spin",2);
  const mind = new Attention(0, () => .5);
  f.observe({...person(),hands:[{x:.74,y:.52}]},2.02,2.02);
  mind.decide(f,2.02);
  assert.equal(f.command,null);
  assert.equal(f.step(2.02,.02,ratio).status,"Dodging");
});

test("an interrupted barrel roll returns to a stable idle pose", () => {
  const f = new Flight();
  f.act("spin",0);
  for (let i=1;i<=180;i++) {
    if (i===25) f.act("summon", i/60);
    const pose = f.step(i/60,1/60,ratio);
    for (const key of ["x","y","z","angle","flight"]) assert.ok(Number.isFinite(pose[key]));
  }
  assert.equal(f.landed,true);
});

test("the controller explores autonomously with a reproducible random source", () => {
  const f = new Flight();
  const mind = new Attention(0, () => .5);
  mind.decide(f,13);
  assert.equal(f.command.kind,"chase");
  assert.equal(f.landed,false);
});

function cameraDouble(resolve) {
  const video = {srcObject:null, play:async () => {}, requestVideoFrameCallback() {return 1;},
    cancelVideoFrameCallback() {}};
  const track = {stopped:false, stop() {this.stopped = true;}};
  const stream = {getTracks:()=>[track],getVideoTracks:()=>[track]};
  const calls = [];
  const errors = [];
  const feed = new BrowserFeed(video, () => {}, message => errors.push(message), async opts => {
    calls.push(opts);
    await resolve;
    return stream;
  });
  return {feed, calls, errors, track, video};
}

test("browser capture is opt-in, video-only and clears its element on stop", async () => {
  globalThis.document = {hidden:false};
  const {feed,calls,track,video} = cameraDouble();
  assert.equal(calls.length,0);
  await feed.start();
  assert.equal(calls.length,1);
  assert.equal(calls[0].audio,false);
  assert.equal(calls[0].video.width.ideal,1280);
  assert.ok(video.srcObject);
  feed.stop();
  assert.equal(video.srcObject,null);
  assert.ok(track.stopped);
});

test("cancel during permission prompt releases a late stream", async () => {
  globalThis.document = {hidden:false};
  let release;
  const pending = new Promise(resolve => {release=resolve;});
  const {feed,track,video,errors} = cameraDouble(pending);
  const request = feed.start();
  feed.stop();
  release();
  await request;
  assert.equal(video.srcObject,null);
  assert.ok(track.stopped);
  assert.deepEqual(errors,[]);
});

test("permission denial leaves no stream or automatic fallback", async () => {
  globalThis.document = {hidden:false};
  const {feed,video,errors} = cameraDouble();
  feed.acquire = async () => {throw new DOMException("Denied","NotAllowedError");};
  await feed.start();
  assert.equal(video.srcObject,null);
  assert.match(errors[0], /declined/);
});
