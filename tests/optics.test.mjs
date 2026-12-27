import test from "node:test";
import assert from "node:assert/strict";
import {compositeRect, CameraMatch, measureImage, shadowState, validMatte} from "../diagnostics/web/optics.js";

function fixture(pixel, width = 160, height = 90) {
  const data = new Uint8ClampedArray(width*height*4);
  for (let y=0; y<height; y++) {
    for (let x=0; x<width; x++) {
      const value = pixel(x,y);
      const rgb = typeof value === "number" ? [value,value,value] : value;
      data.set([...rgb,255],4*(y*width+x));
    }
  }
  return {width,height,data};
}

const fallback = {level:.5,direction:.1,warmth:0};
const desk = {kind:"desk",x:.3,y:.65,slope:.28,width:.24,height:.12};
const state = {x:.3,y:.65,z:1,size:.26,landed:true,angle:-.16,patch:desk};

test("local brightness changes at the glider without treating the background as a light meter", () => {
  const split = fixture(x => x<80 ? 24 : 228);
  const left = measureImage(split,{x:.25,y:.5});
  const right = measureImage(split,{x:.75,y:.5});
  assert.ok(left.level < right.level);
  assert.ok(right.level-left.level < .2);
  assert.ok(left.contrast > measureImage(fixture(() => 128)).contrast);
});

test("a native-resolution crop preserves noise erased by thumbnail scaling",()=>{
  const camera=new CameraMatch();
  const mean=fixture(()=>128);
  const detail=fixture((x,y)=>(x+y)%2 ? 124 : 132,96,64);
  camera.observe(mean, .15, undefined, detail, 480);
  const result=camera.settings(fallback,.17);
  assert.equal(result.sourceHeight,480);
  assert.ok(result.grain>measureImage(mean).grain);
  camera.reset();
  assert.equal(camera.settings(fallback,1).sourceHeight,720);
  camera.observe(mean, 2, undefined, null, 9999);
  assert.equal(camera.settings(fallback,2).sourceHeight,1440);
});

test("neutral surfaces inform white balance while saturated material is discounted", () => {
  assert.ok(measureImage(fixture(() => [155,140,123])).warmth > .08);
  assert.ok(measureImage(fixture(() => [94,102,124])).warmth < -.08);
  assert.equal(measureImage(fixture(() => [250,27,24])).warmth,0);
});

test("a sharp edge has less blur than a broad ramp and does not trigger noise", () => {
  const sharp = measureImage(fixture(x => x<80 ? 40 : 210));
  const ramp = measureImage(fixture(x => Math.max(40,Math.min(210,(x-74)*10))));
  assert.ok(sharp.softness < ramp.softness);
  assert.equal(sharp.grain,measureImage(fixture(() => 125)).grain);
  assert.ok(sharp.grain < measureImage(fixture((x,y) => (x+y)%2 ? 122 : 128)).grain);
});

test("both exposure extremes and non-widescreen crops give finite, bounded settings", () => {
  for (const value of [0,255]) {
    const result = measureImage(fixture(() => value,18,30),{x:0,y:1});
    assert.ok(Object.values(result).every(Number.isFinite));
    assert.ok(Math.abs(result.level-value/255) <= Number.EPSILON);
    assert.ok(result.softness > 0 && result.softness < 1.4);
    assert.ok(result.grain >= 0 && result.grain < .03);
  }
  assert.equal(measureImage({width:3,height:3,data:new Uint8Array(4)}),null);
});

test("small variations are damped, a light switch responds on the next sample", () => {
  const camera = new CameraMatch();
  camera.observe(fixture(() => 195),0);
  camera.observe(fixture(() => 204),.15);
  assert.ok(camera.sample.level > 195/255 && camera.sample.level < 201/255);
  camera.observe(fixture(() => 40),.30);
  assert.ok(camera.sample.level < 60/255);
});

test("ignore old samples and retain no camera pixel array or prior result after reset", () => {
  const camera = new CameraMatch();
  const raw = fixture(() => 150);
  camera.observe(raw,1);
  raw.data.fill(0);
  camera.observe(raw,.9);
  assert.ok(camera.settings(fallback,1.1).level > .55);
  assert.ok(Object.values(camera.sample).every(Number.isFinite));
  assert.equal(camera.settings(fallback,2).level, fallback.level);
  camera.reset();
  assert.equal(camera.sample,null);
  assert.equal(camera.stamp,-Infinity);
  camera.observe(raw,.01);
  assert.equal(camera.sample.level,0);
});

test("only a full, one-byte-per-pixel matte is accepted", () => {
  const mask = {width:3,height:2,data:new Uint8Array([0,255,160,20,35,1])};
  assert.equal(validMatte(mask),true);
  for (const bad of [null, {...mask,width:0}, {...mask,height:3},
    {...mask,width:1.5,height:4}, {...mask,data:new Float32Array(6)}]) {
    assert.equal(validMatte(bad),false);
  }
});

test("desk extent and sole angle are preserved, toe contact opens immediately on lift", () => {
  const planted = shadowState(state,16/9);
  assert.deepEqual(planted.bounds,[.3,.65,.12,.06]);
  assert.equal(planted.contact,1);
  assert.equal(planted.tilt,state.angle);
  const rising = shadowState({...state,landed:false,y:.62},16/9);
  assert.equal(rising.contact,0);
  assert.ok(rising.strength > 0 && rising.strength < planted.strength);
  assert.equal(rising.tilt,-Math.atan(desk.slope/(16/9)));
});

test("reject unbounded desks, stale supports and implausible lateral, height or depth offsets", () => {
  const shoulder = {...state,patch:{...desk,kind:"shoulder"}};
  assert.equal(shadowState(shoulder,16/9).bounds,null);
  for (const change of [{patch:null},{patch:{...desk,width:0}},{x:.54},{y:.22},{y:.8},{z:.6}]) {
    assert.equal(shadowState({...state,...change},16/9),null);
  }
});


test("compositor covers motion, filter taps and reduced-resolution pixels", () => {
  const bounds={min:{x:-.5,y:-.5},max:{x:.5,y:.5}};
  const blur={x:.01,y:.04}, travel={x:-.03,y:0};
  assert.deepEqual(compositeRect(bounds,200,100,blur,travel,.5),[40,17,120,66]);
  bounds.max={x:3,y:2};
  assert.deepEqual(compositeRect(bounds,200,100,blur,travel,.5),[40,17,160,83]);
  bounds.min={x:2,y:1.5};
  assert.deepEqual(compositeRect(bounds,200,100,blur,travel,.5),[200,100,0,0]);
});
