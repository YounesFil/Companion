import test from "node:test";
import assert from "node:assert/strict";
import {Flight} from "../diagnostics/web/flight.js";
import {bodyHeight,cameraDistance,cameraShift,fixation,plane,receiverBelow,registerDepth,
  turnToward,unproject} from "../diagnostics/web/spatial.js";
import {visibleDepth} from "../diagnostics/web/room.js";

const aspect=16/9;
const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-7);
const map=()=>({width:160,height:90,data:new Uint8Array(14400).fill(plane),stamp:0});

test("fixed dimensions project inversely with camera depth across the frame",()=>{
  const f=new Flight(true);
  f.enableSpatial();
  for (const z of [.7,1,1.4]) {
    const p=unproject({x:.28,y:.7,z},aspect);
    const distance=cameraDistance-p.z;
    const focal=720*cameraDistance/2;
    close(640+focal*p.x/distance,.28*1280);
    close(360-focal*p.y/distance,.7*720);
    f.z.p=z;
    close(2*bodyHeight*focal/distance,720*f.projectedSize);
  }
});

test("a more distant, rightward fixation requires turning away from camera",()=>{
  const depth=map();
  depth.data.fill(118);
  const aim=fixation({x:.695,y:.42},plane,depth,aspect);
  const sole=unproject({x:.56,y:.83,z:.75},aspect);
  assert.ok(Math.atan2(aim.x-sole.x,aim.z-sole.z)>Math.PI/2);
  assert.ok(turnToward(3.13,-3.1,.03)>3.13);
  depth.data.fill(0);
  assert.equal(fixation({x:.3,y:.4},plane,depth,aspect),null);
});

test("distributed motion registers the depth witness and expires on stale input",()=>{
  const depth=map();
  let seed=14;
  const src=depth.reference=Uint8Array.from({length:57600},()=>{
    seed=(Math.imul(seed,1664525)+1013904223)>>>0;
    return seed>>>24;
  });
  const current=new Uint8Array(src.length);
  for(let y=0;y<88;y++) current.set(src.subarray(y*640,y*640+600),(y+2)*640+40);
  depth.data[40*160+30]=195;
  const moved=registerDepth(depth,current);
  assert.equal(moved.data[42*160+40],195);
  current.fill(0,42*640+160,42*640+164);
  assert.equal(visibleDepth(moved,current).data[42*160+40],0);
  assert.equal(cameraShift(new Uint8Array(src.length),current),null);
  const f=new Flight(true);
  f.registerFrame(depth,current,.5);
  assert.equal(f.depthView,null);
});

test("reject a flat wall and locate the ground even for a buried goal",()=>{
  const depth=map(),p={x:.5,y:.55,z:1};
  assert.equal(receiverBelow(depth,p),null);
  depth.data.forEach((_,i)=>depth.data[i]=Math.min(255,23+2*Math.floor(i/160)));
  close(receiverBelow(depth,p).y,60.5/90);
  const buried={...p,y:.8};
  assert.equal(receiverBelow(depth,buried),null);
  close(receiverBelow(depth,buried,true).y,60.5/90);
});


test("a missing site releases the pin before falling back to image motion",()=>{
  const flight=new Flight(true);
  flight.candidate={x:.5,y:.7,planted:true,site:3};
  flight.supportMap={stamp:1};
  flight.registerSupport({stamp:1.1,patches:[{site:3}]});
  assert.equal(flight.candidate.site,3);
  flight.registerSupport({stamp:1.2,patches:[{site:4}]});
  assert.equal(flight.candidate.site,undefined);
});
