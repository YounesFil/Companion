import test from "node:test";
import assert from "node:assert/strict";
import {Flight} from "../diagnostics/web/flight.js";
import {bodyHeight,cameraDistance,cameraShift,fixation,plane,receiverBelow,registerDepth,
  turnToward,unproject} from "../diagnostics/web/spatial.js";
import {selectPatch,visibleDepth} from "../diagnostics/web/room.js";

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


test("local plane confirmation is time limited and cannot start a landing",()=>{
  const patch={x:.5,y:.75,width:.15,height:.1,slope:0,depth:.7,site:8,continuation:true};
  const prior={...patch,observedAt:0,planted:true};
  const depth={...map(),stamp:.3};
  assert.equal(selectPatch([patch],null,null,[],depth),null);
  assert.equal(selectPatch([patch],prior,null,[],depth),patch);
  depth.stamp=.7;
  assert.equal(selectPatch([patch],prior,null,[],depth),null);
});

test("a pan longer than one depth search transports the outgoing footprint",()=>{
  const f=new Flight(true);
  let seed=15;
  const src=Uint8Array.from({length:57600},()=>{
    seed=(Math.imul(seed,1664525)+1013904223)>>>0;
    return seed>>>24;
  });
  f.camera.push(src,0);
  f.contact="desk";
  f.candidate={x:.4,y:.6,depth:.5,planted:true};
  f.supportMap={reference:src,stamp:0};
  let frame;
  for (let i=1;i<=4;i++) {
    frame=new Uint8Array(src.length);
    const shift=i*5*4;
    for (let y=0;y<90;y++)
      frame.set(src.subarray(y*640,(y+1)*640-shift),y*640+shift);
    f.camera.push(frame,i/30);
  }
  const point=f.footprint(frame);
  close(point.x,.525);
  close(point.y,.6);
  f.registerSupport({reference:frame,stamp:4/30,patches:[]});
  close(f.candidate.x,point.x);
  f.camera.reset();
  assert.equal(f.footprint(frame),null);
});

test("camera translation respects the independent depth and video resolutions",()=>{
  const reference=new Uint8Array(57600);
  const depth={width:160,height:120,reference,data:new Uint8Array(19200)};
  reference[(160*30+20)*4]=100;
  depth.data[160*40+20]=201;
  const result=registerDepth(depth,null,{dx:0,dy:3,x:0,y:3/90});
  assert.equal(result.reference[(160*33+20)*4],100);
  assert.equal(result.data[160*44+20],201);
});

test("scene depth keeps distant fixation, approach and projected size consistent",()=>{
  const f=new Flight(true),depth=map(),point={x:.4,y:.4};
  depth.world={sceneRange:true};
  depth.data.fill(50);
  f.registerFrame(depth,null,.1);
  const gaze=fixation(point,plane,depth,aspect);
  const goal=f.viewpoint(point,.1);
  close(gaze.range,185/92);
  close(goal.z,gaze.range);
  f.z.p=goal.z;
  close(f.projectedSize,bodyHeight/goal.z);
  f.registerFrame(depth,null,.6);
  assert.equal(f.depthView,null);
  close(f.viewpoint({...point,z:goal.z},.6).z,goal.z);
  depth.data.fill(0);
  assert.equal(fixation(point,plane,depth,aspect),null);
  depth.data.fill(50);
  delete depth.world;
  close(fixation(point,plane,depth,aspect).range,1/.72);
});
