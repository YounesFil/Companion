import test from "node:test";
import assert from "node:assert/strict";
import {bodyEstimate,filterBody} from "../diagnostics/web/trajectory.js";
import {SensorHistory,promptFor} from "../diagnostics/web/senses.js";
import {Flight} from "../diagnostics/web/flight.js";
import {Attention} from "../diagnostics/web/mind.js";
import {snapshotTargets} from "../diagnostics/web/goals.js";

const origin=Symbol();
const camera=(x,t)=>({x,y:0,t,origin});
const point={id:"personB1",body:{w:.2,h:.5},x:.3,y:.4,t:1,vx:.2,vy:0,camera:camera(0,1),reliability:1};

test("an estimate applies camera displacement once and preserves evidence time",()=>{
  const p=bodyEstimate(point,1.1,camera(.1,1.1));
  assert.ok(Math.abs(p.x-.42)<1e-6);
  assert.equal(p.t,1);
  assert.equal(point.x,.3);
  assert.ok(Math.abs(bodyEstimate(point,1.1,{...camera(.1,1.1),origin:Symbol()}).x-.32)<1e-6);
  assert.ok(bodyEstimate(point,1.1,camera(.1,1.1),.18).x>p.x);
});

test("the motion filter follows a steady pan without accumulating lag",()=>{
  const q={...point,t:1.1,x:.42,camera:camera(.1,1.1)};
  assert.ok(Math.abs(filterBody(q,point).x-.42)<1e-6);
  assert.equal(filterBody({...q,t:1.5,x:.8},point).x,.8);
});

test("empty and delayed samples cannot revive an earlier silhouette",()=>{
  const history=new SensorHistory();
  history.push("pose",1,{person:1});
  history.push("pose",1.05,{person:null});
  history.push("pose",1.02,{person:2});
  assert.equal(history.nearest("pose",1.01).person,1);
  assert.equal(history.nearest("pose",1.05).person,null);
  assert.equal(history.nearest("pose",1.2),undefined);
  for (let i=0;i<200;i++) history.push("hands",i/100,[]);
  assert.equal(history.hands.length,24);
});

test("mask dispatch skips remote objects but keeps cover and crossing hands",()=>{
  const box={left:.7,right:.8,top:.4,bottom:.55,id:1};
  const space={active:()=>[box]};
  const f={x:{p:.3,v:0},y:{p:.55,v:0},aspect:1,projectedSize:.1};
  assert.equal(promptFor(space,[],0,f),"");
  f.x.v=1.5;
  assert.match(promptFor(space,[],0,f),/^object/);
  f.x.v=0;
  space.cover=box;
  assert.match(promptFor(space,[],0,f),/^object/);
  assert.match(promptFor(space,[Array(21).fill({x:.4,y:.2})],0,f),/^hand/);
});

test("a time-aligned review leaves the original target and lifetime intact",()=>{
  const m=new Attention(0),f=new Flight(true);
  m.interests.set("personB1",point);
  const p=snapshotTargets(m,1.1,f).get("personB1");
  assert.ok(p.x>point.x);
  assert.equal(p.t,1);
  assert.equal(snapshotTargets(m,1.4,f).size,0);
});

test("a moving person's arrival point is independent of the steering lead",()=>{
  const m=new Attention(0),f=new Flight(true);
  const p={...point,kind:"company",since:.5,hits:5,motion:1,strength:1};
  m.interests.set(p.id,p);
  const goal=f.viewpoint(p,1);
  m.goals.startInquiry(m,f,1,{p,goal,planned:true});
  m.inquiry.moving=true;
  m.goals.update(m,f,1.1,false);
  assert.ok(Math.abs(m.inquiry.anchor.x-.32)<1e-6);
  assert.ok(f.estimate(p,1.1,.18).x>m.inquiry.anchor.x);
  assert.equal(m.inquiry.target.t,1);
  m.goals.update(m,f,1.61,false);
  assert.equal(f.pursuit,null);
});

test("extrapolation is bounded and vanishes on an uncertain reacquisition",()=>{
  const fast={...point,vx:10};
  assert.equal(bodyEstimate(fast,1.5,null,.18).x,.4);
  assert.equal(bodyEstimate({...fast,reliability:0},1.5,null,.18).x,fast.x);
  assert.ok(Math.abs(bodyEstimate(point,1.5,null,.18).x-.36)<1e-6);
});

test("late object and body detections share the nearest registered depth observation",()=>{
  const history=new SensorHistory();
  const frame=new Uint8Array(160*90*4);
  const depth={reference:frame,width:4,height:1,data:Uint8Array.of(10,20,30,40),stamp:1};
  history.push("depth",1,depth);
  history.push("depth",1.12,{...depth,data:new Uint8Array(4),stamp:1.12});
  const camera={between:()=>({x:.25,y:0,dx:40,dy:0})};
  const result=history.depthFor(1.01,frame.slice(),camera);
  assert.deepEqual([...result.data],[0,10,20,30]);
  assert.equal(history.depthFor(1,frame,camera),depth);
  assert.equal(history.depthFor(1.31,frame,camera),undefined);
});
