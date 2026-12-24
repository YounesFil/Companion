import test from "node:test";
import assert from "node:assert/strict";
import {Flight} from "../diagnostics/web/flight.js";
import {Attention} from "../diagnostics/web/mind.js";
import {Space} from "../diagnostics/web/space.js";
import {selectPatch} from "../diagnostics/web/room.js";

const box=(label,confidence=.9)=>({label,confidence,left:.4,right:.5,
  top:.3,bottom:.5,appearance:[0,1]});

test("a shared region produces one interest across competing labels",()=>{
  const s=new Space();
  s.observeActivity([box("bottle"),box("cup",.8)],0,1);
  assert.equal(s.activity.length,1);
  const id=s.activity[0].id;
  s.observeActivity([box("cup")],.16,1);
  assert.equal(s.activity[0].id,id);
  s.observeActivity([box("cup"),{...box("book"),appearance:[1,0]}],.32,1);
  assert.equal(s.activity.length,2);
});

function setup(){
  const m=new Attention(0,()=>.5),f=new Flight(true);
  m.resetScene(0,true);
  f.aspect=1;
  f.viewpoint=p=>({x:p.x,y:.45,z:1});
  const target={id:"old",kind:"detail",x:.25,y:.45,t:4,since:1,hits:10,strength:.4,motion:0};
  const rival={...target,id:"new",kind:"cup",x:.5,strength:.92,motion:.8,returned:3.7};
  m.interests.set(target.id,target);
  m.interests.set(rival.id,rival);
  return {m,f,target,rival};
}

test("unresolved reappearance requires a second fresh observation",()=>{
  const {m,f,rival}=setup();
  m.experience.set(rival.id,{reason:"lost",reward:0,t:3.4});
  Object.assign(rival,{hits:1,returned:4,since:4});
  assert.equal(m.goals.evaluate(m,f,rival,4).reason,"evidence");
  Object.assign(rival,{hits:2,t:4.17});
  assert.ok(m.goals.evaluate(m,f,rival,4.17).motives.recovery>0);
  assert.equal(m.goals.evaluate(m,f,rival,4.6).reason,"stale");
  m.experience.set(rival.id,{reason:"satisfied",reward:1,t:3.4});
  assert.equal(m.goals.evaluate(m,f,rival,4.17).reason,"evidence");
});

test("a rival must maintain its lead across observations before redirecting flight",()=>{
  const {m,f,target,rival}=setup();
  const g=m.goals;
  g.startInquiry(m,f,3,{p:target,goal:f.viewpoint(target)});
  g.update(m,f,4,false);
  assert.equal(m.inquiry.id,target.id);
  g.update(m,f,4.22,false);
  assert.equal(m.inquiry.id,target.id);
  rival.t=target.t=4.25;
  g.update(m,f,4.25,false);
  assert.equal(m.inquiry.id,rival.id);
  assert.equal(m.experience.get(target.id).reason,"yielded");
  assert.equal(g.challenger(m,f,5.5,m.inquiry,rival),null);
  f.point(.6,.5,4.3);
  g.update(m,f,4.31,false);
  assert.equal(f.pursuit,null);
});

test("a saturated ranking requires a fresh coherent plane and an occupied point",()=>{
  const p={x:.55,y:.7,width:.21,height:.14,slope:0,depth:140/255,confidence:.9,
    anchorDepth:140/255,anchorSlope:0,observedAt:0,planted:true};
  const patches=Array(24).fill({...p,x:.15});
  const data=Uint8Array.from({length:10000},(_,i)=>2*Math.floor(i/100));
  const map={data,width:100,height:100,stamp:.65};
  const sample=()=>selectPatch(patches,p,null,[],map);
  assert.ok(sample().localFit);
  p.planted=false;
  assert.equal(sample(),patches[0]);
  p.planted=true;
  data[7056]=200;
  assert.equal(sample(),patches[0]);
  data[7056]=140;
  map.stamp=1.21;
  assert.equal(sample(),patches[0]);
});
