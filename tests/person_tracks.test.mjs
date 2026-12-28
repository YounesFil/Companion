import test from "node:test";
import assert from "node:assert/strict";
import {Attention} from "../diagnostics/web/mind.js";
import {Flight} from "../diagnostics/web/flight.js";
import {change} from "../diagnostics/web/room.js";

const head=(owner,x)=>({owner,since:owner,left:x-.05,right:x+.05,top:.3,bottom:.42});

test("lost observations pause a visit and a new pose can resume it after a pan",()=>{
  const m=new Attention(0),f=new Flight(true);
  const origin=Symbol();
  const camera=x=>({origin,x,y:0});
  for (const t of [1,1.1,1.2]) m.observePeople([head(1,.4)],t,null,1,camera(0));
  const p=m.interests.get("person1");
  m.goals.startInquiry(m,f,1.2,{p,goal:{x:.2,y:.4},planned:true});
  f.pursuit.moving=true;
  m.observePeople([],1.3,null,1,camera(.1));
  assert.equal(m.interests.size,0);
  assert.equal(m.goals.update(m,f,1.31,false),true);
  assert.ok(f.pursuit.suspended);
  assert.equal(f.pursuit.target,null);
  m.observePeople([head(4,.59)],1.5,null,1,camera(.19));
  m.goals.update(m,f,1.52,false);
  assert.equal(f.pursuit.id,p.id);
  assert.equal(f.pursuit.target.t,1.5);
  assert.equal(f.pursuit.target.since,1);
  assert.equal(m.people.visible.get(4),p.id);
  assert.ok(!f.pursuit.suspended);
  assert.equal(f.perch,null);
});

test("unobserved goals expire, and a scene reset rejects delayed poses",()=>{
  const m=new Attention(0),f=new Flight(true);
  m.observePeople([head(1,.4)],1);
  m.goals.startInquiry(m,f,1,{p:m.interests.get("person1"),goal:{}});
  m.observePeople([],1.1);
  assert.equal(m.goals.update(m,f,1.6,false),false);
  assert.equal(f.pursuit,null);
  m.resetScene(2,true);
  m.observePeople([head(1,.4)],1.95);
  assert.equal(m.interests.size,0);
  m.observePeople([head(1,.4)],2.1);
  assert.equal(m.interests.get("person1").hits,1);
});

test("ambiguous crossing cannot inherit either investigation",()=>{
  const m=new Attention(0);
  m.observePeople([head(1,.45),head(2,.55)],1);
  m.observePeople([],1.1);
  m.observePeople([head(3,.5)],1.2);
  assert.deepEqual([...m.interests.keys()],["person3"]);
});

test("exposure steps preserve textured views but replacement scenes clear them",()=>{
  const a=Uint8Array.from({length:160*90*4},(_,i)=>i%150);
  assert.deepEqual(change(a,a.map(v=>v+75)),{spot:null,cut:false});
  assert.equal(change(a,a.map(v=>255-v)).cut,true);
});

test("different owners cannot share a track across an unregistered large jump",()=>{
  const m=new Attention(0);
  m.observePeople([head(1,.3)],1,null,1,{origin:Symbol(),x:0,y:0});
  m.observePeople([head(2,.6)],1.1,null,1,{origin:Symbol(),x:.3,y:0});
  assert.deepEqual([...m.interests.keys()],["person2"]);
});

test("current associations stay bounded when a crowd repeatedly changes",()=>{
  const m=new Attention(0);
  for (let i=1;i<60;i++) {
    m.observePeople(Array.from({length:5},(_,j)=>head(i*5+j,.1+.19*j)),i/30);
    assert.equal(m.people.visible.size,5);
    assert.ok(m.people.tracks.length<=8);
  }
});

test("a single inspection requires continuous evidence and counts only once",async()=>{
  const {PersonVisits}=await import("./profile_replay.js");
  const visits=new PersonVisits(), a={},b={};
  for (const time of [0,.1,.2,.5,.6,.7]) visits.sample(time,a);
  visits.sample(.75,null);
  for (const time of [.8,.9,1,1.1,1.2]) visits.sample(time,a);
  assert.equal(visits.count,0);
  visits.sample(1.31,a);
  assert.equal(visits.count,1);
  for (const time of [2,2.1,2.2,2.3,2.4,2.51]) visits.sample(time,a);
  visits.sample(2.55,b);
  assert.equal(visits.count,1);
});
