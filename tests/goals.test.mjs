import test from "node:test";
import assert from "node:assert/strict";
import {Attention} from "../diagnostics/web/mind.js";
import {Flight} from "../diagnostics/web/flight.js";
import {controllers,replay} from "./decision_replay.mjs";

const aspect=16/9;
const box=(x,label="cup")=>({left:x-.035,right:x+.035,top:.38,bottom:.52,
  confidence:.92,label});

function scene() {
  const a=new Attention(0,()=>.5),f=new Flight(true);
  a.resetScene(0,true);
  const see=(t,boxes)=>{
    f.space.observeActivity(boxes,t,aspect);
    a.observeObjects(f.space,t);
  };
  return {f,a,see};
}

test("a short unambiguous gap preserves identity without inventing visibility",()=>{
  const {f,see}=scene();
  see(0,[box(.4)]);
  see(.16,[box(.41)]);
  const id=f.space.activity[0].id;
  see(.32,[]);
  assert.equal(f.space.activity.length,0);
  assert.equal(f.space.barriers(.32,.2,aspect).length,0);
  see(.48,[box(.43)]);
  assert.equal(f.space.activity[0].id,id);
  see(.64,[]);
  see(1.2,[box(.43)]);
  assert.notEqual(f.space.activity[0].id,id);
  f.space.clear();
  assert.equal(f.space.dormant.length,0);
});

test("ambiguity prevents borrowing a dormant identity",()=>{
  const {f,see}=scene();
  see(0,[box(.4),box(.46)]);
  const ids=f.space.activity.map(p=>p.id);
  see(.16,[]);
  see(.32,[box(.42)]);
  assert.ok(!ids.includes(f.space.activity[0].id));
});

test("a goal survives competing evidence and yields to manual guidance",()=>{
  const {a,f,see}=scene();
  for (let i=0;i<=4;i++)see(3+i*.16,[box(.43)]);
  a.decide(f,3.65);
  const task=f.pursuit;
  assert.equal(task.target.kind,"cup");
  see(3.8,[box(.44),box(.3,"book")]);
  a.decide(f,3.81);
  assert.equal(f.pursuit,task);
  assert.equal(a.explain(task.id).reason,"engaged");
  f.point(.2,.6,3.85);
  a.decide(f,3.9);
  assert.equal(f.pursuit,null);
  assert.equal(a.experience.get(task.id).reason,"manual");
});

test("caution, rest and lost evidence outrank even a confident goal",()=>{
  const {a,f,see}=scene();
  for(let i=0;i<5;i++)see(3+i*.16,[box(.43)]);
  a.cautionUntil=3.8;
  a.decide(f,3.65);
  assert.equal(f.pursuit,null);
  assert.equal(a.explain("entity1").reason,"caution");
  assert.equal(a.goals.constraint(a,f,4,true),"rest");
  see(3.85,[box(.43)]);
  a.decide(f,3.86);
  const id=f.pursuit.id;
  see(4,[]);
  a.decide(f,4.46);
  assert.equal(f.pursuit,null);
  assert.equal(a.experience.get(id).reason,"lost");
});

test("replay is repeatable and delayed evidence cannot appear before delivery",async()=>{
  const trace={fps:30,frames:240,samples:Array.from({length:48},(_,i)=>({
    frame:i*5,objects:[box(.32+.002*i)],patches:[],depth:new Uint8Array(14400).fill(143),
  }))};
  const modules=await controllers();
  const one=replay(trace,modules,{delay:6});
  assert.deepEqual(one,replay(trace,modules,{delay:6}));
  assert.equal(one.decisions[1].candidates.length,0);
  assert.equal(one.decisions[2].candidates[0].reason,"evidence");
  assert.ok(one.timeline.some(r=>r.moving));
  assert.notEqual(one.digest,replay(trace,modules,{delay:0}).digest);
});
