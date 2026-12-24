import test from "node:test";
import assert from "node:assert/strict";
import {Space} from "../diagnostics/web/space.js";
import {predict} from "../diagnostics/web/tracks.js";
import {selectPatch} from "../diagnostics/web/room.js";
import {Flight} from "../diagnostics/web/flight.js";

const box=(x,appearance=[1,0])=>({label:"cup",left:x-.05,right:x+.05,
  top:.45,bottom:.6,confidence:.9,appearance});

test("recognition recovers identity but never stale movement or evidence",()=>{
  const s=new Space();
  s.observeActivity([box(.4)],0,1);
  s.observeActivity([box(.44)],.16,1);
  const id=s.activity[0].id;
  s.observeActivity([],.32,1);
  assert.equal(s.activity.length,0);
  assert.deepEqual(s.barriers(.35,.2,1),[]);
  s.observeActivity([box(.66)],1.2,1);
  const p=s.activity[0];
  assert.equal(p.id,id);
  assert.equal(p.since,1.2);
  assert.equal(p.vx,0);
  s.observeActivity([box(.66)],3.21,1);
  assert.notEqual(s.activity[0].id,id);
});

test("reject ambiguous, conflicting and cut-scene identities",()=>{
  for(const [initial,after] of [
    [[box(.35),box(.6)],[box(.45)]],
    [[box(.4)],[box(.4,[0,1])]],
    [[box(.45)],[box(.45),box(.48)]],
  ]){
    const s=new Space();
    s.observeActivity(initial,0,1);
    s.observeActivity([],.15,1);
    s.observeActivity(after,1,1);
    assert.ok(s.activity.every(p=>p.id>initial.length));
    s.clear();
    assert.equal(s.dormant.length,0);
  }
});

test("distinctive cups can exchange places across a gap",()=>{
  const s=new Space();
  s.observeActivity([box(.4),box(.6,[0,1])],0,1);
  s.observeActivity([],.3,1);
  s.observeActivity([box(.4,[0,1]),box(.6)],1,1);
  assert.deepEqual(s.activity.map(p=>p.id),[2,1]);
});

test("forecast responds to motion, discounts a reversal and stops on a pause",()=>{
  const s=new Space();
  for(const [i,x] of [.4,.44,.48,.46,.46].entries()){
    s.observeActivity([box(x)],i*.16,1);
    const p=s.activity[0],future=predict(p,.2);
    if(i===2)assert.ok(future.x>.52);
    if(i===3)assert.ok(Math.abs(future.x-x)<.01);
    if(i===4)assert.equal(future.x,p.x);
  }
});

test("fresh plane evidence can bridge a ranking gap only for occupied support",()=>{
  const f=new Flight(true);
  f.aspect=1;
  const patch={x:.55,y:.7,width:.21,height:.14,slope:0,depth:140/255,confidence:.9};
  const data=Uint8Array.from({length:10000},(_,i)=>2*Math.floor(i/100));
  const map={data,width:100,height:100,stamp:.6};
  for (const t of [0,.2,.4]) f.observeDesk(patch,t,t);
  const check=(hands=[])=>selectPatch([],f.candidate,null,hands,map);
  assert.equal(check(),null);
  f.contact="desk";
  f.landed=f.candidate.planted=true;
  assert.equal(check([[patch]]),null);
  data[7055]=225;
  assert.equal(check(),null);
  data[7055]=140;
  const bridge=check();
  assert.ok(bridge.revalidated);
  f.observeDesk(bridge,.6,.6);
  assert.equal(f.contact,"desk");
  map.stamp=.76;
  assert.equal(check(),null);
  f.observeDesk(null,.76,.76);
  assert.equal(f.landed,false);
});
