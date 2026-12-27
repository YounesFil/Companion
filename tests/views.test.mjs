import test from "node:test";
import assert from "node:assert/strict";
import {candidateViews,snapshotTargets} from "../diagnostics/web/goals.js";

test("trajectory crops never borrow observations from a replaced track",()=>{
  const subject={id:"p",since:0,x:.2,y:.5,t:1};
  const attention={interests:new Map([["p",subject]])};
  const frames=[1,1.4,1.8].map(t=>{
    subject.t=t;
    subject.x=t/2;
    if (t===1.4) subject.since=t;
    return {targets:snapshotTargets(attention,t)};
  });
  const flight={x:{p:.5},y:{p:.5},aspect:1.5,viewpoint:()=>({x:.7,y:.5})};
  const view=candidateViews([subject],frames,flight,1.8);
  assert.deepEqual(view,[[-1,-1,70,50,60,30]]);
  flight.viewpoint=()=>null;
  assert.equal(candidateViews([subject],frames,flight,1.8)[0][5],-1);
});

test("reviewing a second subject cannot interrupt a flight or overwrite a queued choice",async ()=>{
  const {Goals}=await import("../diagnostics/web/goals.js");
  const goals=new Goals(0);
  const tracks=["a","b"].map(id=>({id,since:0,t:1,x:.6,y:.5,hits:4,kind:"hand",motion:.1}));
  const m={inquiry:{id:"a"},interests:new Map(tracks.map(p=>[p.id,p])),experience:new Map()};
  const f={space:{},mode:"auto",preference:"auto"};
  const options=goals.alternatives(m,f,1);
  assert.deepEqual(options.map(p=>p.id),["b"]);
  assert.equal(goals.propose("inspect 1",options,1),true);
  assert.deepEqual(goals.alternatives(m,f,1.1),[]);
  assert.equal(m.inquiry.id,"a");
  assert.equal(goals.proposal.id,"b");
  m.interests.delete("b");
  assert.deepEqual(goals.alternatives(m,f,1.15),[]);
  assert.equal(goals.proposal,null);
  m.inquiry=null;
  f.command={};
  assert.deepEqual(goals.alternatives(m,f,1.15),[]);
});
