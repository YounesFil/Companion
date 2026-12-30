import test from "node:test";
import assert from "node:assert/strict";
import {Goals} from "../diagnostics/web/goals.js";

function scene() {
  const goals=new Goals(0);
  const p={id:"entity4",kind:"book",x:.7,y:.5,since:1,t:3,hits:8,motion:.1};
  const m={interests:new Map([[p.id,p]]),experience:new Map(),energy:1,cautionUntil:0};
  const f={mode:"auto",preference:"auto",space:{},x:{p:.2},y:{p:.5},aspect:1,
    viewpoint:q=>({x:q.x,y:q.y})};
  const options=goals.options(m,3);
  goals.propose("inspect 1",options,3);
  p.t=4;
  return {goals,p,m,f,options};
}

test("the reviewer can select a live track independently of utility",()=>{
  const {goals,p,m,f}=scene();
  goals.evaluate=()=>assert.fail("model choice was reranked");
  p.x=.55;
  const choice=goals.select(m,f,4,false);
  assert.ok(choice.planned);
  assert.equal(choice.goal.x,.55);
  assert.equal(goals.proposal,null);
});

test("a proposal cannot claim an expired, rebound or unseen target",()=>{
  for (const change of [{since:3.7},{t:2.9},{kind:"cup"}]) {
    const {goals,p,m,f}=scene();
    Object.assign(p,change);
    assert.equal(goals.resolve(m,f,4),null);
  }
  const {goals,m,f,options}=scene();
  assert.equal(goals.resolve(m,f,6),null);
  for (const bad of ["inspect 2","inspect 0","abstain","land 1"])
    assert.equal(goals.propose(bad,options,3),false);
});

test("manual priority and blocked routes survive a visual objective",()=>{
  const {goals,m,f,p,options}=scene();
  f.mode="manual";
  assert.equal(goals.select(m,f,4,false),null);
  assert.equal(goals.proposal,null);
  goals.propose("inspect 1",options,3);
  f.mode="auto";
  f.viewpoint=()=>null;
  assert.equal(goals.resolve(m,f,4),null);
  assert.equal(goals.options(m,4)[0].row.at(-1),"blocked");
  p.since=4;
  assert.equal(goals.options(m,4)[0].row.at(-1),"new");
});

test("a visual request reserves a decision only while its track survives",()=>{
  const {goals,options,m,p}=scene();
  goals.question={stamp:3,options};
  assert.ok(goals.awaiting(m,4));
  assert.equal(goals.awaiting(m,6),false);
  assert.equal(goals.propose("inspect 1",options,3,6),false);
  p.since=3.5;
  assert.equal(goals.awaiting(m,4),false);
});

test("a fresh accepted target survives a pause without reusing stale geometry",()=>{
  const {goals,m,f,p,options}=scene();
  m.look=()=>{f.pointer={until:6}};
  goals.pauseUntil=5;
  assert.ok(goals.propose("inspect 1",options,3,4));
  assert.ok(goals.resolve(m,f,4).watching);
  assert.equal(f.pointer.until,4.35);
  p.t=5.5;
  p.x=.6;
  assert.equal(goals.resolve(m,f,5.5).goal.x,.6);
});

test("watching needs no clear flight path and expires with the observation",()=>{
  const {goals,m,f,options}=scene();
  goals.propose("watch 1",options,3,4);
  f.viewpoint=()=>assert.fail("watching requested a flight route");
  m.look=()=>{f.pointer={until:6}};
  assert.ok(goals.resolve(m,f,4).watching);
  assert.equal(f.pointer.until,4.35);
  assert.ok(f.pointer.planned);
  assert.equal(f.pointer.until,4.35);
  assert.equal(goals.resolve(m,f,4.5),null);
});
