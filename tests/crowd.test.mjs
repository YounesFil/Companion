import test from "node:test";
import assert from "node:assert/strict";
import {Crowd, assignment} from "../diagnostics/web/crowd.js";
import {Attention} from "../diagnostics/web/mind.js";
import {Flight} from "../diagnostics/web/flight.js";

const box=(x,confidence=.9,appearance=[1,0])=>({
  left:x-.1,right:x+.1,top:.2,bottom:.8,confidence,appearance,
});

test("assignment allows a miss and avoids a greedy identity swap",()=>{
  assert.deepEqual(assignment([[.1,.2],[.11,.9],[Infinity,Infinity]],.8),[[1,0],[0,1]]);
  assert.deepEqual(assignment([[],[]],.8),[]);
  assert.deepEqual(assignment([[.9],[.1]],.8),[[1,0]]);
});

test("motion and clothing preserve independent trajectories through crossing",()=>{
  const c=new Crowd(),other=x=>box(x,.9,[0,1]);
  c.update([box(.32),other(.68)],1);
  const [a,b]=c.update([box(.4),other(.6)],1.1);
  const crossed=c.update([other(.52),box(.48)],1.2);
  assert.equal(crossed.find(p=>p.id===a.id).x,.48);
  assert.equal(crossed.find(p=>p.id===b.id).x,.52);
  assert.equal(c.update([box(.56),other(.44)],1.3).find(p=>p.id===a.id).x,.56);
});

test("weak boxes require a strong confirmed recent track",()=>{
  const c=new Crowd();
  c.update([box(.3,.2)],1);
  assert.equal(c.tracks.length,0);
  c.update([box(.3)],1.1);
  const [p]=c.update([box(.3)],1.2);
  assert.equal(c.update([box(.31,.25)],1.3)[0].id,p.id);
  assert.deepEqual(c.update([box(.32,.2)],1.7),[]);
  assert.ok(c.missing(p.id,1.7));
  assert.equal(c.update([box(.32)],1.8)[0].id,p.id);
  assert.deepEqual(c.update([box(.32)],2.7),[]);
  assert.equal(c.tracks.length,1);
  assert.notEqual(c.tracks[0].id,p.id);
});

test("camera displacement is not learned as a pedestrian's velocity",()=>{
  const c=new Crowd(),origin=Symbol();
  c.update([box(.3)],1,{origin,x:0,y:0});
  const [p]=c.update([box(.7)],1.1,{origin,x:.4,y:0});
  assert.ok(Math.abs(p.vx)<1e-10);
  assert.deepEqual(c.update([],1),[]);
  assert.equal(c.stamp,1.1);
});

test("body evidence and the primary pose do not create duplicate targets",()=>{
  const m=new Attention(0);
  const pose={owner:9,face:{x:.4,y:.3}};
  m.observePeople([],1,pose);
  m.observeBodies([box(.4)],1.1);
  m.observeBodies([box(.4)],1.2);
  m.observePeople([],1.22,pose);
  assert.deepEqual([...m.interests.keys()],["personB1"]);
  assert.equal(m.people.visible.get(9),"personB1");
  m.observeBodies([],1.3);
  assert.equal(m.interests.size,0);
  m.observePeople([],2.3,pose);
  assert.equal(m.interests.size,1);
  assert.ok(m.interests.has(m.people.visible.get(9)));
  assert.ok(!m.interests.has("personB1"));
  m.resetScene(3,true);
  assert.equal(m.crowd.tracks.length,0);
});

test("a wrist blocks a planned inspection until it expires or depth separates it",()=>{
  const f=new Flight(true);
  f.pose={hands:[{x:.32,y:.42}]};
  f.sampleTime=1;
  const [b]=f.wristBarriers(1.05);
  assert.ok(b.left<.32 && b.right>.32);
  assert.equal(f.wristBarriers(1.11).length,0);
  f.space.separated=()=>true;
  assert.equal(f.wristBarriers(1.05).length,0);
});

test("a hand releases control and recovery requires a fresh view within the original deadline",()=>{
  const m=new Attention(0),f=new Flight(true);
  const g=m.goals;
  for (const t of [1,1.1,1.2]) m.observeBodies([box(.4)],t);
  const p=m.interests.get("personB1");
  g.startInquiry(m,f,1.2,{p,goal:{x:.6,y:.5},planned:true});
  const deadline=m.inquiry.until;
  m.inquiry.moving=true;
  assert.ok(g.yieldToHand(m,f,1.25));
  assert.equal(f.pursuit,null);
  f.blockUntil=1.45;
  m.observeBodies([box(.39)],1.4);
  assert.ok(g.update(m,f,1.5,false));
  assert.equal(f.pursuit,null);
  m.observeBodies([box(.37)],1.55);
  assert.ok(g.update(m,f,1.57,false));
  assert.equal(f.pursuit.id,p.id);
  assert.equal(f.pursuit.until,deadline);
  assert.equal(f.pursuit.target.t,1.55);
  assert.ok(!f.pursuit.moving);
  f.pursuit.moving=true;
  assert.equal(g.yieldToHand(m,f,1.6),false);
});

test("a manual command discards an interrupted inspection",()=>{
  const m=new Attention(0),f=new Flight(true);
  m.goals.deferred={id:"personB1",since:1,until:7,stamp:1.4};
  f.command={kind:"spin",start:1.5};
  m.decide(f,1.51);
  assert.equal(m.goals.deferred,null);
  assert.equal(f.pursuit,null);
});
