import test from "node:test";
import assert from "node:assert/strict";
import {Flight} from "../diagnostics/web/flight.js";
import {Attention} from "../diagnostics/web/mind.js";
import {localMotion} from "../diagnostics/web/room.js";

const aspect=16/9;

test("separate changes attract attention at a source rather than their midpoint",()=>{
  const frame=new Uint8Array(160*90*4);
  const changed=frame.slice();
  for(let y=30;y<46;y++) for(const start of [24,120])
    for(let x=start;x<start+12;x++) changed[4*(160*y+x)+1]=200;
  const left=localMotion(frame,changed,null,{x:.19,y:.42});
  assert.ok(left.x<.3);
  const right=localMotion(frame,changed,{left:0,right:.5,top:0,bottom:1},left);
  assert.ok(right.x>.7);
  assert.equal(localMotion(frame,changed.fill(120)),null);
});

test("movement corroborates a detection without extending its lifetime",()=>{
  const a=new Attention(0,()=>.5),f=new Flight(true);
  a.resetScene(0,true);
  f.space.observeActivity([{left:.3,right:.5,top:.4,bottom:.6,label:"cup",confidence:.9}],1,aspect);
  a.observeObjects(f.space,1);
  a.observeMotion(f.space,{x:.4,y:.5,energy:.9},1.1,aspect);
  assert.equal(a.interests.size,1);
  const p=a.interests.get("entity1");
  assert.equal(p.t,1);
  assert.equal(p.motion,.9);
  a.expire(1.8);
  assert.equal(a.interests.size,0);
});

test("a hand can become a target between depth results and rejects old frames",()=>{
  const a=new Attention(0,()=>.5);
  a.resetScene(0,true);
  for(const t of [1,1.12,1.24,1.36])a.observeHand({x:.35,y:.4},t);
  a.observeHand({x:.85,y:.4},1.1);
  assert.equal(a.interests.get("hand").hits,4);
  assert.equal(a.interests.get("hand").x,.35);
  a.observeHand({x:.85,y:.4},1.45);
  assert.equal(a.interests.get("hand").hits,1);
});

test("a high scoring nearby point cannot block a feasible trip",()=>{
  const a=new Attention(0,()=>.5),f=new Flight(true);
  a.resetScene(0,true);
  for(const t of [3,3.2,3.4,3.6]){
    a.offer("close",{x:.76,y:.5},"object",1,t);
    a.offer("far",{x:.54,y:.5},"object",.85,t);
  }
  f.viewpoint=p=>({x:p.x,y:p.y});
  const result=a.goals.select(a,f,3.61,false);
  assert.equal(result.p.id,"far");
});

test("a second viewing angle needs clearance and yields to new obstructions",()=>{
  const f=new Flight(true),target={x:.45,y:.42,motion:0};
  const goal={x:.62,y:.53,z:1};
  const path=f.nextView(target,2,goal,.8);
  assert.ok(path);
  const end=f.followView(target,3,path);
  assert.ok(Math.hypot((end.x-goal.x)*aspect,end.y-goal.y)>.12);
  f.space.barriers=()=>[{left:end.x-.02,right:end.x+.02,top:end.y-.02,bottom:end.y+.02}];
  assert.equal(f.followView(target,3,path),null);
  assert.equal(f.nextView({...target,motion:.9},2,goal,.8),null);
});

test("a blocked preferred radius still admits a wider safe viewpoint",()=>{
  const f=new Flight(true),target={x:.4,y:.4};
  f.space.barriers=()=>[{left:.22,right:.58,top:.21,bottom:.82}];
  const p=f.viewpoint(target,1);
  assert.ok(p && p.x>.58);
  f.space.barriers=()=>[{left:0,right:1,top:0,bottom:1}];
  assert.equal(f.viewpoint(target,1),null);
});

test("an investigation survives a detour around a foreground obstacle",()=>{
  const f=new Flight(true);
  const obstacle={left:.46,right:.56,top:.35,bottom:.61};
  f.space.barriers=()=>[obstacle];
  const goal={x:.3,y:.5,z:1};
  const task={moving:true,target:{x:.15,y:.6},goal,until:5};
  f.pursuit=task;
  for(let i=0;i<100;i++){
    const {x,y}=f.step(i/30,1/30,aspect);
    assert.equal(f.pursuit,task);
    assert.ok(x<=obstacle.left || x>=obstacle.right || y<=obstacle.top || y>=obstacle.bottom);
  }
  assert.ok(Math.hypot(f.x.p-goal.x,f.y.p-goal.y)<.01);
});

test("a continuous hand crossing keeps clearance without renewing the startle timer",()=>{
  const a=new Attention(0,()=>.5),f=new Flight(true);
  a.resetScene(0,true);
  let caution,trust;
  for(let i=0;i<16;i++){
    const t=2+i*.08;
    const hand={x:f.x.p+(i%2 ? .002 : -.002),y:f.y.p-f.scale*.4};
    f.observe({face:{x:.3,y:.3},hands:[hand],span:.4},t,t);
    a.decide(f,t);
    f.step(t,1/30,aspect);
    if(!i){caution=a.cautionUntil;trust=a.trust;}
    assert.equal(a.cautionUntil,caution);
    assert.equal(a.trust,trust);
    assert.ok(f.blockUntil>t);
    assert.equal(f.pursuit,null);
    assert.equal(f.refuge.side,1);
  }
  assert.equal(a.goals.constraint(a,f,3.4,false),"caution");
  assert.equal(a.goals.constraint(a,f,4,false),null);
});
