import test from "node:test";
import assert from "node:assert/strict";
import {palmSurface,reconstruct,translation} from "../diagnostics/web/affordance.js";
import {Flight} from "../diagnostics/web/flight.js";
import {Attention} from "../diagnostics/web/mind.js";
import {confirmedMotion} from "../diagnostics/web/senses.js";

const aspect=16/9;
function hand({x=.62,y=.71,roll=0,fold=false,mirror=false}={}) {
  const joints=Array.from({length:21},()=>[0,0,0]);
  for (const base of [5,9,13,17]) {
    for (let i=0;i<4;i++) {
      const angle=fold ? i*Math.PI/2 : 0;
      const lateral=(11-base)*.006*(mirror ? -1 : 1);
      const z=.081+.023*(fold ? Math.sin(angle) : i);
      const vertical=fold ? -.023*(1-Math.cos(angle)) : 0;
      joints[base+i]=[lateral,vertical*Math.cos(roll)-z*Math.sin(roll),
        z*Math.cos(roll)+vertical*Math.sin(roll)];
    }
  }
  const points=joints.map(([u,v,w])=>({x:x+u*1.4/(1+w),y:y+v*1.4/(1+w)}));
  return palmSurface(points,reconstruct(joints,mirror ? .01 : .99),aspect);
}

test("both hands expose an upward plane, rotation and curling remove support",()=>{
  for (const mirror of [true,false]) {
    assert.ok(hand({mirror}).normal[1]<-.99);
    for (const roll of [Math.PI/2,Math.PI]) assert.equal(hand({roll,mirror}),null);
    assert.equal(hand({fold:true,mirror}),null);
  }
  assert.equal(reconstruct([],1),null);
});

test("end-to-end policy leaves a shoulder for a new support, follows it, then releases",ctx=>{
  for (const hz of [10,15,30]) {
    const f=new Flight(true),mind=new Attention(0,()=>.5);
    mind.resetScene(0,true);
    let first=null,changes=0;
    for (let i=0;i<180;i++) {
      const t=i/30, present=i>=60;
      const x=.61+Math.max(0,t-4)*.035;
      const p=hand({x,y:.73,roll:.2});
      f.observe({face:{x:.37,y:.23},span:.38,hands:present ? [p.wrist] : [],
        right:{x:.58,y:.48,confidence:.86,slope:0}},t,t);
      if (i%(30/hz)===0) f.supports.observe(present ? [p] : [],t,aspect);
      if (i%3===0) mind.decide(f,t);
      const was=f.contact;
      const state=f.step(t,1/30,aspect);
      if (i===59) assert.equal(f.contact,"shoulder");
      if (f.contact!==was) changes++;
      if (f.contact==="palm") {
        first ??= t;
        assert.ok(Math.abs(state.x-p.x)<.018);
      }
    }
    ctx.diagnostic(hz+" Hz: transfer "+(first-2).toFixed(2)+" s, "+changes+" transitions");
    assert.ok(first>2.34 && first<4);
    assert.equal(f.contact,"palm");
    assert.equal(changes,3);
    f.supports.observe([],6,aspect);
    f.step(6,1/30,aspect);
    assert.notEqual(f.contact,"palm");
  }
});

test("selection depends on motives, eligibility, mode and persistence",()=>{
  const candidate=hand(),f=new Flight(true);
  f.desk={id:"desk",kind:"desk",x:.7,y:.75,confidence:.99,slope:0};
  f.deskStart=0;
  f.deskTime=4;
  f.drives={energy:.1,curiosity:0,trust:0,rest:1};
  f.step(4,.03,aspect);
  for (let i=1;i<=25;i++) {
    const t=4+i/15;
    f.deskTime=t;
    f.supports.observe([candidate],t,aspect);
    f.step(t,1/15,aspect);
  }
  assert.equal(f.contact,"desk");
  f.preference="shoulder";
  assert.equal(f.step(5.7,.03,aspect).patch,null);
  f.preference="auto";
  f.act("fly",5.72);
  assert.equal(f.step(5.75,.03,aspect).landed,false);
  assert.equal(f.supports.available(6).length,0);
});

test("linguistic motion must agree with the measured trajectory",()=>{
  assert.equal(confirmedMotion("right",[80,60,60,60,35,60]),null);
  assert.equal(confirmedMotion("left",[80,60,60,60,35,60]),"left");
  assert.equal(confirmedMotion("up",[]),null);
});

test("pinhole recovery follows approach and rejects degenerate projections",()=>{
  const joints=Array.from({length:21},(_,i)=>[.008*(i-10),.016*(i%3),.018*(i%4)]);
  for (const z of [1.2,.8,.55,.32]) {
    const points=joints.map(([u,v,w])=>({x:.5+.9*(u+.04)/(w+z),y:.5+.9*aspect*(v+.02)/(w+z)}));
    const estimate=translation(points,joints,aspect);
    assert.ok(Math.abs(estimate.z-z)<1e-6);
    assert.ok(Math.abs(estimate.x-.04)<1e-6);
  }
  assert.equal(translation(joints.map(()=>({x:.5,y:.5})),joints,aspect),null);
});

test("a rapid change of range invalidates an established support",()=>{
  const f=new Flight(true);
  for (let i=0;i<=30;i++) {
    f.supports.observe([{...hand(),position:{z:.5}}],i/15,aspect);
    f.step(i/15,1/15,aspect);
  }
  assert.equal(f.contact,"palm");
  f.supports.observe([{...hand(),position:{z:.32}}],2.06,aspect);
  assert.equal(f.step(2.06,.06,aspect).landed,false);
});

test("tracked displacement unlocks exploration while stationary clutter does not",()=>{
  function replay(move) {
    const f=new Flight(true), mind=new Attention(0,()=>.5);
    mind.resetScene(0,true);
    for (let i=0;i<=24;i++) {
      const t=i*.2;
      const x=.22+(move ? Math.max(0,Math.min(4,i-19))*.016 : 0);
      f.space.update([{left:x,right:x+.12,top:.35,bottom:.6}],t,aspect);
      mind.decide(f,t);
      f.step(t,.05,aspect);
    }
    return f.command?.kind;
  }
  assert.equal(replay(false),undefined);
  assert.equal(replay(true),"chase");
});
