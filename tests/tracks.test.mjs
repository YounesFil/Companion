import test from "node:test";
import assert from "node:assert/strict";
import {Space} from "../diagnostics/web/space.js";
import {Flight} from "../diagnostics/web/flight.js";
import {Attention} from "../diagnostics/web/mind.js";
import {rangeFor,depthOffset,supplementHeads} from "../diagnostics/web/tracks.js";
import {matte} from "../diagnostics/web/room.js";

const aspect=16/9;
test("an independent face box completes the same profile even after another face",()=>{
  const subject={pose:{face:{x:.6,y:.3}},head:null};
  const detected=supplementHeads([subject],[
    {originX:10,originY:20,width:20,height:20},
    {originX:50,originY:20,width:20,height:20},
  ],100,100);
  assert.equal(detected.length,2);
  assert.equal(detected[0].pose,subject.pose);
  assert.equal(detected[0].head.left,.5);
  assert.equal(subject.head,null);
});

const box=(x,z=1)=>({left:x-.04,right:x+.04,top:.41,bottom:.51,z});

test("a moving track accepts a delayed label but cannot serve as stationary cover",()=>{
  const space=new Space(), history=[];
  for(let i=0;i<18;i++) {
    const t=i/5;
    space.update([box(.2+t*.12)],t,aspect);
    history.push(space.snapshot(t));
    if (i>0) assert.equal(history[i][0].id,history[1][0].id);
    if (i===8 || i===16) {
      const past=history[i-5];
      const cell=past[0].x<1/3 ? "middle-left" : "middle-center";
      space.interpret({item:"cup",relation:"on surface",cell},past,t);
    }
  }
  assert.equal(space.focus(3.4).item,"cup");
  assert.equal(space.hidingPlace(3.4,.08,aspect,{x:.8,y:.4}),null);
  space.update([],3.6,aspect);
  assert.equal(space.focus(3.6),null);
  assert.ok(space.barriers(3.6,.1,aspect).length);
});

test("recognition alone never becomes a collision surface",()=>{
  const s=new Space(),depth={width:10,height:10,data:new Uint8Array(100).fill(200)};
  for(let i=0;i<3;i++)s.observeActivity([{...box(.25),label:"cup",confidence:.84}],i/5,aspect,{...depth,stamp:i/5},143);
  assert.equal(s.activity.length,1);
  assert.equal(s.barriers(.4,.2,aspect).length,0);
  s.clear();
  assert.equal(s.activity.length,0);
});

test("range changes the selected flight distance and the controller can attain it",()=>{
  for (const z of [.78,1.28]) {
    const f=new Flight(true),a=new Attention(0,()=>.5);
    a.resetScene(0,true);
    a.curiosity=.9;
    let arrived=false;
    for(let i=0;i<360;i++){
      const t=i/30;
      if (i%6===0){
        f.space.update([box(.3+.12*(3-Math.abs(3-t%6)),z)],t,aspect);
        a.observeScene(f.space,null,t,[],null,null);
      }
      if(i%3===0)a.decide(f,t);
      const state=f.step(t,1/30,aspect);
      if(f.pursuit?.arrived && Math.abs(state.z-z)<.07) arrived=true;
    }
    assert.ok(arrived,"missing arrival at "+z);
  }
});

test("head ordering requires a recent aligned depth sample",()=>{
  const thumbnail=new Uint8Array(160*90*4);
  const person={width:16,height:9,data:new Uint8Array(144).fill(255)};
  const depth={...person,stamp:0,reference:thumbnail,data:new Uint8Array(144).fill(143)};
  const head={left:.4,right:.6,top:.2,bottom:.65};
  const opacity=(z,time)=>matte({person,head,depth,thumbnail,time,aspect,
    state:{z,landed:false}})?.data[108*384+192] ?? 0;
  assert.equal(opacity(.65,0),0);
  assert.equal(opacity(1.32,0),255);
  assert.equal(opacity(.65,.3),255);
  assert.ok(Math.abs(depthOffset(rangeFor(186,143))-43)<1e-6);
});

test("different categories do not inherit a visit and stale observations cannot revive it",()=>{
  const s=new Space(), a=new Attention(0,()=>.5);
  a.resetScene(0,true);
  function see(label,t) {
    s.observeActivity([{...box(.35),label,confidence:.9}],t,aspect);
    a.observeObjects(s,t);
    return s.activity[0].id;
  }
  const cup=see("cup",0);
  assert.equal(see("cup",.2),cup);
  const book=see("book",.4);
  assert.notEqual(cup,book);
  assert.equal(see("cup",.3),book);
  a.expire(2);
  assert.equal(a.interests.size,0);
});

test("a short failed landing delays only a return to that location",()=>{
  const f=new Flight(true);
  const patch={x:.61,y:.72,width:.23,height:.12,confidence:.89,slope:0,depth:.52};
  for(let i=0;i<48;i++) {
    if(i%6===0) f.observeDesk(patch,i/30,i/30);
    f.step(i/30,1/30,aspect);
  }
  assert.ok(f.landed);
  f.observeDesk(null,1.6,1.6);
  assert.equal(f.landed,false);
  for(const t of [1.8,2,2.2]) f.observeDesk(patch,t,t);
  assert.equal(f.desk,null);
  for(const t of [2.4,2.6,2.8]) f.observeDesk({...patch,x:.28},t,t);
  assert.ok(f.desk);
});
