import test from "node:test";
import assert from "node:assert/strict";
import {PairTracker, supplementHeads} from "../diagnostics/web/tracks.js";
import {Attention} from "../diagnostics/web/mind.js";
import {Flight} from "../diagnostics/web/flight.js";
import {matte} from "../diagnostics/web/room.js";

const face=x=>({x,y:.4,size:.18});
const region=(x,owner)=>({left:x-.08,right:x+.08,top:.2,bottom:.45,owner,since:0});

test("two observations keep their owners when detection order changes",()=>{
  const tracker=new PairTracker();
  const [a,b]=tracker.update([face(.2),face(.7)],1,1.5);
  const next=tracker.update([face(.69),face(.23)],1.06,1.5);
  assert.deepEqual(next.map(p=>p.id),[b.id,a.id]);
  tracker.update([],1.11,1.5);
  assert.notEqual(tracker.update([face(.22)],1.15,1.5)[0].id,a.id);
});

test("an ambiguous assignment cannot inherit another person's goal",()=>{
  const tracker=new PairTracker();
  const old=tracker.update([face(.42),face(.58)],1,1);
  const next=tracker.update([face(.5),face(.5)],1.05,1);
  for (const q of next) assert.ok(!old.some(p=>p.id===q.id));
  assert.notEqual(next[0].id,next[1].id);
});

test("a second head is protected by both the route planner and the pixel mask",()=>{
  const f=new Flight(true);
  const heads=[region(.25,1),region(.75,2)];
  f.space.protect(heads[0],1,heads);
  assert.equal(f.space.barriers(1.01,.15,1).length,2);
  assert.equal(f.space.barriers(2,.15,1).length,0);
  const person={width:100,height:100,data:new Uint8Array(10000).fill(255)};
  const mask=matte({time:1,person,head:heads[0],people:heads,aspect:1,state:{z:1,spatial:true}});
  const alpha=x=>mask.data[110*mask.width+Math.floor(x*mask.width)];
  assert.ok(alpha(.25)>0 && alpha(.75)>0);
  assert.equal(alpha(.5),0);
});

test("switching to a different shoulder owner releases the planted feet",()=>{
  const f=new Flight(true);
  f.owner=1;
  f.contact="shoulder";
  f.landed=true;
  f.perch={x:.7,y:.6};
  f.observe({owner:2,face:{x:.5,y:.4},hands:[],span:.3},2,2,region(.5,2));
  assert.equal(f.contact,null);
  assert.equal(f.lastRelease,"personChanged");
  assert.equal(f.recover,null);
});

test("a request for one hand survives detector reorder but not disappearance",()=>{
  const m=new Attention(0);
  m.resetScene(0,true);
  const hand=x=>Array.from({length:21},(_,i)=>({x,y:i===0?.6:.5}));
  for (const t of [1,1.1,1.2]) m.observeHands([hand(.3),hand(.7)],[.9,.1],t,1);
  const menu=m.goals.options(m,1.2);
  assert.equal(menu.length,2);
  m.goals.propose("inspect 1",menu,1.2);
  m.observeHands([hand(.7),hand(.32)],[.1,.9],1.3,1);
  assert.ok(m.interests.get(menu[0].id).x<.4);
  m.observeHands([hand(.7)],[.1],1.4,1);
  assert.equal(m.goals.resolve(m,{},1.4),null);
  assert.ok(m.interests.has(menu[1].id));
});


test("a face without a body supplies no contact and duplicate heads are ignored",()=>{
  const primary={head:region(.25,1),pose:{face:{x:.25,y:.3}}};
  const box=originX=>({originX,originY:20,width:16,height:20});
  const people=supplementHeads([primary],[box(17),box(65),box(80)],100,100);
  assert.equal(people.length,2);
  assert.equal(people[0],primary);
  assert.equal(people[1].head.left,.65);
  assert.equal(people[1].pose,undefined);
  assert.equal(people[1].mask,undefined);
});
