import test from "node:test";
import assert from "node:assert/strict";
import {selectPatch} from "../diagnostics/web/room.js";
import {Flight} from "../diagnostics/web/flight.js";
import {followEdge} from "../diagnostics/web/portrait.js";
import {Supports} from "../diagnostics/web/affordance.js";

test("the independent video witness follows clothing and rejects missing edges",()=>{
  const frame=(dy,flat=false)=>{
    const data=new Uint8Array(80*50*4);
    for (let y=0;y<50;y++) for (let x=0;x<80;x++) {
      const k=(y*80+x)*4;
      data.fill(flat ? 100 : y<25+dy ? 200 : 20+x%7*9,k,k+3);
    }
    return {width:80,height:50,data};
  };
  const patch={x:.5,y:.5,slope:0};
  assert.deepEqual(followEdge(frame(0),frame(2),patch),{x:.5,y:.54});
  assert.equal(followEdge(frame(0),frame(0,true),patch),null);
  assert.equal(followEdge(frame(0),frame(-8),patch),null);
});

test("experienced contact changes choices until the scene resets",()=>{
  const supports=new Supports(), f=new Flight(true);
  const a={id:"a",x:.7,y:.6,since:0}, b={...a,id:"b"};
  supports.record(a,false,1);
  supports.record(b,true,1);
  assert.equal(supports.select([a,b],f,2),b);
  supports.clear();
  assert.equal(supports.select([a,b],f,2),a);
});

test("unavailable supports prompt glides and pauses with no fabricated landing",()=>{
  const f=new Flight(true);
  let moving=0,still=0;
  for (let i=0;i<600;i++) {
    const p=f.step(i/30,1/30,16/9);
    assert.equal(p.landed,false);
    if (Math.hypot(f.x.v*16/9,f.y.v)>.05) moving++;
    else still++;
  }
  assert.ok(moving>120 && still>120);
});

test("the current mask can bridge a brief gap but cannot keep renewing a missing fit",()=>{
  const f=new Flight(true);
  const p={face:{x:.5,y:.32},hands:[],span:.5,bands:{left:[],right:[]},
    right:{x:.74,y:.6,slope:0,confidence:.9,measured:true}};
  const person={width:160,height:90,data:new Uint8Array(160*90)};
  person.data.fill(255,160*54);
  for (let i=0;i<=60;i++) {
    f.observe(p,i/30,i/30,null,person);
    f.step(i/30,1/30,16/9);
  }
  assert.ok(f.landed);
  for (const t of [2.05,2.1,2.15,2.2]) {
    f.observe({...p,right:null},t,t,null,person);
    assert.equal(f.step(t,.05,16/9).landed,t<2.19);
  }
});

test("revalidate the original footprint only while local depth stays planar",()=>{
  const p={x:.55,y:.7,width:.21,height:.14,slope:0,depth:140/255};
  const q={...p,x:.61};
  const data=Uint8Array.from({length:10000},(_,i)=>2*Math.floor(i/100));
  const map={data,width:100,height:100};
  assert.equal(selectPatch([q],p,null,[],map).x,p.x);
  data[7055]=240;
  assert.equal(selectPatch([q],p,null,[],map),q);
  assert.equal(selectPatch([],p,null,[],map),null);
});

test("a single lost side cannot redirect the glider across the face",()=>{
  const f=new Flight(true);
  const right={x:.74,y:.6,slope:0,confidence:.95,measured:true};
  const pose={face:{x:.5,y:.3},hands:[],span:.5,right,left:{...right,x:.26}};
  for (let i=0;i<=90;i++) {
    const t=i/30;
    f.observe(i===61 ? {...pose,right:null} : pose,t,t);
    f.step(t,1/30,16/9);
    assert.ok(f.x.p>.7);
  }
  assert.equal(f.selected.id,"shoulder-right");
  assert.ok(f.landed);
});
