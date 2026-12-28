import test from "node:test";
import assert from "node:assert/strict";
import {decodeLayer,depthOrder,transport} from "../diagnostics/web/layers.js";
import {Space} from "../diagnostics/web/space.js";
import {Flight} from "../diagnostics/web/flight.js";
import {Attention} from "../diagnostics/web/mind.js";
import {matte,visibleDepth} from "../diagnostics/web/room.js";
import {registerDepth} from "../diagnostics/web/spatial.js";
import {occludingHand} from "../diagnostics/web/senses.js";

function fixture(dx=0,d=220) {
  const info={layer:"hand",width:160,height:90};
  const reference=new Uint8ClampedArray(57600), bytes=new Uint8Array(16200);
  for (let y=33;y<55;y++) for (let x=50;x<74;x++) {
    const i=y*160+x+dx;
    bytes[i]=d;
    bytes[14400+(i>>3)] |= 1<<(i&7);
    reference[4*i]=130+(x*13+y*7)%121;
    reference[4*i+1]=125;
    reference[4*i+2]=95;
  }
  return {...info,reference,stamp:0,...decodeLayer(info,bytes)};
}

test("packed layers reject truncated masks and retain ordinal depth",()=>{
  assert.throws(()=>decodeLayer({layer:"hand",width:160,height:90},new Uint8Array(14400)));
  assert.equal(fixture().segment.depth,220);
  assert.equal(fixture().segment.mask[33*160+50],1);
});

test("camera-relative transport follows a reversal without accumulating drift",()=>{
  const map=fixture();
  for (const dx of [8,16,4,-8]) {
    const layer=transport(map,fixture(dx).reference,.13);
    assert.equal(layer.dx,dx/160);
    assert.equal(layer.dy,0);
    assert.equal(layer.mask[34*160+50+dx],1);
  }
  assert.equal(transport(map,map.reference,.25),null);
  assert.equal(transport(map,new Uint8Array(57600),.13),null);
});

test("camera and object motion share one depth footprint without stale duplicates",()=>{
  const map=fixture();
  const now=fixture(16).reference;
  const layer=transport(map,now,.13);
  const view=registerDepth(map,now,{x:4/160,y:0,dx:4,dy:0});
  assert.equal(view.segment.left,54);
  assert.equal(map.segment.left,50);
  const index=x=>40*160+x;
  // Similar background color can fool an RGB-only validity check.
  const old=4*index(56);
  now.set(view.reference.subarray(old,old+4),old);
  assert.equal(visibleDepth(view,now).data[index(56)],220);
  const gpu=visibleDepth(view,now,layer);
  assert.equal(gpu.data[index(56)],0);
  assert.equal(gpu.data[index(84)],220);
  assert.equal(visibleDepth(view,now,{...layer,stamp:-1}).data[index(56)],220);
});

test("a transported target hides only the correct side and releases old pixels",()=>{
  const thumbnail=fixture(16).reference;
  const args={thumbnail,time:.13,aspect:16/9,state:{z:1}};
  for (const d of [220,70]) {
    const depth=fixture(0,d), layer=transport(depth,thumbnail,.13);
    const mask=matte({...args,depth,layer});
    const at=x=>mask?.data[96*384+Math.floor(x*2.4)] || 0;
    assert.equal(at(80),d===220 ? 255 : 0);
    assert.equal(at(54),0);
    layer.order=depthOrder(layer,143);
    assert.equal(occludingHand(layer,{x:.5,y:.5,size:.2},depth),d===220);
    assert.equal(occludingHand(layer,{x:.9,y:.5,size:.2},depth),false);
  }
});

test("depth-separated wrist crossings do not start a dodge, contact still does",()=>{
  for (const order of ["front","behind","contact"]) {
    const f=new Flight(true);
    const wrist={x:.76,y:.4};
    f.observe({face:{x:.35,y:.4},span:.4,hands:[wrist]},1,1);
    f.space.layer={kind:"hand",stamp:.93,t:1,order,left:.69,right:.8,top:.3,bottom:.5};
    const state=f.step(1,.03,16/9);
    assert.equal(state.status==="Dodging",order==="contact");
    assert.equal(f.space.separated(wrist,1.3),false);
  }
});

test("visual labels require the same unambiguous track and expire on a cut",()=>{
  const s=new Space(), box={left:.41,right:.53,top:.4,bottom:.57};
  const cue={activity:"waving",cell:"middle-center",item:"book",relation:"on surface"};
  for (let n=0;n<=6;n++) {
    const t=n*.2;
    s.update([box],t,1);
    if (n===1 || n===6) s.interpret(cue,s.snapshot(t),t);
    if (n===1) assert.equal(s.focus(t),null);
  }
  assert.equal(s.context.activity,"uncertain");
  assert.equal(s.focus(1.3).item,"book");
  assert.equal(s.focus(2),null);
  s.clear();
  assert.equal(s.context,null);
  assert.equal(s.focus(1.3),null);
});

test("motion corroborates a wave and repeated quiet work biases observation",()=>{
  const s=new Space();
  [.2,.25,.31,.27,.21].forEach((x,i)=>s.observePalm({x,y:.3},i*.09));
  assert.equal(s.interpret({activity:"waving"},[],.45).activity,"waving");
  const mind=new Attention(0);
  for (const t of [1,4]) mind.contextualize("workspace","person",t,{activity:"reading",people:"several"});
  assert.ok(mind.bias("observe",4)>0 && mind.bias("approach",4)<0 && mind.bias("rest",4)>0);
  assert.equal(mind.bias("observe",14),0);
});

test("two candidate objects in the same cell cannot acquire the same label",()=>{
  const s=new Space();
  for (let i=0;i<4;i++) {
    const t=i*.2;
    s.update([.37,.55].map(left=>({left,right:left+.05,top:.4,bottom:.5})),t,1);
    s.interpret({item:"book",cell:"middle-center",relation:"on surface"},s.snapshot(t),t);
    assert.equal(s.focus(t),null);
  }
});
