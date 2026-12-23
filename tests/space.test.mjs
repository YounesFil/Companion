import test from "node:test";
import assert from "node:assert/strict";
import {Space,foreground,steer,clearPath} from "../diagnostics/web/space.js";
import {Flight} from "../diagnostics/web/flight.js";
import {Attention} from "../diagnostics/web/mind.js";
import {headRegion,observePose} from "../diagnostics/web/support.js";
import {concealed} from "../diagnostics/web/senses.js";
import {matte} from "../diagnostics/web/room.js";

const aspect=16/9;
const pose=(x=.5,perch=.74)=>({face:{x,y:.36},span:.5,hands:[],
  right:{x:perch,y:.6,slope:0,confidence:.9},left:null});
const region={left:.41,right:.59,top:.31,bottom:.65};
const thumbnail=new Uint8Array(160*90*4);
function scene() {
  const data=new Uint8Array(160*90).fill(110);
  for (let j=28;j<59;j++) data.fill(230,j*160+66,j*160+94);
  return {width:160,height:90,data,reference:thumbnail};
}

test("head survives cropped shoulders and protects against a near command",()=>{
  const points=[];
  for (const [i,x] of [[0,.5],[7,.39],[8,.61]]) points[i]={x,y:.4,visibility:1};
  const head=headRegion(points,aspect);
  assert.equal(observePose(points),null);
  const f=new Flight(true);
  f.observe(null,0,0,head);
  assert.equal(f.space.barriers(.3,.2,aspect).length,1);
  assert.equal(f.space.barriers(.5,.2,aspect).length,0);
  const person=scene();
  person.data.fill(255);
  const mask=matte({person,head,aspect,state:{z:.5}});
  assert.equal(mask.data[108*384+192],255);
  assert.equal(mask.data[188*384+192],0);
});

test("a smooth patch below the nose cannot authorize landing",()=>{
  const f=new Flight(true);
  for (let i=0;i<90;i++) {
    f.observe(pose(.5,.5),i/30,i/30);
    const state=f.step(i/30,1/30,aspect);
    assert.ok(!state.landed && state.x>.68);
  }
});

test("midline crossings and a distant raised wrist cannot flip the survey route",()=>{
  const f=new Flight(true);
  for (let i=0;i<300;i++) {
    const p=pose(i%2 ? .51 : .55);
    p.right=null;
    p.hands=[{x:.14,y:.28}];
    f.observe(p,i/30,i/30);
    const state=f.step(i/30,1/30,aspect);
    if (i<50) assert.ok(Math.abs(state.x-.76)<.005);
    assert.ok(state.x>.61);
    assert.ok(Math.abs(f.x.v*aspect)<.36);
    assert.equal(state.landed,false);
  }
});

test("a blocked route uses an intermediate corner and a sealed passage holds",()=>{
  const p={x:.2,y:.5}, q={x:.8,y:.5};
  assert.ok(!clearPath(p,q,[region]));
  const waypoint=steer(p,q,[region],.18,aspect);
  assert.ok(waypoint!==p && waypoint!==q && clearPath(p,waypoint,[region]));
  assert.equal(steer(p,q,[{...region,top:0,bottom:1}],.18,aspect),p);
});

test("region identity outlives authority, requires renewed stability and resets on cuts",()=>{
  const s=new Space(), boxes=foreground(scene(),null,[],null);
  assert.equal(boxes.length,1);
  assert.equal(foreground(scene(),null,[],region).length,0);
  for (const t of [0,.2,.4]) s.update(boxes,t,aspect);
  const id=s.active(.4)[0].id;
  s.update([], .6,aspect);
  assert.equal(s.hidingPlace(.6,.2,aspect,{x:.8,y:.5}),null);
  assert.equal(s.active(1.1).length,0);
  s.update([{...region,left:.46,right:.64}],1.2,aspect);
  assert.equal(s.objects[0].id,id);
  assert.equal(s.active(1.2).length,0);
  s.update(boxes,.9,aspect);
  assert.equal(s.objects[0].left,.46);
  s.clear();
  assert.equal(s.objects.length,0);
});

test("hide reaches observed cover, rejects holes and stops when the object moves",()=>{
  const f=new Flight(true),depth=scene(),boxes=foreground(depth,null,[],null);
  for (const t of [0,.2,.4]) f.space.update(boxes,t,aspect);
  f.toggleCover(.4);
  assert.ok(f.space.cover);
  let state;
  for (let i=1;i<=60;i++) {
    const t=.4+i/30;
    if (i%6===0) f.space.update(boxes,t,aspect);
    state=f.step(t,1/30,aspect);
  }
  assert.ok(Math.abs(state.x-.5)<.01 && state.z>1.19);
  depth.stamp=2.4;
  const check=()=>concealed(matte({depth,thumbnail,state,aspect,time:2.4}),state);
  assert.ok(check());
  for (let j=35;j<50;j++) depth.data.fill(80,j*160+76,j*160+84);
  assert.ok(!check());
  f.space.update([{...region,left:.1,right:.28}],2.5,aspect);
  f.step(2.5,1/30,aspect);
  assert.equal(f.space.cover,null);
});

test("two quiet live minutes tolerate repeated model invitations",t=>{
  const f=new Flight(true), mind=new Attention(0,()=>.5);
  mind.resetScene(0,true);
  let grounded=0,trips=0;
  for (let i=0;i<3600;i++) {
    const now=i/30;
    f.observe(pose(),now,now);
    if (i%150===0) mind.suggest("play",now);
    if (i%3===0) mind.decide(f,now);
    if (f.command?.start===now) trips++;
    if (f.step(now,1/30,aspect).landed) grounded++;
  }
  t.diagnostic(trips+" trips, "+(grounded/30).toFixed(1)+" s perched");
  assert.ok(trips<=2 && grounded>110*30);
});

test("the opposite perch is reached without crossing the protected head",()=>{
  for (const hz of [24,30,60]) {
    const f=new Flight(true);
    for (let i=0;i<3*hz;i++) {
      const t=i/hz;
      const p=pose();
      p.face.y=.22;
      p.left={...p.right,x:.26,y:.55};
      p.right=null;
      p.span=.48;
      f.observe(p,t,t);
      const state=f.step(t,1/hz,aspect);
      const [head]=f.space.barriers(t,state.size,aspect);
      assert.ok(state.x<=head.left || state.x>=head.right || state.y>=head.bottom);
    }
    assert.ok(f.landed);
    for (let i=0;i<hz;i++) {
      const state=f.step(3.2+i/hz,1/hz,aspect);
      assert.equal(state.landed,false);
      assert.ok(Math.abs(state.x-.26)<.01 && Math.abs(state.y-.55)<.08);
    }
  }
});
