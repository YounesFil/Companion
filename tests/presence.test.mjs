import test from "node:test";
import assert from "node:assert/strict";
import {AnalysisBudget} from "../diagnostics/web/senses.js";
import {shoulderSample, unchanged} from "../diagnostics/web/portrait.js";
import {Flight} from "../diagnostics/web/flight.js";
import {anchorDepth, change, matte, selectPatch, suggestion} from "../diagnostics/web/room.js";

const ratio=16/9;
const desk={x:.61,y:.78,width:.20,height:.14,slope:.12,depth:.55,confidence:.81};
const pose=(x,y,slope=.24,span=.5)=>({face:{x:.5,y:.36},hands:[],span,
  right:{x,y,slope,confidence:.78},left:null});

function frame(f,body,t) {
  f.observe(body,t,t);
  return f.step(t,1/30,ratio);
}

test("stationary contact rejects seeded landmark jitter and follows a shrug", t=>{
  const f=new Flight(true);
  let seed=4819;
  const noise=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/2**32-.5)*2;
  let raw=0, filtered=0, baseline=0, held=.7, oldY=.62, angle=0, size=0;
  for (let i=0;i<360;i++) {
    const x=.7+.003*noise(), y=.62+.004*noise();
    const state=frame(f,pose(x,y,.24+.095*noise(),.5+.012*noise()),i/30);
    const gain=Math.min(.9,.42+20*Math.abs(y-oldY));
    oldY+=gain*(y-oldY);
    held+=gain*(x-held);
    if (i<60) continue;
    assert.ok(state.landed);
    raw+=((x-.7)*1280)**2;
    filtered+=((state.x-.7)*1280)**2;
    baseline+=((held-.7)*1280)**2;
    angle+=(state.angle+Math.atan(.24/ratio))**2;
    size+=((state.size-.5*ratio*.29)*720)**2;
  }
  const rms=x=>Math.sqrt(x/300);
  t.diagnostic("RMS at 720p, px: raw horizontal "+rms(raw).toFixed(3)+
    ", previous filter "+rms(baseline).toFixed(3)+", filtered "+rms(filtered).toFixed(3)+
    ", size "+rms(size).toFixed(3)+", angle radians "+rms(angle).toFixed(4));
  assert.ok(rms(filtered)<.67 && filtered<baseline*.4);
  assert.ok(rms(angle)<.017 && rms(size)<1.2);
  for (let i=0;i<4;i++) frame(f,pose(.715,.60),12+i/30);
  assert.ok(f.landed);
  t.diagnostic("100 ms shrug residual pixels "+[(f.x.p-.715)*1280,(f.y.p-.6)*720].map(v=>v.toFixed(3)));
  assert.ok(Math.abs(f.x.p-.715)<.002 && Math.abs(f.y.p-.60)<.003);
  assert.equal(frame(f,pose(.715,.54),12.14).landed,false);
});

function seat(f, patch=desk) {
  for (let i=0;i<=60;i++) {
    const t=i/30;
    if (i%6===0) f.observeDesk(patch,t,t+.03);
    const state=frame(f,null,t+.03);
    if (i<12) assert.equal(state.landed,false);
  }
  return f;
}

test("desk support is independent of pose and expires on loss or staleness",()=>{
  for (const mode of ["loss","time","move"]) {
    const f=seat(new Flight(true));
    assert.ok(f.landed);
    const s=f.step(2.04,.01,ratio);
    assert.equal(s.status,"On surface");
    assert.equal(s.patch.kind,"desk");
    assert.ok(Math.abs(s.angle+Math.atan(desk.slope))<.001);
    if (mode==="loss") f.observeDesk(null,2.2,2.25);
    if (mode==="move") f.observeDesk({...desk,x:.79},2.2,2.25);
    assert.equal(f.step(mode==="time" ? 2.6 : 2.26,.02,ratio).landed,false);
  }
});

test("no desk from poor quality, conflicting preferences or delayed results",()=>{
  const f=seat(new Flight(true),{...desk,confidence:.49});
  assert.equal(f.desk,null);
  const g=new Flight(true);
  g.preference="shoulder";
  assert.equal(seat(g).landed,false);
  g.preference="desk";
  g.observeDesk(null,1.96,2.04);
  assert.ok(g.desk);
  g.observeDesk(null,2.10,2.04);
  assert.ok(g.desk);
  g.observeDesk(desk,2.15,3);
  assert.equal(g.step(3,.04,ratio).patch,null);
});

test("prefer a known clear spot, reject people and hands inside its footprint",()=>{
  const other={...desk,x:.28,confidence:.91};
  const options=[other,desk];
  assert.equal(selectPatch(options,desk,null,[]),desk);
  assert.equal(selectPatch(options,desk,null,[[{x:.61,y:.75}]]),other);
  const person={width:10,height:10,data:new Uint8Array(100)};
  person.data[76]=250;
  assert.equal(selectPatch(options,desk,person,[]),other);
  person.data.fill(255);
  assert.equal(selectPatch(options,desk,person,[]),null);
});

const state={x:.61,y:.78,z:1,patch:{...desk,kind:"desk"}};
const at=(m,x,y)=>m.data[Math.floor(y*m.height)*m.width+Math.floor(x*m.width)];

test("near pixels hide the virtual layer while distant and changed pixels stay visible",()=>{
  const thumbnail=new Uint8Array(160*90*4);
  const depth={width:160,height:90,data:new Uint8Array(160*90),reference:thumbnail.slice()};
  depth.data.fill(80);
  depth.data[45*160+80]=225;
  const args={state,aspect:ratio,thumbnail,depth,hands:[]};
  const mask=matte(args);
  assert.equal(at(mask,.501,.501),255);
  assert.equal(at(mask,.4,.5),0);
  assert.equal(anchorDepth(depth,{x:.1,y:.1,slope:0,kind:"shoulder"}),80);
  thumbnail[4*(45*160+80)+1]=120;
  assert.equal(matte(args),null);
  assert.equal(matte({...args,depth:null}),null);
});

test("a close hand cuts palm and fingers separately while a small hand does not",()=>{
  const points=[{x:.5,y:.77}];
  for (let j=0;j<5;j++) {
    for (let i=0;i<4;i++) points.push({x:.34+j*.064, y:.55-.10*i});
  }
  const args={aspect:ratio,span:.49,state,hands:[points]};
  const mask=matte(args);
  assert.equal(at(mask,.5,.63),255);
  assert.equal(at(mask,.468,.29),255);
  assert.equal(at(mask,.50,.29),0);
  const far=points.map(({x,y})=>({x:.5+.12*(x-.5),y:.5+.12*(y-.5)}));
  assert.equal(matte({...args,hands:[far]}),null);
});

test("motion localization distinguishes local interest and global discontinuity",()=>{
  const a=new Uint8Array(160*90*4), b=a.slice();
  for (let y=40;y<53;y++) b.fill(150,4*(160*y+95),4*(160*y+108));
  const local=change(a,b);
  assert.ok(local.spot.x>.58 && local.spot.y>.44 && !local.cut);
  assert.deepEqual(change(a,b.fill(130)),{spot:null,cut:true});
  assert.equal(change(a,a).spot,null);
});

test("interpretation never invents a person or a valid landing",()=>{
  const f=new Flight(true);
  assert.equal(suggestion("person",f),null);
  assert.equal(suggestion("desk",f),"observe");
  assert.equal(suggestion("summon",f),null);
  f.pose=pose(.7,.62);
  f.desk=desk;
  assert.equal(suggestion("person",f),"approach");
  assert.equal(suggestion("desk",f),"perch");
});

test("startup is staggered and overloaded rendering defers optional analysis",()=>{
  const budget=new AnalysisBudget(0);
  assert.equal(budget.interval("depth",.2),Infinity);
  assert.equal(budget.interval("interpret",1.9),Infinity);
  assert.equal(budget.interval("depth",.5),.19);
  for (let i=1;i<=180;i++) budget.draw(i/60);
  assert.equal(budget.interval("interpret",3),4.8);
  for (let i=1;i<=3;i++) budget.draw(3+i/14);
  assert.equal(budget.interval("interpret",3.3),Infinity);
  assert.ok(budget.interval("depth",3.3)>.19);
  for (let i=1;i<=120;i++) budget.draw(3.22+i/60);
  assert.equal(budget.interval("interpret",5.3),4.8);
});

test("a still, textured shoulder can supply independent short-lived evidence",()=>{
  const image={width:240,height:135,data:new Uint8Array(240*135*4)};
  const patch={x:.5,y:.6,slope:0};
  const fill=(offset,plain=false)=>{
    for (let y=0;y<135;y++) for (let x=0;x<240;x++) {
      const value=y<81+offset ? 185 : plain ? 60 : 60+30*(x%2);
      image.data.fill(value,4*(240*y+x),4*(240*y+x+1));
    }
    return shoulderSample(image,patch);
  };
  const reference=fill(0);
  assert.equal(unchanged(reference,fill(0)),true);
  assert.equal(unchanged(reference,fill(-2)),false);
  assert.equal(unchanged(reference,fill(0,true)),false);
  assert.equal(unchanged(reference,null),false);
  for (const release of ["expired","changed","missing"]) {
    const f=new Flight(true);
    for (let i=0;i<=60;i++) frame(f,pose(.74,.6,0),i/30);
    assert.ok(f.landed);
    f.confirm(2.09,true);
    assert.equal(f.step(2.115,.02,ratio).landed,true);
    assert.equal(f.pose,null);
    if (release==="missing") f.observe(null,2.12,2.13);
    if (release==="changed") f.confirm(2.122,false);
    if (release==="expired") f.confirm(2.155,true);
    assert.equal(f.step(release==="expired" ? 2.162 : 2.14,.02,ratio).landed,false);
  }
});
