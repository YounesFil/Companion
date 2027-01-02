import test from "node:test";
import assert from "node:assert/strict";
import {Flight} from "../diagnostics/web/flight.js";
import {footprintShift} from "../diagnostics/web/spatial.js";

test("footprint motion can differ from the room and rejects missing texture",()=>{
  const image=new Uint8Array(160*90*4),current=image.slice();
  const p={x:.5,y:.5}, room={dx:-1,dy:0};
  assert.equal(footprintShift(image,current,p,room),null);
  for (let y=35;y<55;y++) for (let x=65;x<95;x++) {
    const k=4*(160*y+x)+1;
    image[k]=(x*x+17*x*y+y*y)%201;
    current[k+4*(2-160)]=image[k]+12;
  }
  const shift=footprintShift(image,current,p,room);
  assert.ok(Math.abs(shift.x*160-2)<.2);
  assert.ok(Math.abs(shift.y*90+1)<.2);
  assert.equal(footprintShift(image,current,{x:0,y:0},room),null);
  assert.equal(footprintShift(image,new Uint8Array(image.length),p,room),null);
});

const site=(id,x)=>({geometric:1,site:id,x,y:.7,slope:0,confidence:.95,depth:.63,width:.08,height:.05});

test("local depth can bridge one existing contact but cannot create or renew a map point",()=>{
  const flight=new Flight(true);
  const local={continuation:true,x:.5,y:.7,depth:.63,slope:0,confidence:.65};
  flight.observeSites([local],.5,.51);
  assert.equal(flight.chooseSupport(.52,false),null);
  for (const t of [1,1.4]) flight.observeSites([site(2,.5)],t,t);
  flight.selected=flight.chooseSupport(1.41,false);
  flight.contact="desk";
  flight.landed=true;
  flight.x.p=.5;
  flight.y.p=.7;
  flight.touchTime=1.41;
  for (const t of [1.7,2,2.3]) {
    flight.observeSites([local],t,t+.01);
    flight.selected=flight.chooseSupport(t+.02,false);
    assert.equal(flight.selected.site,2);
    assert.equal(flight.selected.observedAt,1.4);
    assert.equal(flight.selected.confirmed,false);
  }
  assert.equal(flight.chooseSupport(2.6,false),null);
  flight.lift(2.4);
  assert.equal(flight.chooseSupport(2.45,false),null);
});

test("a moving support uses observation time and never transfers velocity to a new point",()=>{
  const flight=new Flight(true);
  flight.observeSites([site(9,.4)],1,1.1);
  flight.observeSites([site(9,.42)],1.2,1.4);
  const measured=flight.rigid.get(9);
  assert.ok(measured.vx>0 && measured.vx<.1);
  assert.equal(measured.vy,0);
  flight.observeSites([site(9,.5)],1.2,1.45);
  assert.equal(flight.rigid.get(9),measured);
  flight.observeSites([site(10,.43)],1.5,1.6);
  assert.equal(flight.rigid.get(10).vx,0);
  flight.observeSites([site(9,.45)],2.2,2.3);
  assert.equal(flight.rigid.get(9).vx,0);
});

test("reprojecting one plane can guide an approach but cannot establish contact",()=>{
  const flight=new Flight(true);
  for (let i=0;i<90;i++) {
    flight.observeSites([{...site(9,.7),confirmed:false}],i/30,i/30);
    flight.step(i/30,1/30,4/3);
    assert.equal(flight.landed,false);
  }
  assert.equal(flight.selected.site,9);
  flight.observeSites([{...site(9,.7),confirmed:true}],3,3);
  flight.step(3,1/30,4/3);
  assert.equal(flight.landed,false);
  flight.observeSites([{...site(9,.7),confirmed:true,loadable:true}],3.1,3.1);
  flight.step(3.1,1/30,4/3);
  assert.equal(flight.contact,"desk");
});

test("a novel site cannot interrupt contact evaluation on a still feasible site",()=>{
  const flight=new Flight(true);
  const current={...site(1,.2),id:"surface-1",since:1,confidence:.61};
  const next={...site(2,.7),id:"surface-2",since:1};
  flight.selected=current;
  assert.equal(flight.supports.select([next,current],flight,1.1),current);
  assert.equal(flight.supports.select([next,current],flight,1.4),current);
  flight.landed=true;
  flight.learned=false;
  assert.equal(flight.supports.select([next,current],flight,1.5),current);
  assert.equal(flight.supports.select([next],flight,1.6),next);
});

test("two concurrent rigid sites reach selection with separate identities",()=>{
  const flight=new Flight(true);
  const patches=[site(2,.3),site(3,.7)];
  flight.observeSites(patches,1,1.01);
  assert.equal(flight.chooseSupport(1.02,false),null);
  flight.observeSites(patches,1.4,1.41);
  assert.equal(flight.chooseSupport(1.42,false).id,"surface-3");
  flight.space.barriers=()=>[{left:.6,right:.9,top:.5,bottom:.85}];
  assert.equal(flight.chooseSupport(1.44,false).id,"surface-2");
  flight.preference="shoulder";
  assert.equal(flight.chooseSupport(1.45,false),null);
});

test("missing observations cannot refresh or reassign planted contact",()=>{
  const flight=new Flight(true);
  const patches=[site(6,.42)];
  flight.observeSites(patches,1,1.1);
  flight.observeSites(patches,1.4,1.41);
  flight.selected=flight.chooseSupport(1.45,false);
  flight.landed=true;
  flight.contact="desk";
  flight.touchTime=1.45;
  flight.observeSites([],1.3,1.46);
  assert.equal(flight.contact,"desk");
  flight.observeSites([site(7,.42)],1.5,1.55);
  assert.equal(flight.contact,null);
  assert.equal(flight.chooseSupport(1.56,false),null);
  flight.observeDesk(null,1.6,1.6);
  assert.equal(flight.rigidHistory.size,0);
});

test("a fresh observation can recover stability but stale evidence cannot",()=>{
  const flight=new Flight(true);
  const patches=[site(11,.5)];
  flight.observeSites(patches,1,1.1);
  flight.observeSites([],1.15,1.2);
  assert.equal(flight.chooseSupport(1.25,false),null);
  flight.observeSites(patches,1.4,1.42);
  assert.equal(flight.chooseSupport(1.43,false).site,11);
  flight.observeSites(patches,2.1,2.12);
  assert.equal(flight.chooseSupport(2.12,false),null);
});
