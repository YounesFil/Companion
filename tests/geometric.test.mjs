import test from "node:test";
import assert from "node:assert/strict";
import {Flight} from "../diagnostics/web/flight.js";

const site=(id,x)=>({geometric:1,site:id,x,y:.7,slope:0,confidence:.95,depth:.63,width:.08,height:.05});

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
