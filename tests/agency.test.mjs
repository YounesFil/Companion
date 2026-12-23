import test from "node:test";
import assert from "node:assert/strict";
import {Flight} from "../diagnostics/web/flight.js";
import {Attention} from "../diagnostics/web/mind.js";

function simulation() {
  const flight=new Flight(true), mind=new Attention(0,()=>.5);
  mind.resetScene(0,true);
  mind.curiosity=.9;
  const observations={points:[[.41,.44],[.42,.45],[.43,.46],[.44,.48],[.435,.45]]};
  let time=0;
  function step(visible=true) {
    time+=.1;
    if (visible) mind.observeScene(flight.space,observations,time,[],null,null);
    mind.decide(flight,time);
    flight.step(time,.05,16/9);
    return flight.pursuit;
  }
  return {flight,mind,step};
}

test("persistent geometry can motivate a visit, first attending and then moving",()=>{
  const {flight,mind,step}=simulation();
  let chosen;
  for (let i=0;i<65&&!chosen;i++) chosen=step();
  assert.equal(chosen.target.kind,"detail");
  assert.ok(!chosen.moving);
  for (let i=0;i<8;i++) step();
  assert.equal(chosen.moving,true);
  assert.equal(flight.command,null);
  for (let i=0;i<45;i++) step();
  assert.ok(chosen.arrived);
  assert.equal(mind.experience.get(chosen.id).reward,1);
  assert.equal(flight.pursuit,null);
  mind.resetScene(11,true);
  assert.equal(mind.experience.size,0);
});

test("a target lost during approach is abandoned and its failure influences future visits",()=>{
  const {flight,mind,step}=simulation();
  for (let i=0;i<65&&!flight.pursuit?.moving;i++) step();
  const {id}=flight.pursuit;
  for (let i=0;i<9;i++) step(false);
  assert.equal(flight.pursuit,null);
  assert.equal(mind.experience.get(id).reward,0);
});

test("manual flight and sparse uncorroborated pixels cannot trigger target pursuit",()=>{
  const {flight,step}=simulation();
  flight.act("fly",0);
  for (let i=0;i<70;i++) assert.equal(step(),null);
  const empty=simulation();
  for (let i=0;i<70;i++) assert.equal(empty.step(i%12===0),null);
});

test("only the same identified support carries the planted feet",()=>{
  const f=new Flight(true);
  const patch={site:5,x:.45,y:.7,confidence:.8,width:.18,height:.12,slope:0,depth:.4};
  for (let i=0;i<=60;i++) {
    f.observeDesk(patch,i/30,i/30);
    f.step(i/30,1/30,16/9);
  }
  assert.equal(f.contact,"desk");
  f.observeDesk({...patch,x:.47},2.1,2.1);
  assert.ok(f.step(2.1,.03,16/9).x>.469);
  f.observeDesk({...patch,x:.48,site:6},2.2,2.2);
  assert.ok(f.step(2.2,.03,16/9).x<.471);
});
