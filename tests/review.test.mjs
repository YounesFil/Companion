import {Attention} from "../diagnostics/web/mind.js";
import test from "node:test";
import assert from "node:assert/strict";
import {contactDrift} from "../diagnostics/web/optics.js";
import {Senses, coveredFeet, sameContact, responseGoal} from "../diagnostics/web/senses.js";

test("projection residual distinguishes floating from correct feet",()=>{
  const patch={x:.75,y:.75};
  assert.equal(contactDrift(patch,{x:.5,y:-.5},16/9),0);
  assert.equal(contactDrift(patch,{x:.5,y:.1},16/9),.3);
});

test("a review applies only to an uninterrupted contact in the same place",()=>{
  const frame={kind:"desk",touch:1,x:.7,y:.8};
  const flight={contact:"desk",touchTime:1,x:{p:.7},y:{p:.8},aspect:1.78};
  assert.ok(sameContact(frame,flight));
  assert.ok(!sameContact(frame,{...flight,touchTime:2}));
  assert.ok(!sameContact(frame,{...flight,x:{p:.3}}));
  assert.equal(responseGoal({action:"approach"},flight),"observe");
  assert.equal(responseGoal({action:"perch"},flight),"observe");
});

test("both feet must be masked before triggering an obstruction check",()=>{
  const mask={width:100,height:100,data:new Uint8Array(10000)};
  const state={landed:true,x:.5,y:.5,size:.25,patch:{slope:0}};
  mask.data[4947]=255;
  assert.equal(coveredFeet(mask,state),false);
  mask.data[4953]=255;
  assert.equal(coveredFeet(mask,state),true);
});

test("two matching faults release contact, one or a stale answer cannot",async t=>{
  const flight={contact:"desk",touchTime:1,x:{p:.7},y:{p:.8},aspect:1.78,landed:true,
    lift(){this.landed=false;}};
  const senses=Object.assign(Object.create(Senses.prototype),{
    controller:new AbortController(),pending:new Set(),flight,current:new Uint8Array(57600),
    report(){},attention:{contextualize(){},consider(){return false;}},
  });
  t.mock.method(globalThis,"fetch",async()=>Response.json({
    review:{scene:"bedroom",focus:"book",action:"observe",fault:"floating"}
  }));
  const capture={kind:"desk",touch:1,x:.7,y:.8,reference:senses.current};
  const run=age=>senses.assess({}, {...capture,stamp:performance.now()/1000-age});
  await run(4);
  await run(.2);
  assert.ok(flight.landed);
  await run(.3);
  assert.equal(flight.landed,false);
  assert.ok(flight.blockUntil>performance.now()/1000);
});

test("scene context strengthens with agreement, decays and remains ephemeral",()=>{
  const a=new Attention(0);
  const saved=a.exportHistory();
  a.contextualize("bedroom","book",1);
  const first=a.bias("rest",1);
  a.contextualize("bedroom","window",4);
  assert.ok(a.bias("rest",4)>first);
  assert.ok(a.bias("play",4)<0);
  a.contextualize("outdoors","window",6);
  assert.ok(a.bias("explore",6)>0);
  assert.equal(a.bias("explore",14),0);
  assert.deepEqual(a.exportHistory(),saved);
  a.resetScene(15);
  assert.equal(a.setting,null);
});
