import test from "node:test";
import assert from "node:assert/strict";
import {promptFor} from "../diagnostics/web/senses.js";
import {Space} from "../diagnostics/web/space.js";

test("prompt priority and expiry respect current tracks",()=>{
  const space=new Space();
  const box={left:.2,right:.4,top:.3,bottom:.8};
  space.protect(box,0);
  assert.match(promptFor(space,[],0),/^head,/);
  assert.equal(promptFor(space,[],.3),"");
  space.update([box],.4,1);
  space.update([box],.6,1);
  assert.match(promptFor(space,[],.6),/^object,/);
  const hand=Array.from({length:21},()=>({x:.02,y:.98}));
  assert.equal(promptFor(space,[hand],.6),"hand,0.0000,0.9400,0.0450,1.0000");
  assert.equal(promptFor(space,[],1.3),"");
});
