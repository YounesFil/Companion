import test from "node:test";
import assert from "node:assert/strict";
import {matte} from "../diagnostics/web/room.js";
import {predictHand} from "../diagnostics/web/hands.js";

const aspect = 16/9;
const state = {x:.51, y:.60, z:1, size:.25, patch:null, landed:false};
const at = (mask,x,y) => mask?.data[Math.floor(y*mask.height)*mask.width + Math.floor(x*mask.width)] ?? 0;
const field = (value) => ({width:160,height:90,data:new Uint8Array(160*90).fill(value)});
const scene = () => {
  const thumbnail = new Uint8Array(160*90*4);
  return {aspect,state,span:.42,thumbnail,time:1.08,
    depth:{...field(74),reference:thumbnail.slice(),stamp:1}};
};

function palm(x=.52) {
  const points = [{x,y:.68}];
  for (let f=0;f<5;f++) {
    for (let j=0;j<4;j++) points.push({x:x+(f-2)*.044,y:.53-.062*j});
  }
  return points;
}

test("an unperched flight can cross behind an object then fly in front",()=>{
  const args=scene();
  args.depth.data[45*160+80]=235;
  assert.equal(at(matte(args),.501,.501),255);
  assert.equal(matte({...args,state:{...state,z:.50}}),null);
  assert.equal(matte({...args,time:1.47}),null);
  // The red channel changes while the green channel remains constant.
  args.thumbnail[4*(45*160+80)]=160;
  assert.equal(matte(args),null);
});

test("the head mask follows the segmented contour but excludes the torso",()=>{
  const args={state,aspect,span:.42,face:{x:.50,y:.36},person:field(255)};
  for(let y=0;y<90;y++) args.person.data.fill(0,y*160,y*160+74);
  const mask=matte(args);
  assert.equal(at(mask,.5,.36),255);
  assert.equal(at(mask,.45,.36),0);
  assert.equal(at(mask,.50,.75),0);
  assert.equal(matte({...args,state:{...state,z:.65}}),null);
  assert.equal(matte({...args,person:null}),null);
});

test("the same palm passes behind or ahead according to registered depth",()=>{
  const args={...scene(),hands:[palm()]};
  assert.equal(matte(args),null);
  // The measured palm is now nearer. The inferred fingers cover the
  // part extending beyond the lower-resolution palm observation.
  for (let y=46;y<62;y++) args.depth.data.fill(225,160*y+68,160*y+101);
  assert.equal(at(matte(args),.52,.41),255);
  args.depth.data.fill(74);
  // Current motion contradicts old depth. A near hand gets a new silhouette.
  args.thumbnail.fill(145);
  const mask=matte(args);
  assert.equal(at(mask,.52,.46),255);
  assert.equal(at(mask,.542,.46),0);
  assert.equal(matte({...args,handStamp:.90}),null);
});

test("motion compensation follows the right palm even when hand order swaps",()=>{
  const current=palm(.52), old=palm(.48);
  const predicted=predictHand(current,[palm(.83),old],aspect,.05,.025);
  assert.ok(Math.abs(predicted[9].x-.54)<1e-6);
  assert.equal(predictHand(current,[palm(.56),old],aspect,.05,.025),current);
  assert.equal(predictHand(current,[old],aspect,.20,.025),current);
  const mask=matte({state,aspect,span:.42,hands:[current],previousHands:[old],
    handStamp:1,previousHandStamp:.95,time:1.025});
  assert.equal(at(mask,.54,.41),255);
  assert.equal(at(mask,.52,.41),0);
});
