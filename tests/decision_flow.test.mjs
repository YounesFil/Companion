import test from "node:test";
import assert from "node:assert/strict";
import {Attention} from "../diagnostics/web/mind.js";
import {Flight} from "../diagnostics/web/flight.js";
import {Senses} from "../diagnostics/web/senses.js";

function scene() {
  const mind=new Attention(0,()=>.5);
  mind.resetScene(0,true);
  const flight=new Flight(true);
  const events=[];
  mind.goals.trace=(...row)=>events.push(row);
  return {mind,flight,goals:mind.goals,events};
}

test("a delayed choice survives the face detector dropping a visible profile",()=>{
  const {mind,flight,goals,events}=scene();
  const head={owner:1,since:1,left:.2,right:.4,top:.2,bottom:.4};
  const pose={face:{x:.31,y:.32},span:.3,hands:[],owner:1,since:1};
  for (const t of [1,1.1,1.2]) mind.observePeople([head],t,pose);
  const options=goals.alternatives(mind,flight,1.2);
  goals.request(mind,1.2,options);
  goals.pauseUntil=1.7;
  assert.ok(goals.propose("inspect 1",options,1.2,1.4));
  mind.observePeople([],1.4,pose);
  assert.ok(goals.resolve(mind,flight,1.4).watching);
  mind.observePeople([],1.65,pose);
  mind.observePeople([],1.5,null);
  assert.equal(mind.interests.size,1);
  assert.equal(mind.interests.get("person1").since,1);
  assert.equal(goals.update(mind,flight,1.71,false),true);
  assert.equal(flight.pursuit.id,"person1");
  assert.ok(flight.pursuit.planned);
  assert.deepEqual(events.map(e=>e[0]),["submitted","inspect","planned"]);
  mind.observePeople([],1.8,{...pose,owner:2,since:1.8});
  goals.update(mind,flight,1.81,false);
  assert.equal(flight.pursuit,null);
  assert.equal(mind.experience.get("person1").reason,"lost");
});

test("a mask can explain motion but cannot refresh its owner's timestamp",()=>{
  const {mind,flight}=scene();
  mind.observePeople([],1,{owner:7,since:1,face:{x:.4,y:.3}});
  mind.observeMotion(flight.space,{x:.41,y:.6,energy:.8},1.1,1,"person7");
  assert.equal(mind.interests.size,1);
  const track=mind.interests.get("person7");
  assert.equal(track.motion,.8);
  assert.equal(track.t,1);
  assert.equal(track.hits,1);
});

test("a question cannot reserve unrelated goals or starve later observations",()=>{
  const {mind,flight,goals}=scene();
  for (const t of [3,3.3,3.6]) {
    for (let i=0;i<9;i++) mind.offer("item"+i,{x:.25+i*.02,y:.4},"book",1,t);
  }
  mind.inquiry={id:"item0"};
  const options=goals.alternatives(mind,flight,3.6);
  assert.equal(options.length,6);
  assert.ok(!options.some(o=>o.id==="item0"));
  goals.request(mind,3.6,options);
  const next=goals.alternatives(mind,flight,3.61);
  assert.equal(new Set([...options,...next].map(o=>o.id)).size,8);
  mind.inquiry=null;
  const choice=goals.select(mind,flight,3.61,false);
  assert.ok(choice?.p);
  assert.ok(!options.some(o=>o.id===choice.p.id));
});

test("temporary visual service failure clears the reservation and allows recovery",async t=>{
  const {mind,flight}=scene();
  const senses=Object.assign(Object.create(Senses.prototype),{
    attention:mind,flight,controller:new AbortController(),pending:new Set(),report(){},
  });
  let calls=0;
  t.mock.method(globalThis,"fetch",async()=>++calls===1 ?
    new Response("",{status:503}) : Response.json({review:null,engine:"2B"}));
  const capture={stamp:performance.now()/1000,options:[{id:"x",since:0,row:["book"]}]};
  await senses.assess({},capture);
  assert.ok(senses.fallback);
  assert.equal(mind.goals.question,null);
  assert.equal(senses.pending.size,0);
  await senses.assess({},capture);
  assert.equal(senses.fallback,false);
  assert.equal(mind.goals.question,null);
});

function pendingFlight() {
  const s=scene();
  const {goals,mind,flight}=s;
  for (const t of [3,3.2,3.4]) {
    mind.offer("book",{x:.42,y:.38},"book",1,t);
    mind.offer("wall",{x:.22,y:.62},"detail",1,t);
  }
  const menu=goals.options(mind,3.4);
  goals.request(mind,3.4,menu);
  goals.update(mind,flight,3.41,false);
  assert.equal(mind.inquiry.id,"wall");
  return {...s,menu};
}

test("the visual answer wins before launch without penalizing an unvisited point",()=>{
  const {goals,mind,flight,menu}=pendingFlight();
  mind.offer("wall",{x:.22,y:.62},"detail",1,3.8);
  mind.offer("book",{x:.42,y:.38},"book",1,3.8);
  goals.update(mind,flight,3.81,false);
  assert.ok(!mind.inquiry.moving);
  goals.propose("inspect 1",menu,3.4,3.82);
  goals.question=null;
  goals.update(mind,flight,3.83,false);
  assert.equal(mind.inquiry.id,"book");
  assert.ok(mind.inquiry.planned);
  assert.ok(!mind.experience.has("wall"));
});

test("abstention releases local travel and a later plan cannot reroute it",()=>{
  const {goals,mind,flight,menu}=pendingFlight();
  goals.propose("abstain",menu,3.4,3.7);
  goals.question=null;
  mind.offer("wall",{x:.22,y:.62},"detail",1,3.8);
  goals.update(mind,flight,3.81,false);
  assert.ok(mind.inquiry.moving);
  goals.propose("inspect 1",menu,3.4,3.82);
  goals.update(mind,flight,3.84,false);
  assert.equal(mind.inquiry.id,"wall");
  assert.equal(goals.proposal.id,"book");
});
