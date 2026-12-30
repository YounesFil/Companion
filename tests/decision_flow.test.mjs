import test from "node:test";
import assert from "node:assert/strict";
import {Attention} from "../diagnostics/web/mind.js";
import {Flight} from "../diagnostics/web/flight.js";
import {SensorHistory,Senses} from "../diagnostics/web/senses.js";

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

test("a review rotates through the entire menu without changing local selection",()=>{
  const {mind,flight,goals}=scene();
  for (const t of [3,3.3,3.6]) {
    for (let i=0;i<9;i++) mind.offer("item"+i,{x:.25+i*.02,y:.4},"book",1,t);
  }
  mind.inquiry={id:"item0"};
  const options=goals.alternatives(mind,flight,3.6);
  assert.equal(options.length,6);
  assert.ok(!options.some(o=>o.id==="item0"));
  mind.inquiry=null;
  const before=goals.select(mind,flight,3.61,false);
  mind.inquiry={id:"item0"};
  goals.request(mind,3.6,options);
  const next=goals.alternatives(mind,flight,3.61);
  assert.equal(new Set([...options,...next].map(o=>o.id)).size,8);
  mind.inquiry=null;
  const choice=goals.select(mind,flight,3.61,false);
  assert.ok(choice?.p);
  assert.equal(choice.p.id,before.p.id);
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
    mind.offer("wall",{x:.22,y:.62},"cup",1,t-.1);
  }
  mind.offer("wall",{x:.22,y:.62},"cup",1,3.4);
  const menu=goals.options(mind,3.4,"wall");
  goals.request(mind,3.4,menu);
  goals.update(mind,flight,3.41,false);
  assert.equal(mind.inquiry.id,"wall");
  return {...s,menu};
}

test("the visual answer wins before launch without penalizing an unvisited point",()=>{
  const {goals,mind,flight,menu}=pendingFlight();
  mind.offer("wall",{x:.22,y:.62},"cup",1,3.55);
  mind.offer("book",{x:.42,y:.38},"book",1,3.55);
  goals.update(mind,flight,3.56,false);
  assert.ok(!mind.inquiry.moving);
  goals.propose("inspect 1",menu,3.4,3.57);
  goals.question=null;
  goals.update(mind,flight,3.58,false);
  assert.equal(mind.inquiry.id,"book");
  assert.ok(mind.inquiry.planned);
  assert.ok(!mind.experience.has("wall"));
});

test("abstention releases local travel and a later plan cannot reroute it",()=>{
  const {goals,mind,flight,menu}=pendingFlight();
  goals.propose("abstain",menu,3.4,3.7);
  goals.question=null;
  mind.offer("wall",{x:.22,y:.62},"cup",1,3.8);
  goals.update(mind,flight,3.81,false);
  assert.ok(mind.inquiry.moving);
  goals.propose("inspect 1",menu,3.4,3.82);
  goals.update(mind,flight,3.84,false);
  assert.equal(mind.inquiry.id,"wall");
  assert.equal(goals.proposal.id,"book");
});

test("a slow visual review cannot hold a visible person on the ground",()=>{
  const {goals,mind,flight,events}=scene();
  const body={x:.42,y:.38,w:.12,h:.45,since:3,vx:0,vy:0,reliability:1};
  const observe=t=>mind.offer("personB1",{...body,t},"company",.74,t);
  for (const t of [3,3.2,3.4]) observe(t);
  const menu=goals.options(mind,3.4);
  assert.equal(menu[0].row[0],"person");
  goals.request(mind,3.4,menu);
  goals.update(mind,flight,3.41,false);
  observe(3.8);
  goals.update(mind,flight,3.81,false);
  assert.ok(mind.inquiry.moving);
  goals.propose("inspect 1",menu,3.4,3.85);
  goals.update(mind,flight,3.86,false);
  assert.equal(goals.proposal,null);
  assert.equal(events.filter(row=>row[0]==="launch").length,1);
});

test("local and visual selection share completion until movement or replacement",()=>{
  const {mind,flight,goals}=scene();
  for (const t of [3,3.2,3.4]) mind.offer("book",{x:.42,y:.38},"book",1,t);
  const p=mind.interests.get("book");
  goals.remember(mind,p.id,3.4,"satisfied",true);
  assert.equal(goals.evaluate(mind,flight,p,3.41).reason,"satisfied");
  assert.equal(goals.options(mind,3.41).length,0);
  p.x=.8;
  assert.equal(goals.options(mind,3.41).length,1);
  p.x=.42;
  p.since=3.4;
  assert.equal(goals.options(mind,3.41).length,1);
});

test("one visit changes the next review pool independently of object count",()=>{
  const {goals,mind,flight}=scene();
  for (const t of [3,3.2,3.4]) {
    for (let i=0;i<8;i++) mind.offer("car"+i,{x:.25+.01*i,y:.4},"car",.95,t);
    mind.offer("person1",{x:.42,y:.38},"company",.74,t);
  }
  const task={target:mind.interests.get("car0"),moving:true,suspended:true};
  mind.inquiry=task;
  goals.budget.sample(mind,3.2);
  goals.budget.sample(mind,3.3);
  assert.equal(goals.options(mind,3.4).length,6);
  task.suspended=false;
  goals.budget.sample(mind,3.4);
  mind.inquiry=null;
  assert.deepEqual(goals.alternatives(mind,flight,3.41).map(o=>o.id),["person1"]);
  assert.equal(goals.select(mind,flight,3.41,false).p.id,"person1");
  mind.interests.delete("person1");
  assert.equal(goals.alternatives(mind,flight,3.42).length,6);
  mind.resetScene(4,true);
  assert.equal(mind.goals.budget.balance,0);
});

test("unattributed motion directs a short glance without starting a flight",()=>{
  const {goals,mind,flight}=scene();
  for (const t of [3,3.2,3.4]) mind.offer("motion1",{x:.42,y:.38},"movement",1,t);
  assert.equal(goals.options(mind,3.41).length,0);
  goals.update(mind,flight,3.41,false);
  assert.equal(mind.inquiry,null);
  assert.ok(flight.pointer.directed);
  assert.equal(flight.pointer.until,3.75);
});

test("confirmation during gaze preserves its start time and launches once",()=>{
  const {goals,mind,flight,events}=scene();
  for (const t of [3,3.2,3.4]) mind.offer("book",{x:.42,y:.38},"book",1,t);
  const menu=goals.options(mind,3.4);
  goals.request(mind,3.4,menu);
  goals.update(mind,flight,3.41,false);
  const before=mind.inquiry;
  goals.propose("inspect 1",menu,3.4,3.5);
  goals.update(mind,flight,3.55,false);
  assert.equal(mind.inquiry,before);
  assert.ok(before.planned);
  mind.offer("book",{x:.42,y:.38},"book",1,3.8);
  goals.update(mind,flight,3.81,false);
  assert.equal(events.filter(row=>row[0]==="launch").length,1);
});

test("brief arrival does not reward a loss or penalize curiosity",()=>{
  const {mind,flight,goals}=scene();
  const p={id:"person1",since:2,x:.4,y:.5};
  mind.interests.set(p.id,p);
  const previous=mind.curiosity;
  goals.finish(mind,flight,{...p,moving:true,arrived:3.7},3.8,"lost");
  assert.equal(mind.experience.get(p.id).reward,0);
  assert.equal(mind.curiosity,previous);
});

test("a late arrival gets one observation window and cannot count a timing gap",()=>{
  const {mind,flight,goals}=scene();
  const goal={x:flight.x.p,y:flight.y.p,z:flight.z.p};
  flight.viewpoint=()=>goal;
  mind.offer("book",goal,"book",1,1);
  const p=mind.interests.get("book");
  goals.startInquiry(mind,flight,1,{p,goal,planned:true});
  const task=flight.pursuit;
  task.moving=true;
  const update=t=>{
    p.t=t;
    goals.update(mind,flight,t,false);
  };
  update(6.78);
  update(6.9);
  assert.ok(task.arrived);
  const deadline=task.until;
  assert.ok(deadline>7);
  update(7.45);
  assert.ok(!task.studied);
  for(const t of [7.56,7.67,7.78,7.89,8]) update(t);
  assert.ok(task.studied);
  assert.equal(task.until,deadline);
});

test("following updates the offset only for the original visible track",()=>{
  const {mind,flight,goals}=scene();
  const target={id:"personB1",body:{},since:1,x:.5,y:.3,t:2};
  const task={...target,moving:true,goal:{x:.2,y:.4},anchor:{x:.4,y:.3}};
  mind.inquiry=flight.pursuit=task;
  mind.interests.set(target.id,target);
  flight.estimate=p=>({x:p.x,y:p.y});
  goals.follow(mind,flight,2);
  assert.ok(Math.abs(task.goal.x-.3)<1e-8);
  target.x=.8;
  goals.follow(mind,flight,2.3);
  target.since=target.t=2.31;
  goals.follow(mind,flight,2.32);
  assert.ok(Math.abs(task.goal.x-.3)<1e-8);
});

test("one detector pixel distinguishes clipped arms from an interior body",async t=>{
  const {mind,flight}=scene();
  const senses=Object.assign(Object.create(Senses.prototype),{
    attention:mind,flight,controller:new AbortController(),pending:new Set(),
    samples:new SensorHistory(),cameraHistory:[],aspect:1,objects:true,report(){},
  });
  const person={left:.2,right:.6,top:.004,bottom:.6,confidence:.9};
  t.mock.method(globalThis,"fetch",async()=>Response.json({people:[person],objects:[]}));
  const stamp=performance.now()/1000;
  for (const [i,height] of [198,198,352].entries()) {
    await senses.run("objects",{width:352,height,data:new Uint8Array()},stamp-.1+.04*i);
    assert.ok(senses.objects);
    assert.equal(mind.interests.size,i===2 ? 1 : 0);
  }
});
