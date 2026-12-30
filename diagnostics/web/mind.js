import {PairTracker, PersonTracks} from "./tracks.js";
import {filterBody} from "./trajectory.js";
import {Crowd} from "./crowd.js";
import {Goals} from "./goals.js";
// The interpreter can bias one choice. Only current local observations can
// supply a target. Flight owns contact, steering and immediate collision reflexes.
const actions = new Set(["observe", "rest", "approach", "explore", "perch", "play", "retreat"]);
const favorites = {
  spin: "Barrel rolls", summon: "Company", chase: "Chasing", fly: "Exploring", auto: "Perching",
};
// The order is the version 1 wire format for voluntary control events.
const habits = ["spin", "summon", "chase", "fly", "auto"];
const requests = ["a spin", "a visit", "a chase", "free flight", "a landing"];
const historyLimit = 24;
const countLimit = 65535;
const unit = n => Math.max(0, Math.min(1, n));
const validUnit = n => Number.isFinite(n) && n >= 0 && n <= 1;
const zeroCounts = () => habits.map(() => 0);
const total = counts => counts.reduce((sum, n) => sum + n, 0);

// Which requests usually followed the most recent one? Small samples get a
// weaker vote. Retain only event codes and saturating counts between sessions.
function recall(recent, counts) {
  const last = recent.at(-1);
  const frequency = zeroCounts(), next = zeroCounts();
  for (let i = 0; i < recent.length; i++) {
    frequency[recent[i]]++;
    if (i && recent[i - 1] === last) next[recent[i]]++;
  }
  const all = total(counts), transitions = total(next);
  const affinities = counts.map((count, i) => .2 * count / (all + 4)
    + .3 * frequency[i] / (recent.length + 4) + .5 * next[i] / (transitions + 2));
  const likely = next.indexOf(Math.max(...next));
  let recollection = "No shared games yet.";
  if (next[likely] >= 2 && next[likely] > transitions / 2) {
    const subject = requests[likely];
    recollection = subject[0].toUpperCase() + subject.slice(1) + " often follows " + requests[last] + ".";
  } else if (recent.length) {
    recollection = "You last asked for " + requests[last] + ".";
  }
  return {affinities, recollection, frequency};
}

function vector(value, size, valid) {
  if (!Array.isArray(value) || value.length !== size || Object.keys(value).length !== size) return false;
  for (let i = 0; i < size; i++) {
    if (!Object.hasOwn(value, i) || !valid(value[i])) return false;
  }
  return true;
}

export class Attention {
  constructor(start, random = Math.random) {
    this.random = random;
    this.habits = {spin: .1, summon: .2, chase: .22, fly: .25, auto: .23};
    this.recent = [];
    this.counts = zeroCounts();
    this.recall = recall(this.recent, this.counts);
    this.trust = this.baselineTrust = .5;
    this.energy = .82;
    this.curiosity = .58;
    this.resetScene(start);
  }

  // Keep temperament across camera toggles, discard every transient target.
  resetScene(now, live=false) {
    this.live=live;
    this.last = this.restUntil = this.gazeUntil = this.cautionUntil = now;
    this.nextLook = now + 1.3;
    this.nextTrip = now + (live ? 20 + this.random()*13 : 7 + this.random()*4);
    this.nextGreeting = this.noticeAfter = now;
    this.investigateAfter=now+3;
    this.lastTarget=null;
    this.clearAfter=-Infinity;
    this.motionTrack=this.handTrack=null;
    this.palms=new PairTracker();
    this.handTracks=[];
    this.handsAt=-Infinity;
    this.peopleAt=now;
    this.headSamples=[];
    this.people=new PersonTracks();
    this.crowd=new Crowd();
    this.bodyTime=-Infinity;
    this.motionSerial=0;
    this.interests=new Map();
    this.experience=new Map();
    this.goals=new Goals(now);
    this.nextInquiry=now+3;
    this.inquiry=null;
    this.advice = this.spot = this.previousMove = null;
    this.absentSince = this.grounded = null;
    this.seen = false;
    this.setting=null;
    this.lastCue = null;
    this.repeats = 0;
    this.ownMove = -Infinity;
    this.express("Curious", "Looking around", "What’s nearby?");
  }

  // Only deliberate controls adjust persisted trust. Changes in response to
  // camera observations stay in the live session.
  exportMemory() {
    return {version: 1, trust: this.baselineTrust, ...this.habits};
  }

  importMemory(data) {
    const fields = ["trust", ...habits];
    if (!data || Array.isArray(data) || !Object.hasOwn(data, "version") || data.version !== 1 ||
        Object.keys(data).length !== fields.length + 1 ||
        !fields.every(k => Object.hasOwn(data, k) && validUnit(data[k]))) return false;
    this.trust = this.baselineTrust = data.trust;
    for (const k of habits) this.habits[k] = data[k];
    return true;
  }

  exportHistory() {
    return {version: 1, recent: [...this.recent], counts: [...this.counts], affinities: [...this.recall.affinities]};
  }

  importHistory(data) {
    if (!data || Array.isArray(data) || Object.keys(data).length !== 4 ||
        !["version", "recent", "counts", "affinities"].every(k => Object.hasOwn(data, k))) return false;
    const {version, recent, counts, affinities} = data;
    if (version !== 1 || !vector(counts, habits.length, n => Number.isInteger(n) && n >= 0 && n <= countLimit)
        || !vector(recent, Math.min(historyLimit, total(counts)), n => Number.isInteger(n) && n >= 0 && n < habits.length)
        || !vector(affinities, habits.length, validUnit)) return false;
    const derived = recall(recent, counts);
    if (counts.some((n, i) => n < derived.frequency[i] || affinities[i] !== derived.affinities[i])) return false;
    this.recent = [...recent];
    this.counts = [...counts];
    this.recall = derived;
    return true;
  }

  summary() {
    const {mood, focus, thought, energy, curiosity, trust} = this;
    const key = habits.reduce((a, b) => this.habits[a] > this.habits[b] ? a : b);
    return {mood, focus, thought, energy, curiosity, trust, favorite: favorites[key],
      recollection: this.recall.recollection};
  }

  express(mood, focus, thought) {
    this.mood = mood;
    this.focus = focus;
    this.thought = thought;
  }

  // Accumulate weak context only while the same scene is being observed.
  // These biases never create a target, enable a movement or enter storage.
  contextualize(scene, focus, now, cue) {
    const previous=this.setting;
    const repeated=previous?.scene===scene && now-previous.time<8;
    const activity=cue?.activity;
    const quietTask=repeated && previous.activity===activity &&
      ["reading","typing","resting"].includes(activity);
    const group=repeated && previous.people==="several" && cue?.people==="several";
    this.setting={scene,focus,activity,quietTask,people:cue?.people,group,
      time:now,strength:repeated ? 1 : .4};
  }

  bias(action, now) {
    const setting=this.setting;
    if (!setting || now<setting.time || now-setting.time>=8) return 0;
    const quiet = setting.quietTask ? .36 : setting.scene==="bedroom" ? .24 :
      ["book","screen"].includes(setting.focus) ? .14 : 0;
    const open = setting.scene==="outdoors" ? .12 : 0;
    const weight=setting.strength*Math.min(1,(8-now+setting.time)/3);
    if (setting.group && action==="approach") return -.3*weight;
    if (setting.group && action==="observe") return .22*weight;
    if (action==="rest") return weight*quiet;
    if (action==="play" || action==="explore") return weight*(open-quiet);
    return 0;
  }

  consider(subject, proposal, now) {
    if (!proposal || !actions.has(proposal) || !Number.isFinite(now) || now<this.last) return false;
    this.repeats = subject === this.lastCue ? this.repeats+1 : 0;
    this.lastCue = subject;
    // Familiar scenery gradually yields to internal needs. Renewed interest
    // still has a chance to draw attention back to an old favorite.
    const interest = (.35 + .65*this.curiosity) / (1+.65*this.repeats);
    if (this.repeats && this.random() > interest) return false;
    return this.suggest(proposal,now);
  }

  suggest(action, now) {
    if (!actions.has(action) || !Number.isFinite(now) || now < this.last) return false;
    this.advice = {action, time: now};
    return true;
  }

  remember(kind, now) {
    const code = habits.indexOf(kind);
    if (code < 0 || !Number.isFinite(now) || now < this.last) return false;
    this.counts[code] = Math.min(countLimit, this.counts[code] + 1);
    if (this.recent.length === historyLimit) this.recent.shift();
    this.recent.push(code);
    this.recall = recall(this.recent, this.counts);
    // Recency-weighted choices. An old favorite can gradually lose its appeal.
    for (const k of habits) this.habits[k] += .17 * (Number(k === kind) - this.habits[k]);
    this.trust += .055 * (1 - this.trust);
    this.baselineTrust += .055 * (1 - this.baselineTrust);
    this.energy = unit(this.energy - (kind === "spin" ? .12 : kind === "chase" ? .07 : 0));
    this.curiosity = unit(this.curiosity + (kind === "auto" ? -.16 : .09));
    this.restUntil = now;
    this.nextTrip = now + (this.live ? 40 : 5) + this.random() * 5;
    this.advice = null;
    return true;
  }

  look(flight, target, now) {
    flight.point(target.x, target.y, now,false);
    this.gazeUntil = flight.pointer?.until ?? now;
  }

  // Habituate to continuous activity in one place. Only the latest location
  // survives, and only while there is evidence for it.
  notice(spot, now) {
    if (!spot || !validUnit(spot.x) || !validUnit(spot.y) ||
        !Number.isFinite(spot.energy) || spot.energy < .04) {
      this.spot = null;
      return false;
    }
    const novel = !this.spot || Math.hypot(spot.x - this.spot.x, spot.y - this.spot.y) >= .14;
    this.spot = {x: spot.x, y: spot.y};
    if (!novel || now < this.noticeAfter) return false;
    this.noticeAfter = now + 1.8 + this.random() * 2;
    this.curiosity = unit(this.curiosity + .16 + .24 * unit(spot.energy));
    return true;
  }

  offer(id,p,kind,strength,t) {
    if (this.interests.get(id)?.t>=t) return;
    if (!p || p.x<.03 || p.x>.97 || p.y<.06 || p.y>.95) return;
    if (p.seen!=null && p.seen!==t) return;
    const old=this.interests.get(id);
    const d=old ? Math.hypot(p.x-old.x,p.y-old.y) : Infinity;
    const body=kind==="company" && p.w>0 && p.h>0;
    const same=(body || d<.22) && p.since===old?.trackStart && !!old;
    const alpha=p.label ? .78 : .48;
    const blend=(value,prior)=>same ? prior+alpha*(value-prior) : value;
    const z=Number.isFinite(p.z) && Number.isFinite(old?.z) && same && (!body || t-old.t<.25) ? .6*old.z+.4*p.z : p.z;
    // A frame-spanning box has a center determined by cropping. Its
    // reappearance is weak evidence of an object returning to this place.
    const localized=p.right-p.left<.85 && p.bottom-p.top<.85;
    const observed=same ? (old.observed ?? 0)+(t-old.t<=.35 ? t-old.t : 0) : 0;
    this.interests.set(id,{id,kind,t,strength,observed,trackStart:p.since,
      returned:localized ? p.returned : undefined,reliability:p.reliability,vx:p.vx,vy:p.vy,z,
      x:blend(p.x,old?.x),y:blend(p.y,old?.y),hits:same ? old.hits+1 : 1,
      ...(body ? {body:{w:p.w,h:p.h},camera:p.camera,
        reliability:p.reliability ?? 0,...(same ? filterBody(p,old) : {})} : {}),
      since:same ? old.since : t,motion:same ? Math.min(1,d*10+.55*old.motion) : 0});
  }

  observeHands(hands,sides,t,aspect) {
    if (t<=this.handsAt) return [];
    this.handsAt=t;
    const measurements=hands.map((points,i)=>{
      const p=points[9],q=points[0];
      return {x:p.x,y:p.y,right:sides[i],size:Math.max(.01,Math.hypot((p.x-q.x)*aspect,p.y-q.y))};
    });
    const next=this.palms.update(measurements,t,aspect);
    for (const old of this.handTracks) {
      if (!next.some(p=>p.id===old.id)) this.interests.delete("hand"+old.id);
    }
    this.handTracks=next;
    for (const p of next) this.offer("hand"+p.id,p,"hand",.82,t);
    return next;
  }

  observeBodies(boxes,t,camera) {
    if (t<=this.crowd.stamp) return;
    const tracks=this.crowd.update(boxes,t,camera);
    // A box that runs off the top can be just an arm entering the image.
    // Keep tracking it, but do not invent a head at a fraction of its height.
    const current=[];
    const faces=this.headSamples.findLast(sample=>sample.t<=t && t-sample.t<.35 &&
      sample.points.length)?.points ?? [];
    const inside=(q,p)=>Math.abs(q.x-p.x)<p.w/2 && q.y>=p.y-.18*p.h && q.y<p.y+.82*p.h;
    for (const p of tracks) {
      if (!p.clipped) {
        current.push(p);
        continue;
      }
      const matches=faces.filter(q=>inside(q,p));
      if (matches.length!==1 || tracks.some(other=>other!==p && inside(matches[0],other))) continue;
      const [face]=matches;
      const view={...p,x:face.x,y:face.y,reliability:0,vx:0,vy:0};
      current.push(view);
    }
    if (current.length) this.bodyTime=t;
    if (t-this.bodyTime<.85) this.publishPeople(current,t);
    for (const p of tracks) if (p.clipped) p.interest=this.interests.get(p.id);
  }

  missingPerson(id,t) {
    return this.people.missing(id,t) || this.crowd.missing(id,t);
  }

  observePeople(people,t,pose,aspect=1,camera) {
    if (t<=this.peopleAt) return;
    this.peopleAt=t;
    const points=people.map(p=>({
      owner:p.owner,start:p.since,x:(p.left+p.right)/2,y:(p.top+p.bottom)/2,
      size:(p.right-p.left)*aspect,
    }));
    if (pose?.owner!=null && !points.some(q=>q.owner===pose.owner)) {
      points.push({x:pose.face.x,y:pose.face.y,owner:pose.owner,start:pose.since});
    }
    this.headSamples.push({t,points:points.filter(q=>people.some(h=>h.owner===q.owner && h.detected))});
    this.headSamples=this.headSamples.filter(sample=>t-sample.t<.7);
    if (t-this.bodyTime<.85 && t-this.crowd.stamp<.35) {
      this.people.visible.clear();
      for (const q of points) {
        const matches=this.crowd.tracks.filter(p=>p.t===this.crowd.stamp && p.hits>=2 &&
          Math.abs(q.x-p.x)<p.w*.5 && Math.abs(q.y-p.y)<p.h*.25);
        if (matches.length===1) this.people.visible.set(q.owner,matches[0].id);
      }
      return;
    }
    // When body scans are available, a lone tiled face or pose estimate
    // can protect pixels but needs independent support for a social goal.
    const checking=this.crowd.observations.some(s=>s.t<=t && t-s.t<.35);
    const candidates=checking ? points.filter(q=>q.owner===pose?.owner &&
      people.some(h=>h.owner===q.owner && h.detected)) : points;
    this.publishPeople(this.people.update(candidates,t,aspect,camera),t);
  }

  publishPeople(current,t) {
    for (const id of this.interests.keys()) {
      if (id.startsWith("person")) this.interests.delete(id);
    }
    for (const p of current) {
      if (p.x<.03 || p.x>.97 || p.y<.06 || p.y>.95) continue;
      if (p.previous) this.interests.set(p.id,p.previous);
      this.offer(p.id,p,"company",.74,t);
      p.interest=this.interests.get(p.id);
    }
    const task=this.inquiry;
    if (task?.id.startsWith("person") && !task.suspended && !this.interests.has(task.id)) {
      task.suspended=true;
      task.target=task.hold=task.stableFrom=task.inspection=null;
    }
  }

  observeHand(point,t) {
    if (!point || t<=this.handTrack?.t) return;
    const old=this.handTrack;
    const same=old && t-old.t<.24 && Math.hypot(point.x-old.x,point.y-old.y)<.22;
    this.handTrack={...point,t,since:same ? old.since : t};
    this.offer("hand",this.handTrack,"hand",.82,t);
  }

  observeMotion(space,spot,t,aspect,body) {
    this.expire(t);
    const near=q=>Math.hypot((q.x-spot.x)*aspect,q.y-spot.y);
    // Corroborate existing evidence without refreshing its position or age.
    const hand=this.handTracks.reduce((a,b)=>!a || near(a)>near(b) ? b : a,this.handTrack);
    const entity=space.activity.find(q=>t>=q.seen && t-q.seen<.28 &&
      q.right-q.left<.65 && spot.x>=q.left-.035 && spot.x<=q.right+.035 &&
      spot.y>=q.top-.06 && spot.y<=q.bottom+.06);
    const owner=hand && t-hand.t<.16 && near(hand)<.2 ? (hand.id ? "hand"+hand.id : "hand") :
      entity ? "entity"+entity.id : body;
    if (owner && this.interests.has(owner)) {
      const p=this.interests.get(owner);
      p.motion=Math.max(p.motion,spot.energy);
      return;
    }
    const old=this.motionTrack;
    const same=old && t-old.t<.19 && near(old)<.17;
    const id=same ? old.id : "motion"+(++this.motionSerial);
    const since=same ? old.since : t;
    this.motionTrack={...spot,id,since,t};
    this.offer(id,this.motionTrack,"movement",.68+.22*spot.energy,t);
  }

  observeObjects(space,t) {
    this.expire(t);
    for (const p of space.activity) this.offer("entity"+p.id,p,p.label,.58+.32*p.confidence,t);
  }

  expire(t) {
    for (const [id,p] of this.interests) if (t-p.t>.75) this.interests.delete(id);
  }

  // Fuse corroborated local evidence, retaining only short-lived targets.
  // Geometry alone can invite inspection but never supplies a semantic label.
  observeScene(space,world,t,hands,spot,head) {
    this.expire(t);
    const offer=(id,p,kind,strength)=>this.offer(id,p,kind,strength,t);
    const focus=space.focus(t);
    for (const p of space.snapshot(t)) offer("object"+p.id,p,focus?.id===p.id ? focus.item : "object",.62);
    if (hands.length) this.observeHand(hands[0][9],t);
    if (head && head.owner==null && t-(this.interests.get("company")?.t ?? -Infinity)>.16) offer("company",{x:(head.left+head.right)/2,y:(head.top+head.bottom)/2},"company",.66);
    if (spot?.energy>.09) offer("motion",spot,"movement",.35+.35*spot.energy);
    const groups=new Map();
    for (const [x,y] of world?.points || []) {
      if (head && x>head.left && x<head.right && y>head.top && y<head.bottom) continue;
      const id="area"+Math.floor(4*x)+Math.floor(3*y);
      const g=groups.get(id) || {x:0,y:0,n:0};
      g.x+=x; g.y+=y; g.n++;
      groups.set(id,g);
    }
    for (const [id,g] of groups) if (g.n>=4)
      offer(id,{x:g.x/g.n,y:g.y/g.n},"detail",Math.min(.58,.33+g.n*.018));
  }

  explain(id) {
    return this.goals.explain(id);
  }

  decide(flight, now) {
    this.goals.begin();
    if (!Number.isFinite(now) || now < this.last) return;
    const dt = Math.min(1, now - this.last);
    const resting = this.restUntil > now && flight.landed;
    // Attention can run just before Flight.step expires the previous frame.
    const age = now - flight.sampleTime;
    const person = flight.live && !(age >= 0 && age <= .1) ? null : flight.pose;
    if (!flight.motionSpot) this.spot = null;
    // Pose and depth complete independently. Reuse each pose at most once.
    this.expire(now);
    if (person?.face && person.owner==null && flight.sampleTime>(this.interests.get("company")?.t ?? -Infinity)) {
      this.offer("company",person.face,"company",.74,flight.sampleTime);
    }
    const hand = person?.hands.find(p => p.y < person.face.y + .1);
    const close = Boolean(person && flight.closeWrist(now));
    const advice = this.advice;
    const hint = advice && now >= advice.time && now - advice.time < 2 ? advice.action : null;
    if (!hint) this.advice=null;
    this.last = now;
    this.energy = unit(this.energy + dt * (resting ? .065 : flight.landed ? .009 :
      flight.command ? -.042 : this.energy < .32 ? .006 : -.009));
    this.curiosity = unit(this.curiosity + dt * (resting ? -.035 : flight.command ? -.07 : .022));
    flight.drives={energy:this.energy,curiosity:this.curiosity,trust:this.trust,rest:Number(resting)};
    const landed = flight.landed && this.grounded === false;
    const lost = this.grounded && !flight.landed && !flight.selected && !flight.command && flight.mode === "auto";
    this.grounded = flight.landed;
    const wave = hand && now-flight.space.waveTime<.45;
    const returned = person && this.seen && this.absentSince !== null && now - this.absentSince > 1.2;
    if (person) {
      this.seen = true;
      this.absentSince = null;
    } else this.absentSince ??= now;

    if (flight.command || flight.space.cover || flight.mode!=="auto" || flight.pointer?.manual)
      this.goals.deferred=null;
    if (this.inquiry && (close || now<flight.alertUntil || flight.command || flight.space.cover)) {
      this.goals.trace?.("safety",this.inquiry.id,close ? "hand" :
        now<flight.alertUntil ? flight.alertCause : "occupied");
      const handAlert=close || (now<flight.alertUntil && flight.alertCause==="hand");
      if (!handAlert || !this.goals.yieldToHand(this,flight,now)) {
        this.goals.finish(this,flight,this.inquiry,now,close || now<flight.alertUntil ? "caution" : "occupied");
      }
      this.nextInquiry=now+(close ? .85 : 3);
    }
    if (close || (lost && !flight.pursuit) || now < flight.alertUntil) {
      this.goals.reason="caution";
      if (close) flight.command = null;
      // One approach is one interruption. The flight controller keeps
      // extending its collision block while the hand is actually nearby.
      const first=now>=(this.clearAfter ?? -Infinity);
      if (first && now>=this.cautionUntil) {
        this.trust *= close ? .81 : .95;
        this.curiosity *= .65;
        this.cautionUntil=now+(close ? .72 : 1.2+(1-this.trust));
      }
      this.clearAfter=now+.3;
      this.nextTrip = Math.max(this.nextTrip, now + (this.live ? 35 : 6));
      this.restUntil = now;
      this.spot = null;
      return this.express("Startled", close ? "Making space" : "Balancing", "Steady now.");
    }
    if (flight.space?.cover || flight.command) this.goals.reason="occupied";
    if (flight.space?.cover) return this.express("Curious", "Under cover", "Can you see me?");
    if (flight.command) {
      this.restUntil = now;
      if (this.ownMove !== flight.command.start) {
        this.express("Playful", "Playing", "Here I come!");
      }
      return;
    }
    if (flight.live && this.goals.update(this,flight,now,resting)) return;
    if (flight.selected?.wrist && flight.mode==="auto") {
      const target=flight.selected;
      if (!flight.landed) {
        this.restUntil=now;
        return this.express("Curious","Finding footing","A closer look.");
      }
      if (landed) {
        this.nextTrip=Math.max(this.nextTrip,now+12);
        return this.express("Content","Balancing","That feels steady.");
      }
    }
    if (now < this.cautionUntil) return this.express("Cautious", "Looking around", "Is it still moving?");
    if (landed) {
      this.nextTrip = Math.max(this.nextTrip, now + (this.live ? 23 : 4));
      this.express("Content", flight.live ? "Settling" : "On the island", "A good spot.");
    }
    if (flight.landed && person) this.trust += (1 - this.trust) * .009 * dt;
    if (flight.pointer?.until > now && flight.pointer.until !== this.gazeUntil) {
      this.restUntil = now;
      return this.express("Interested", "Following the pointer", "Where to?");
    }
    if ((wave || returned) && now >= this.nextGreeting) {
      this.restUntil = now;
      this.curiosity = unit(this.curiosity + .13);
      this.nextGreeting = now + 3;
      flight.happyUntil = now + .65 + this.trust;
      this.look(flight, hand || person.face, now);
      return this.express("Delighted", hand ? "Watching your hand" : "Watching you",
        hand ? "A wave!" : "You’re back!");
    }
    // A tracked displacement can reopen a travel decision before idle play
    // is due. The same track habituates, and new support takes precedence.
    const event=flight.space.event;
    if (flight.live && flight.mode==="auto" && event && !this.interests.has("object"+event.id) && now-event.time<1 &&
        now>=this.investigateAfter && now>flight.blockUntil && !flight.selected?.wrist &&
        !flight.supports.tracks.length && !hand && !resting) {
      const target=flight.space.active(now).find(p=>p.id===event.id);
      if (target) {
        const interest=.46*this.energy+.45*this.curiosity+
          (event.id===this.lastTarget ? -.34 : .15)+this.bias("explore",now);
        this.investigateAfter=now+9;
        this.lastTarget=event.id;
        this.look(flight,event,now);
        if (interest>.62 && this.energy>.34) {
          this.spot={x:event.x,y:event.y};
          this.nextTrip=now;
          return this.choose(flight,now,"explore",person?.face,null);
        }
        return this.express("Interested","Watching movement","Where is it going?");
      }
    }
    if (resting && this.live) return;
    const cue=flight.space.motionCue;
    if (cue && now-cue.time<.6 && now>=this.noticeAfter) {
      this.noticeAfter=now+3;
      this.look(flight,cue.point,now);
      return this.express("Interested","Tracking motion","Where is it going?");
    }
    if (this.notice(flight.motionSpot, now)) {
      this.restUntil = now;
      this.look(flight, this.spot, now);
      this.nextLook = now + .7;
      return this.express("Intrigued", "Watching movement", "What was that?");
    }
    if (resting) return;
    if (!hint && now < this.nextLook && now < this.nextTrip) return;
    this.advice=null;
    this.choose(flight, now, hint, person?.face, hand);
  }

  choose(flight, now, hint, face, hand) {
    const {energy, curiosity, trust, habits: h, spot} = this;
    const [roll, visit, chase, glide, settle] = this.recall.affinities;
    const support = !flight.live || flight.selected || (face && flight.perch) || flight.desk;
    const moving = flight.mode === "auto" && now >= this.nextTrip - 2 && now > flight.blockUntil;
    const canTravel = moving && energy > .22 && !hand;
    // Ineligible actions never get a score, regardless of model confidence.
    const choices = {observe: .32 + (hand ? .45 : 0)};
    if (flight.landed) choices.rest = .04 + .92 * (1 - energy) + .24 * h.auto + .36 * settle;
    else if (support && flight.mode === "auto" && now > flight.blockUntil) choices.perch = .64 + .2 * h.auto + .36 * settle;
    if (canTravel) {
      choices.explore = .29 + .55 * curiosity + .28 * h.fly + .25 * h.chase + .4 * (chase + glide) + (spot ? .12 : 0);
      if (energy > .46 && trust > .32) choices.play = .18 + .28 * energy + .92 * h.spin + .5 * roll;
      if (face && trust > .36) choices.approach = .24 + .55 * trust + .52 * h.summon + .5 * visit;
      if (spot || face) choices.retreat = .2 + .75 * (1 - trust);
    }
    let action, best = -Infinity;
    for (const [kind, base] of Object.entries(choices)) {
      // Only the proposed movement may start up to two seconds early.
      if (now < this.nextTrip && kind !== hint && ["play", "approach", "explore", "retreat"].includes(kind)) continue;
      const score = base + this.bias(kind,now) + (hint === kind ? .57 : 0) - (kind === this.previousMove ? .17 : 0)
        + this.random() * .15;
      if (score > best) [action, best] = [kind, score];
    }
    this.nextLook = now + (this.live ? 3.2 : 1.6) + this.random() * (4 - 2 * curiosity);
    if (now >= this.nextTrip) this.nextTrip = this.nextLook + (this.live ? 25 : 0);
    if (action === "rest") {
      this.restUntil = now + (this.live ? 9 : 1.8) + 5 * (1 - energy) + this.random() * 2;
      this.nextLook = this.restUntil;
      return this.express("Sleepy", "Resting", "Just a moment…");
    }
    if (action === "perch") return this.express("Attentive", "Finding a perch", "Room for both feet?");
    if (action === "observe") {
      const focus=flight.space.focus(now);
      this.look(flight, hand || focus || spot || face || {x: .14 + .72*this.random(), y: .14 + .46*this.random()}, now);
      this.curiosity *= .94;
      return this.express("Curious", hand ? "Watching your hand" : focus ? "Watching the "+focus.item : spot ? "Watching movement" :
        face ? "Watching you" : "Looking around", "Let’s see.");
    }
    this.ownMove = now;
    this.previousMove = action;
    this.nextTrip = now + (this.live ? 35 + this.random()*28 : 7 + this.random()*9) + (1 - energy) * 6;
    this.curiosity *= .48;
    if (action === "play") {
      this.energy = unit(energy - .11);
      flight.act("spin", now, {x: flight.x.p});
      return this.express("Playful", "Rolling", "Watch this!");
    }
    const away = action === "retreat";
    const approach = action === "approach";
    const anchor = away ? spot || face : face;
    const side = anchor ? (anchor.x < .5 ? 1 : -1) : (this.random() < .5 ? 1 : -1);
    let target = {x: .5 + side * (.17 + .09 * this.random()), y: .28 + .16 * this.random()};
    if (approach) target = {x: face.x + side * .18, y: face.y};
    else if (away) target = {x: .5 + side * .3, y: .25};
    else if (spot) target = {x: .15 + .7 * spot.x, y: .16 + .5 * spot.y};
    if (face && Math.hypot((target.x - face.x) * flight.aspect, target.y - face.y) < .23) {
      target.x = face.x + (face.x < .5 ? .25 : -.25);
    }
    this.look(flight, target, now);
    flight.act("chase", now, target);
    if (away) return this.express("Wary", "Making space", "A little farther away.");
    if (approach) return this.express("Friendly", "Coming closer", "Mind some company?");
    this.express("Curious", "Exploring", spot ? "A closer look." : "A little stretch.");
  }
}
