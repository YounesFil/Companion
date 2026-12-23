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
    this.interests=new Map();
    this.experience=new Map();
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
    flight.point(target.x, target.y, now);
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

  // Fuse corroborated local evidence, retaining only short-lived targets.
  // Geometry alone can invite inspection but never supplies a semantic label.
  observeScene(space,world,t,hands,spot,head) {
    const pool=this.interests;
    for (const [id,p] of pool) if (t-p.t>.75) pool.delete(id);
    const offer=(id,p,kind,strength)=>{
      if (!p || p.x<.03 || p.x>.97 || p.y<.06 || p.y>.95) return;
      const old=pool.get(id);
      const d=old ? Math.hypot(p.x-old.x,p.y-old.y) : Infinity;
      const same=d<.22;
      const alpha=same ? .48 : 1;
      pool.set(id,{id,kind,t,strength,x:same ? old.x+alpha*(p.x-old.x) : p.x,
        y:same ? old.y+alpha*(p.y-old.y) : p.y, hits:same ? old.hits+1 : 1,
        since:same ? old.since : t, motion:same ? Math.min(1,d*10+.55*old.motion) : 0});
    };
    const focus=space.focus(t);
    for (const p of space.snapshot(t)) offer("object"+p.id,p,focus?.id===p.id ? focus.item : "object",.62);
    if (hands.length) offer("hand",hands[0][9],"hand",.68);
    if (head) offer("company",{x:(head.left+head.right)/2,y:(head.top+head.bottom)/2},"company",.45);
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

  investigate(flight,t,resting) {
    const task=this.inquiry;
    const eligible=flight.mode==="auto" && flight.preference==="auto" && !resting &&
      !flight.command && !flight.space.cover && !flight.selected?.wrist &&
      t>flight.blockUntil && t>this.cautionUntil;
    if (task) {
      const p=this.interests.get(task.id);
      const current=p && t-p.t<.58 && p.since===task.since;
      const goal=current && flight.viewpoint(p,t,task.goal);
      const satisfied=task.arrived && t-task.arrived>task.dwell;
      if (!eligible || flight.pursuit!==task || !goal || t>task.until || satisfied) {
        if (this.experience.size>=24) this.experience.delete(this.experience.keys().next().value);
        this.experience.set(task.id,{t,reward:task.arrived ? 1 : 0});
        this.nextInquiry=t+2.5+3*(1-this.curiosity)+this.random()*2;
        if (task.arrived) this.curiosity*=.56;
        this.inquiry=flight.pursuit=null;
        if (task.moving) flight.hover={x:flight.x.p,y:flight.y.p};
        return false;
      }
      task.goal=goal;
      task.target=p;
      if (t-task.start>.46 && !task.moving) {
        task.moving=true;
        this.express("Curious","Investigating "+p.kind,"A closer look.");
      }
      if (task.moving && !task.arrived &&
          Math.hypot((flight.x.p-goal.x)*flight.aspect,flight.y.p-goal.y)<.055) {
        task.arrived=t;
        this.express("Interested","Studying "+p.kind,"What will it do?");
      }
      return true;
    }
    if (!eligible || t<this.nextInquiry || this.energy<.29 ||
        (flight.landed && t-flight.touchTime<2) || flight.pointer?.until>t) return false;
    let choice, best=.83+.3*(1-this.energy)+.25*Number(flight.landed);
    for (const p of this.interests.values()) {
      if (t-p.t>.35 || p.hits<3 || t-p.since<.32) continue;
      const goal=flight.viewpoint(p,t);
      if (!goal) continue;
      const cost=Math.hypot((flight.x.p-goal.x)*flight.aspect,flight.y.p-goal.y);
      if (cost<.13 || cost>1.1) continue;
      const memory=this.experience.get(p.id);
      const familiarity=memory ? Math.exp(-(t-memory.t)/17) : 0;
      const social=p.kind==="company" || p.kind==="hand";
      const affinity=social ? this.trust+this.habits.summon : this.habits.chase+this.habits.fly;
      const score=p.strength+.43*p.motion+.63*this.curiosity+.32*affinity-
        .34*cost-familiarity*(memory?.reward ? .7 : 1)+.08*this.random();
      if (score>best) {best=score;choice={p,goal};}
    }
    this.nextInquiry=t+.55;
    if (!choice) return false;
    const {p,goal}=choice;
    flight.pursuit=this.inquiry={id:p.id,since:p.since,start:t,target:p,goal,until:t+4.8,
      range:1+.14*this.random(),dwell:.7+this.curiosity*1.4};
    this.express("Interested","Watching "+p.kind,"Something caught my eye.");
    return true;
  }

  decide(flight, now) {
    if (!Number.isFinite(now) || now < this.last) return;
    const dt = Math.min(1, now - this.last);
    const resting = this.restUntil > now && flight.landed;
    // Attention can run just before Flight.step expires the previous frame.
    const age = now - flight.sampleTime;
    const person = flight.live && !(age >= 0 && age <= .1) ? null : flight.pose;
    if (!flight.motionSpot) this.spot = null;
    const hand = person?.hands.find(p => p.y < person.face.y + .1);
    const close = person?.hands.some(p => !flight.supportingWrist(p,now) && !flight.space.separated(p,now) &&
      Math.hypot((p.x-flight.x.p)*flight.aspect, p.y-flight.y.p+flight.scale*.4) < .17
    );
    const advice = this.advice;
    const hint = advice && now >= advice.time && now - advice.time < 2 ? advice.action : null;
    this.advice = null;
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

    if (this.inquiry && (close || now<flight.alertUntil || flight.command || flight.space.cover)) {
      this.inquiry=flight.pursuit=null;
      this.nextInquiry=now+3;
    }
    if (close || (lost && !flight.pursuit) || now < flight.alertUntil) {
      if (close) flight.command = null;
      if (now >= this.cautionUntil) {
        this.trust *= close ? .81 : .95;
        this.curiosity *= .65;
      }
      this.cautionUntil = now + 1.2 + (1 - this.trust);
      this.nextTrip = Math.max(this.nextTrip, now + (this.live ? 35 : 6));
      this.restUntil = now;
      this.spot = null;
      return this.express("Startled", close ? "Making space" : "Balancing", "Steady now.");
    }
    if (flight.space?.cover) return this.express("Curious", "Under cover", "Can you see me?");
    if (flight.command) {
      this.restUntil = now;
      if (this.ownMove !== flight.command.start) {
        this.express("Playful", "Playing", "Here I come!");
      }
      return;
    }
    if (flight.live && this.investigate(flight,now,resting)) return;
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
    if (flight.live && flight.mode==="auto" && event && now-event.time<1 &&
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
