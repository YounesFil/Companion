// Evaluate persistent inspection goals independently of rendering. A pending
// interest can survive a pause, but only a current observation permits flight.
const distance=(f,p)=>Math.hypot((f.x.p-p.x)*f.aspect,f.y.p-p.y);
// A person box may show a back or a profile. Only face tracks require a face.
const subject=p=>p.body ? "person" : p.kind;

// Count observed time, never the time a track spent missing. A recent
// attempt returns the subject to the back of the queue.
function waitingTime(m,p) {
  const prior=m.experience.get(p.id);
  const start=prior?.since===p.since ? prior.t : p.since;
  return Math.max(0,Math.min(p.observed ?? p.t-p.since,p.t-start));
}

// A moving subject may leave the frame before an approach can finish.
// Compare the available observation window with the damped flight response
// and the time needed to observe. Do not steer toward a long extrapolation.
export function canInspect(p,cost) {
  if (cost<.13 || cost>1.1 || p.kind==="movement") return false;
  if (!p.body || !p.reliability) return true;
  const rate=Math.min(10,2.25/cost);
  const horizon=(p.motion>.35 ? .22 : .36)+3/rate+.5;
  const x=p.x+p.vx*p.reliability*horizon;
  const y=p.y+p.vy*p.reliability*horizon;
  return x>=0 && x<=1 && y>=0 && y<=1;
}

function attend(m,f,p,t) {
  m.look(f,p.body ? f.estimate(p,t) : p,t);
  f.pointer.directed=true;
  f.pointer.until=Math.min(f.pointer.until,p.t+.35);
}

function resolved(m,p,aspect) {
  const prior=m.experience.get(p.id);
  if (!prior?.point || prior.since!==p.since || prior.reason!=="satisfied") return false;
  return Math.hypot((p.x-prior.point.x)*aspect,p.y-prior.point.y)<=.16;
}

const social=p=>p.kind==="company" || p.kind==="hand";

// Share inspection time across motivations, independently of how many boxes
// each detector emits. Only charge time spent actively following a subject.
// Limit outstanding service to one trip so a long empty scene creates no debt.
class AttentionBudget {
  balance=0;

  sample(m,t) {
    const trip=m.inquiry;
    const dt=t-(this.last ?? t);
    this.last=t;
    if (!trip?.moving || trip.suspended || !trip.target || dt<=0 || dt>.35) return;
    const weight=social(trip.target) ? 1/(1+m.trust+m.habits.summon) :
      -1/(1+m.curiosity+m.habits.fly+m.habits.chase);
    this.balance=Math.max(-6,Math.min(6,this.balance+dt*weight));
  }

  due(p) {
    return this.balance===0 || social(p)===(this.balance<0);
  }
}

const manual=(f,t)=>f.pointer?.manual && f.pointer.until>t;

// Preserve only current numeric observations while the three frames are
// buffered. A reappearing track must never inherit another subject's crop.
export function snapshotTargets(m,t,flight) {
  const result=new Map();
  for (const p of m.interests.values()) {
    if (t-p.t>.35) continue;
    const view=p.body && flight ? flight.estimate(p,t) : p;
    result.set(p.id,{since:p.since,x:view.x,y:view.y,z:p.z,t:p.t,vx:p.vx,vy:p.vy,
      reliability:p.reliability,source:p.body ? p : undefined});
  }
  return result;
}

export function candidateViews(options,frames,f,t) {
  const percent=v=>Math.round(Math.max(0,Math.min(1,v))*100);
  const units=v=>Math.min(1000,Math.round(v*100));
  return options.map(({id,since})=>{
    const history=frames.slice(0,2).flatMap(frame=>{
      const prior=frame.targets.get(id);
      return prior?.since===since ? [percent(prior.x),percent(prior.y)] : [-1,-1];
    });
    const p=frames[2].targets.get(id);
    const q=f.viewpoint(p.source ?? p,t);
    const travel=q && distance(f,q);
    const allowed=q && canInspect(p.source ?? p,travel);
    const separation=allowed ? Math.hypot((q.x-p.x)*f.aspect,q.y-p.y) : null;
    return [...history,units(distance(f,p)),allowed ? units(separation) : -1];
  });
}

export class Goals {
  constructor(start) {
    this.start=start;
    this.budget=new AttentionBudget();
    this.pending=null;
    this.reasons=new Map();
    this.pauseUntil=start;
    this.reason="startup";
    this.switchAfter=start;
    this.reviewed=new Map();
  }

  begin() {
    this.reasons.clear();
    this.reason="interrupted";
  }

  explain(id) {
    return this.reasons.get(id) || {reason:this.reason};
  }

  constraint(m,f,t,resting) {
    if (f.mode!=="auto" || f.preference!=="auto" || manual(f,t)) return "manual";
    if (f.command || f.space.cover || f.selected?.wrist) return "occupied";
    if (t<=f.blockUntil || t<=m.cautionUntil || t<f.alertUntil) return "caution";
    if (resting) return "rest";
    if (m.energy<.29) return "energy";
    return null;
  }

  evaluate(m,f,p,t) {
    if (t-p.t>.35) return {reason:"stale"};
    if (p.kind==="company" && f.contact==="shoulder" && p.motion<.08)
      return {reason:"nearby"};
    if (resolved(m,p,f.aspect)) return {reason:"satisfied"};
    const memory=m.experience.get(p.id);
    const age=t-p.returned;
    const moved=memory?.point && Math.hypot((p.x-memory.point.x)*f.aspect,p.y-memory.point.y)>.16;
    const returning=age>=0 && age<2 && p.t>p.returned &&
      ((!memory && p.motion>.18) || moved || (!memory?.reward && memory?.reason==="lost"));
    const confirmed=returning && p.hits>=2 && p.t-p.since>=.14;
    if (!confirmed && (p.hits<3 || t-p.since<.30)) return {reason:"evidence"};
    const goal=f.viewpoint(p,t);
    if (!goal) return {reason:"blocked"};
    const cost=distance(f,goal);
    const interpersonal=social(p);
    const affinity=interpersonal ? m.trust+m.habits.summon : m.habits.chase+m.habits.fly;
    // A lost view leaves an unresolved interest. Renew it after fresh
    // confirmation without penalizing it like a completed inspection.
    const interrupted=memory?.reason==="lost" && !memory.reward;
    const familiarity=memory ? Math.exp(-(t-memory.t)/(interrupted ? 2 : 17))*
      (moved ? .1 : interrupted ? .25 : memory.reward ? .7 : 1) : 0;
    const cue=m.advice?.action;
    const encouraged=(cue==="explore" && !interpersonal) || (cue==="approach" && interpersonal);
    const continuity=this.pending?.id===p.id && this.pending.since===p.since;
    // Sustained, unexamined evidence accumulates value while the glider
    // rests. Familiar targets regain value only after a change of context.
    const observed=Math.min(1,(p.t-p.since)/4);
    const unanswered=memory && !moved ? 0 : observed;
    const motives={
      attention:unanswered*m.curiosity*(interpersonal ? .55 : .24),
      curiosity:m.curiosity*(.48+.32*p.motion),
      affinity:.32*affinity,
      movement:.32*p.motion,
      recovery:confirmed ? (.28+.3*Number(interrupted))*(1-age/2) : 0,
      commitment:continuity ? .14 : 0,
      context:(encouraged ? .22 : 0)+m.bias(interpersonal ? "approach" : "explore",t),
      effort:-.34*cost-.3*(1-m.energy),
      familiarity:-familiarity,
    };
    const utility=p.strength+Object.values(motives).reduce((sum,n)=>sum+n,0);
    return {reason:"outscored",utility,motives,goal,cost};
  }

  // A request-local index prevents the model from inventing a track or
  // issuing a command. Keep the identity and generation in this scene only.
  options(m,t,exclude,aspect=1) {
    const percent=x=>Math.round(Math.min(1,Math.max(0,x))*100);
    let tracks=[...m.interests.values()].filter(p=>p.id!==exclude &&
      t-p.t<=.35 && p.hits>=3 && p.kind!=="detail" && p.kind!=="movement" && !resolved(m,p,aspect));
    const due=tracks.filter(p=>this.budget.due(p));
    if (due.length) tracks=due;
    // Review least recently submitted tracks first. The six-slot protocol
    // must not permanently exclude later arrivals in a crowded scene.
    const last=p=>{
      const review=this.reviewed.get(p.id);
      return review && review.since===p.since ? review.stamp : -Infinity;
    };
    if (tracks.length>6) tracks.sort((a,b)=>last(a)-last(b) || waitingTime(m,b)-waitingTime(m,a));
    return tracks.slice(0,6).map(p=>{
      const last=m.experience.get(p.id);
      const outcome=last?.since===p.since ? last.reason : "new";
      const row=[subject(p),percent(p.x),percent(p.y),Math.min(100,Math.round(10*(t-p.since))),
        percent(p.motion),outcome];
      return {id:p.id,since:p.since,row};
    });
  }

  // Review alternatives during a flight, but reserve at most one next goal.
  // Only select() can start it after the current inquiry has ended.
  alternatives(m,f,t) {
    if (f.command || f.space.cover || f.mode!=="auto" || f.preference!=="auto" || manual(f,t))
      return [];
    if (this.proposal) {
      const p=m.interests.get(this.proposal.id);
      if (p?.since===this.proposal.since && t-p.t<=.35 && t-this.proposal.accepted<=6) return [];
      this.trace?.("invalidated",this.proposal.id);
      this.proposal=null;
    }
    return this.options(m,t,m.inquiry?.id,f.aspect);
  }

  request(m,stamp,options) {
    for (const id of this.reviewed.keys()) if (!m.interests.has(id)) this.reviewed.delete(id);
    for (const {id,since} of options) {
      this.reviewed.set(id,{since,stamp});
      this.trace?.("submitted",id);
    }
    return this.question={stamp,options};
  }

  // Diagnostics only. Review runs concurrently with local selection.
  awaiting(m,t,id) {
    const q=this.question;
    return q && t-q.stamp<2.2 && q.options.some(o=>{
      const p=m.interests.get(o.id);
      return (id==null || id===o.id) && p && p.since===o.since && t-p.t<=.35;
    });
  }

  propose(objective,options,stamp,now=stamp) {
    this.proposal=null;
    const match=/^(watch|inspect) ([1-6])$/.exec(objective);
    const option=match && options[Number(match[2])-1];
    if (!option || now<stamp || now-stamp>2.2) {
      this.trace?.("abstain");
      return false;
    }
    this.proposal={...option,action:match[1],stamp,accepted:now};
    this.trace?.(match[1],option.id);
    return true;
  }

  resolve(m,f,t) {
    const plan=this.proposal;
    if (!plan) return null;
    const p=m.interests.get(plan.id);
    const invalid=!p ? "missing" : p.since!==plan.since ? "replaced" :
      subject(p)!==plan.row[0] ? "relabeled" : t-plan.accepted>6 ? "expired" :
      t-p.t>.35 || p.t<plan.stamp ? "stale" :
      m.experience.get(plan.id)?.t>=plan.stamp ? "handled" : null;
    if (invalid) {
      this.trace?.(invalid,plan.id);
      this.proposal=null;
      return null;
    }
    const goal=plan.action==="inspect" && f.viewpoint(p,t);
    if (plan.action==="inspect" && !goal) {
      this.trace?.("blocked",p.id);
      this.proposal=null;
      this.remember(m,p.id,t,"blocked",false);
      return null;
    }
    const cost=goal ? distance(f,goal) : 0;
    if (plan.action==="watch" || !canInspect(p,cost)) {
      if (plan.began==null) this.trace?.("observe",p.id,plan.action==="watch" ? "choice" : "distance");
      plan.began ??= t;
      if (t-plan.began>1.6) {
        this.remember(m,p.id,t,"observed",true);
        this.proposal=null;
        return null;
      }
      attend(m,f,p,t);
      f.pointer.planned=true;
      this.reason="visual observation";
      return {watching:true};
    }
    if (t<this.pauseUntil || (f.landed && t-f.touchTime<2)) {
      attend(m,f,p,t);
      this.reason="pending inspection";
      return {watching:true};
    }
    this.proposal=this.pending=null;
    return {p,goal,planned:true};
  }

  select(m,f,t,resting) {
    const blocked=this.constraint(m,f,t,resting);
    if (blocked) {
      this.reason=blocked;
      if (blocked==="manual") this.pending=this.proposal=null;
      return null;
    }
    const proposed=this.resolve(m,f,t);
    if (proposed) return proposed;
    let best=null;
    const threshold=.83+.25*Number(f.landed);
    for (const p of m.interests.values()) {
      const choice=this.evaluate(m,f,p,t);
      this.reasons.set(p.id,choice);
      if (!choice.goal) continue;
      if (choice.utility<=threshold) choice.reason="score";
      else {
        // Salient motion can direct the eyes without claiming a flight
        // route. Among eligible subjects, serve sustained unanswered tracks
        // before a new flash of motion. Utility breaks equal evidence ties.
        const reachable=canInspect(p,choice.cost);
        const waited=reachable && p.kind!=="detail" ? waitingTime(m,p) : 0;
        const due=reachable && this.budget.due(p);
        if (!best || (reachable && !best.reachable) || (due && !best.due) ||
            (reachable===best.reachable && due===best.due && (waited>best.waited ||
              (waited===best.waited && choice.utility>best.choice.utility))))
          best={p,choice,reachable,waited,due};
      }
    }
    if (!best) {
      this.reason="no candidate";
      if (this.pending && t-this.pending.last>.55) this.pending=null;
      return null;
    }
    const {p,choice}=best;
    if (this.pending?.id!==p.id || this.pending.since!==p.since || t-this.pending.last>.55)
      this.pending={id:p.id,since:p.since,first:t};
    this.pending.last=t;
    // The eye can follow a valuable observation before a trip is warranted.
    // Never let the glider's own gaze act like a user command.
    const sustained=p.hits>=4 && t-p.since>=.48;
    const urgent=(sustained && choice.utility>threshold+.5) ||
      (choice.motives.recovery>0 && choice.utility>threshold+.2);
    const waiting=t<this.start+1.3 || t<this.pauseUntil ||
      (t<m.nextInquiry && !urgent) || (f.landed && t-f.touchTime<2);
    if (!waiting && !best.reachable && t-this.pending.first>1.5) {
      // Looking from here can resolve an interest without a takeoff.
      this.remember(m,p.id,t,"observed",true);
      choice.reason="observed";
      this.pending=null;
      return null;
    }
    if (waiting || !best.reachable) {
      choice.reason=waiting || p.kind==="movement" ? "watching" : "distance";
      this.reason=choice.reason;
      attend(m,f,p,t);
      m.express("Interested","Watching "+p.kind,"Something caught my eye.");
      return {watching:true};
    }
    choice.reason="selected";
    this.pending=null;
    return {p,goal:choice.goal};
  }

  remember(m,id,t,reason,reward) {
    if (m.experience.size>=24) m.experience.delete(m.experience.keys().next().value);
    const p=m.interests.get(id);
    const point=p && {x:p.x,y:p.y};
    m.experience.set(id,{t,since:p?.since,reward:Number(reward),reason,point});
  }

  finish(m,f,task,t,reason) {
    this.trace?.("finish",task.id,reason);
    this.reason="reconsidering";
    this.reasons.set(task.id,{reason});
    // A momentary arrival is not evidence of a completed interaction.
    const completed=Boolean(task.studied);
    const current=m.interests.get(task.id);
    if (!current || current.since===task.since) this.remember(m,task.id,t,reason,completed);
    this.pauseUntil=t+(completed ? 2.5 : task.moving ? 1.25 : .45);
    m.nextInquiry=this.pauseUntil+2*(1-m.curiosity)+m.random();
    if (!task.moving) m.nextInquiry=this.pauseUntil;
    if (completed) m.curiosity*=.56;
    m.inquiry=f.pursuit=null;
    if (task.moving) f.hover={x:f.x.p,y:f.y.p};
    return false;
  }

  challenger(m,f,t,task,current) {
    // Protect the initial approach and require a persistent advantage.
    if (t<this.switchAfter || t-task.start<.85) return null;
    const incumbent=this.evaluate(m,f,current,t);
    const margin=.35;
    const floor=Math.max(.95,(incumbent.utility ?? .75)+margin);
    let best=null;
    for (const p of m.interests.values()) {
      if (p.id===task.id || p.kind==="movement") continue;
      const choice=this.evaluate(m,f,p,t);
      this.reasons.set(p.id,choice);
      if (!choice.goal || !canInspect(p,choice.cost)) continue;
      if (choice.utility<=floor) {
        choice.reason="commitment";
        continue;
      }
      if (!best || choice.utility>best.utility) best={p,...choice};
    }
    if (!best) {
      task.rival=null;
      return null;
    }
    const {p}=best;
    if (task.rival?.id!==p.id || task.rival.since!==p.since)
      task.rival={id:p.id,since:p.since,first:t,seen:p.t};
    this.reasons.get(p.id).reason="considering";
    return t-task.rival.first>=.2 && p.t>task.rival.seen ? best : null;
  }

  startInquiry(m,f,t,{p,goal,planned=false}) {
    this.reason="engaged";
    this.trace?.(planned ? "planned" : "local",p.id);
    m.advice=null;
    f.pursuit=m.inquiry={planned,id:p.id,since:p.since,start:t,target:p,goal,until:t+6,
      range:1+.14*m.random(),dwell:.7+m.curiosity*1.4};
    m.express("Interested","Watching "+p.kind,"Something caught my eye.");
    return true;
  }

  // Yield all control to avoidance. Retain only the unfinished intention,
  // never its previous position, route or authority to move.
  yieldToHand(m,f,t) {
    const task=m.inquiry;
    if (!task?.moving || task.arrived || task.retried || !task.id.startsWith("personB") ||
        f.command || f.space.cover || manual(f,t) || f.mode!=="auto") return false;
    this.deferred={id:task.id,since:task.since,until:task.until,planned:task.planned,stamp:t};
    this.trace?.("yield-hand",task.id);
    m.inquiry=f.pursuit=null;
    return true;
  }

  recover(m,f,t,resting) {
    const saved=this.deferred;
    const blocked=this.constraint(m,f,t,resting);
    const p=m.interests.get(saved.id);
    if (t>=saved.until || (p && p.since!==saved.since) ||
        (!p && !m.missingPerson(saved.id,t)) || (blocked && blocked!=="caution")) {
      this.trace?.("abandoned",saved.id,blocked || (t>=saved.until ? "timeout" : "lost"));
      this.deferred=null;
      return false;
    }
    this.reason="waiting for clearance";
    if (blocked || !p || p.t<=Math.max(saved.stamp,m.cautionUntil,f.blockUntil) || t-p.t>.2) return true;
    const goal=f.viewpoint(p,t);
    if (!goal) return true;
    this.deferred=null;
    this.trace?.("replan",saved.id);
    this.startInquiry(m,f,t,{p,goal,planned:saved.planned});
    m.inquiry.until=saved.until;
    m.inquiry.retried=true;
    return true;
  }

  // Follow the same relative viewpoint at draw rate. The slower planner
  // remains responsible for selecting another route or another subject.
  follow(m,f,t) {
    const task=m.inquiry;
    if (!task?.moving || task.suspended || f.pursuit!==task || !task.anchor) return;
    const p=m.interests.get(task.id);
    if (!p?.body || p.since!==task.since || t-p.t>=.2) return;
    const anchor=f.estimate(p,t);
    task.goal.x+=anchor.x-task.anchor.x;
    task.goal.y+=anchor.y-task.anchor.y;
    task.anchor=anchor;
    task.target=p;
  }

  observe(m,f,t) {
    const task=m.inquiry;
    if (!task?.moving || task.suspended || f.pursuit!==task) return;
    const p=m.interests.get(task.id);
    if (!p || p.since!==task.since || p.t>t || t-p.t>=.2) {
      task.stableFrom=null;
      return;
    }
    const atView=Math.abs(f.z.p-(task.goal.z ?? task.range))<.07 &&
      distance(f,task.goal)<.055;
    if (!atView || t-task.lastView>.2) task.stableFrom=null;
    if (!atView) return;
    task.stableFrom ??= t;
    task.lastView=t;
    if (!task.arrived && t-task.stableFrom>=.1) {
      task.arrived=t;
      task.observeUntil ??= t+task.dwell;
      task.until=Math.max(task.until,task.observeUntil);
      this.trace?.("arrival",task.id);
      m.express("Interested","Studying "+p.kind,"What will it do?");
    }
    if (!task.studied && task.arrived && t-task.stableFrom>=.5) {
      task.studied=true;
      this.trace?.("held",task.id);
    }
  }

  update(m,f,t,resting) {
    this.budget.sample(m,t);
    const task=m.inquiry;
    if (!task) {
      if (this.deferred && this.recover(m,f,t,resting)) return true;
      const choice=this.select(m,f,t,resting);
      if (!choice || choice.watching) return Boolean(choice);
      return this.startInquiry(m,f,t,choice);
    }
    // A concurrent review can select a trip that has already launched.
    // Consume that result without reserving a second trip to the same track.
    if (task.moving && this.proposal?.id===task.id && this.proposal.since===task.since) {
      this.trace?.("overlap",task.id,this.proposal.action);
      this.proposal=null;
    }
    this.reason="other goal";
    this.reasons.set(task.id,{reason:"engaged"});
    const p=m.interests.get(task.id);
    const waiting=!p && task.suspended && m.missingPerson(task.id,t);
    const stop=this.constraint(m,f,t,resting) ||
      (f.pursuit!==task && "interrupted") || (t>task.until && "timeout") ||
      (!waiting && (!p || t-p.t>=.58 || p.since!==task.since) ? "lost" : null);
    if (stop) return this.finish(m,f,task,t,stop);
    if (waiting) {
      this.reason="reacquiring";
      return true;
    }
    if (task.suspended) {
      this.trace?.("resumed",task.id);
      task.suspended=false;
      task.goal=null;
      task.arrived=null;
      task.scanned=false;
    }
    // An answer may redirect a tentative gaze. Once airborne the reviewer
    // plans the next trip without changing the current route.
    if (!task.planned && !task.moving) {
      if (this.proposal?.action==="inspect") {
        const choice=this.resolve(m,f,t);
        if (choice?.planned) {
          if (choice.p.id===task.id && choice.p.since===task.since) {
            this.trace?.("confirmed",task.id);
            task.planned=true;
          } else {
            this.trace?.("redirect",task.id,choice.p.id);
            return this.startInquiry(m,f,t,choice);
          }
        }
        if (choice?.watching) return true;
      }
    }
    // Finish an acquired view before a competing interest preempts it.
    // Safety, lost evidence and explicit commands still win above.
    const better=!task.arrived && !task.planned && this.challenger(m,f,t,task,p);
    if (better) {
      this.remember(m,task.id,t,"yielded",Boolean(task.arrived));
      this.reasons.set(task.id,{reason:"yielded"});
      this.switchAfter=t+2.5;
      f.hover={x:f.x.p,y:f.y.p};
      return this.startInquiry(m,f,t,better);
    }
    const anchor=p.body ? f.estimate(p,t) : null;
    const prior=anchor && task.anchor && task.goal ? {...task.goal,
      x:task.goal.x+anchor.x-task.anchor.x,y:task.goal.y+anchor.y-task.anchor.y} : task.goal;
    const goal=f.viewpoint(p,t,prior);
    if (!goal) return this.finish(m,f,task,t,"blocked");
    task.goal=goal;
    task.target=p;
    task.anchor=anchor;
    // Acquire a stable view before starting a second inspection angle.
    if (task.studied && task.arrived && t-task.arrived>.32 && !task.scanned && t-p.t<.25 &&
        (!anchor || (task.stableFrom!=null && t-task.stableFrom>=.7))) {
      task.scanned=true;
      task.inspection=f.nextView(task.anchor ?? p,t,goal,m.curiosity);
    }
    if (task.inspection) {
      const q=f.followView(task.anchor ?? p,t,task.inspection);
      if (q) task.goal=q;
      else task.inspection=null;
    }
    if (!task.moving && t-task.start>(p.motion>.35 ? .22 : .36) && t-p.t<.35) {
      task.moving=true;
      this.trace?.("launch",task.id);
      m.express("Curious","Investigating "+p.kind,"A closer look.");
    }
    if (!f.drawFeedback) this.observe(m,f,t);
    if (task.studied && t>=task.observeUntil) return this.finish(m,f,task,t,"satisfied");
    return true;
  }
}
