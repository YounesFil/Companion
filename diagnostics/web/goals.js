// Evaluate persistent inspection goals independently of rendering. A pending
// interest can survive a pause, but only a current observation permits flight.
const distance=(f,p)=>Math.hypot((f.x.p-p.x)*f.aspect,f.y.p-p.y);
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
    const allowed=q && travel>=.13 && travel<=1.1;
    const separation=allowed ? Math.hypot((q.x-p.x)*f.aspect,q.y-p.y) : null;
    return [...history,units(distance(f,p)),allowed ? units(separation) : -1];
  });
}

export class Goals {
  constructor(start) {
    this.start=start;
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
    const social=p.kind==="company" || p.kind==="hand";
    const affinity=social ? m.trust+m.habits.summon : m.habits.chase+m.habits.fly;
    // A lost view leaves an unresolved interest. Renew it after fresh
    // confirmation without penalizing it like a completed inspection.
    const interrupted=memory?.reason==="lost" && !memory.reward;
    const familiarity=memory ? Math.exp(-(t-memory.t)/(interrupted ? 2 : 17))*
      (moved ? .1 : interrupted ? .25 : memory.reward ? .7 : 1) : 0;
    const cue=m.advice?.action;
    const encouraged=(cue==="explore" && !social) || (cue==="approach" && social);
    const continuity=this.pending?.id===p.id && this.pending.since===p.since;
    // Sustained, unexamined evidence accumulates value while the glider
    // rests. Familiar targets regain value only after a change of context.
    const observed=Math.min(1,(p.t-p.since)/4);
    const unanswered=memory && !moved ? 0 : observed;
    const motives={
      attention:unanswered*m.curiosity*(social ? .55 : .24),
      curiosity:m.curiosity*(.48+.32*p.motion),
      affinity:.32*affinity,
      movement:.32*p.motion,
      recovery:confirmed ? (.28+.3*Number(interrupted))*(1-age/2) : 0,
      commitment:continuity ? .14 : 0,
      context:(encouraged ? .22 : 0)+m.bias(social ? "approach" : "explore",t),
      effort:-.34*cost-.3*(1-m.energy),
      familiarity:-familiarity,
    };
    const utility=p.strength+Object.values(motives).reduce((sum,n)=>sum+n,0);
    return {reason:"outscored",utility,motives,goal,cost};
  }

  // A request-local index prevents the model from inventing a track or
  // issuing a command. Keep the identity and generation in this scene only.
  options(m,t,exclude) {
    const percent=x=>Math.round(Math.min(1,Math.max(0,x))*100);
    const tracks=[...m.interests.values()].filter(p=>p.id!==exclude &&
      t-p.t<=.35 && p.hits>=3 && p.kind!=="detail");
    // Review least recently submitted tracks first. The six-slot protocol
    // must not permanently exclude later arrivals in a crowded scene.
    const last=p=>{
      const review=this.reviewed.get(p.id);
      return review && review.since===p.since ? review.stamp : -Infinity;
    };
    if (tracks.length>6) tracks.sort((a,b)=>last(a)-last(b));
    return tracks.slice(0,6).map(p=>{
      const last=m.experience.get(p.id);
      const outcome=last?.since===p.since ? last.reason : "new";
      const row=[p.kind,percent(p.x),percent(p.y),Math.min(100,Math.round(10*(t-p.since))),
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
    return this.options(m,t,m.inquiry?.id);
  }

  request(m,stamp,options) {
    for (const id of this.reviewed.keys()) if (!m.interests.has(id)) this.reviewed.delete(id);
    for (const {id,since} of options) {
      this.reviewed.set(id,{since,stamp});
      this.trace?.("submitted",id);
    }
    return this.question={stamp,options};
  }

  // A pending visual question reserves only the next inspection decision.
  // It must never freeze an ongoing trip, evade a command or stall tracking.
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
      p.kind!==plan.row[0] ? "relabeled" : t-plan.accepted>6 ? "expired" :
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
    if (plan.action==="watch" || cost<.13 || cost>1.1) {
      if (plan.began==null) this.trace?.("observe",p.id,plan.action==="watch" ? "choice" : "distance");
      plan.began ??= t;
      if (t-plan.began>1.6) {
        this.remember(m,p.id,t,"observed",true);
        this.proposal=null;
        return null;
      }
      m.look(f,p,t);
      f.pointer.planned=true;
      f.pointer.until=Math.min(f.pointer.until,p.t+.35);
      this.reason="visual observation";
      return {watching:true};
    }
    if (t<this.pauseUntil || (f.landed && t-f.touchTime<2)) {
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
    const waitingForReview=this.awaiting(m,t);
    let best=null;
    const threshold=.83+.25*Number(f.landed);
    for (const p of m.interests.values()) {
      if (waitingForReview && this.awaiting(m,t,p.id)) {
        this.reasons.set(p.id,{reason:"awaiting review"});
        continue;
      }
      const choice=this.evaluate(m,f,p,t);
      this.reasons.set(p.id,choice);
      if (!choice.goal) continue;
      if (choice.utility<=threshold) choice.reason="score";
      else {
        const reachable=choice.cost>=.13 && choice.cost<=1.1;
        // Keep gaze-only candidates from monopolizing the travel queue.
        if (!best || (reachable && !best.reachable) ||
            (reachable===best.reachable && choice.utility>best.choice.utility))
          best={p,choice,reachable};
      }
    }
    if (!best) {
      if (waitingForReview) {
        this.reason="awaiting review";
        return {watching:true};
      }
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
    if (!waiting && (choice.cost<.13 || choice.cost>1.1) && t-this.pending.first>1.5) {
      // Looking from here can resolve an interest without a takeoff.
      this.remember(m,p.id,t,"observed",true);
      choice.reason="observed";
      this.pending=null;
      return null;
    }
    if (waiting || choice.cost<.13 || choice.cost>1.1) {
      choice.reason=waiting ? "watching" : "distance";
      this.reason=choice.reason;
      m.look(f,p,t);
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
    this.remember(m,task.id,t,reason,Boolean(task.arrived));
    this.pauseUntil=t+(task.arrived ? 2.5 : task.moving ? 1.25 : .45);
    m.nextInquiry=this.pauseUntil+2*(1-m.curiosity)+m.random();
    if (!task.moving) m.nextInquiry=this.pauseUntil;
    if (task.arrived) m.curiosity*=.56;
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
      if (p.id===task.id) continue;
      const choice=this.evaluate(m,f,p,t);
      this.reasons.set(p.id,choice);
      if (!choice.goal || choice.cost<.13 || choice.cost>1.1) continue;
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
      review:planned ? null : this.question,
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

  update(m,f,t,resting) {
    const task=m.inquiry;
    if (!task) {
      if (this.deferred && this.recover(m,f,t,resting)) return true;
      const choice=this.select(m,f,t,resting);
      if (!choice || choice.watching) return Boolean(choice);
      return this.startInquiry(m,f,t,choice);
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
    // Gaze is tentative until takeoff. Only the review already in progress
    // when we chose this gaze can delay it. Later requests cannot extend it.
    if (!task.planned && !task.moving) {
      if (task.review && task.review===this.question && this.awaiting(m,t)) {
        this.reason="awaiting review";
        return true;
      }
      task.review=null;
      if (this.proposal?.action==="inspect") {
        const choice=this.resolve(m,f,t);
        if (choice?.planned) {
          this.trace?.("redirect",task.id,choice.p.id);
          return this.startInquiry(m,f,t,choice);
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
    if (task.arrived && t-task.arrived>.32 && !task.scanned && t-p.t<.25 &&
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
    const atView=task.moving && t-p.t<.4 && Math.abs(f.z.p-(task.goal.z ?? task.range))<.07 &&
      distance(f,task.goal)<.055;
    task.stableFrom=atView ? task.stableFrom ?? t : null;
    if (!task.arrived && atView && t-task.stableFrom>=.1) {
      task.arrived=t;
      this.trace?.("arrival",task.id);
      m.express("Interested","Studying "+p.kind,"What will it do?");
    }
    if (task.arrived && t-task.arrived>task.dwell) return this.finish(m,f,task,t,"satisfied");
    return true;
  }
}
