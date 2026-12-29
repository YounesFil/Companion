// Measurements stay in capture coordinates. Forecasts belong to a single
// planning or display tick and never extend the lifetime of a detection.
export function displacement(from,to) {
  if (!from || !to || from.origin!==to.origin || to.t<from.t) return {x:0,y:0};
  return {x:to.x-from.x,y:to.y-from.y};
}

export function bodyEstimate(point,now,camera,lead=0) {
  if (!point?.body) return point;
  const age=Math.max(0,now-point.t);
  const shift=displacement(point.camera,camera);
  const horizon=Math.min(.3,age+lead)*point.reliability;
  const limit=(v,size)=>Math.max(-size/2,Math.min(size/2,v*horizon));
  return {...point,x:point.x+shift.x+limit(point.vx,point.body.w),
    y:point.y+shift.y+limit(point.vy,point.body.h)};
}

// Transport the prior to the new observation time before filtering jitter.
// A reacquisition must not ease from the last location before an occlusion.
export function filterBody(p,prior) {
  const dt=p.t-prior.t;
  if (dt<=0 || dt>.25) return {x:p.x,y:p.y};
  const shift=displacement(prior.camera,p.camera);
  const gain=1-Math.exp(-dt/.085);
  const blend=(old,delta,speed,value)=>{
    const estimate=old+delta+speed*dt;
    return estimate+gain*(value-estimate);
  };
  return {x:blend(prior.x,shift.x,p.vx,p.x),y:blend(prior.y,shift.y,p.vy,p.y)};
}
