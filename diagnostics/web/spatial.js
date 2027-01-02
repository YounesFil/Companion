import {rangeFor} from "./tracks.js";

// Three.js looks along -Z. The reference plane fills two world units vertically.
export const cameraDistance=1/Math.tan(19*Math.PI/180);

export function unproject(p,aspect) {
  return {x:(p.x-.5)*2*aspect*p.z,y:(.5-p.y)*2*p.z,z:cameraDistance*(1-p.z)};
}

export function depthAt(map,p) {
  if (!map || !(p.x>=0 && p.x<1 && p.y>=0 && p.y<1)) return null;
  const {width,height,data}=map;
  const x=Math.floor(p.x*width),y=Math.floor(p.y*height);
  const samples=[];
  for(let j=Math.max(0,y-1);j<=Math.min(height-1,y+1);j++)
    for(let i=Math.max(0,x-1);i<=Math.min(width-1,x+1);i++)
      if (data[j*width+i]>0) samples.push(data[j*width+i]);
  if (!samples.length) return null;
  return samples.sort((a,b)=>a-b)[samples.length>>1];
}

export function fixation(target,plane,map,aspect) {
  const depth=depthAt(map,target);
  if (depth==null || !Number.isFinite(plane)) return null;
  const z=rangeFor(depth,plane,map);
  return {...unproject({...target,z},aspect),range:z,u:target.x,v:target.y};
}

// Estimate short camera translations from distributed texture. Reject flat
// patches, changing appearances, dominant moving subjects and split votes.
export function cameraShift(reference,current) {
  return translation(reference,current,6,4) ?? translation(reference,current,14,9);
}

function translation(reference,current,rx,ry) {
  if (!reference || !current || reference===current) return null;
  const votes=[];
  for(let y=14;y<=76;y+=15) for(let x=18;x<143;x+=20) {
    const k=(160*y+x)*4+1;
    let best=Infinity,dx=0,dy=0,zero=0;
    const feature=Math.abs(reference[k-12]-reference[k+12])+
      Math.abs(reference[k-1920]-reference[k+1920]);
    if(feature<24) continue;
    for(let v=-ry;v<=ry;v++) for(let u=-rx;u<=rx;u++) {
      const offset=4*(160*v+u);
      let error=2*(Math.abs(u)+Math.abs(v));
      for(let j=-3;j<=3;j+=2) {
        for(let i=-3;i<=3;i+=2) {
          const p=k+4*(j*160+i);
          error+=Math.abs(reference[p]-current[p+offset]);
        }
        if(error>best && (u||v)) break;
      }
      if(!u && !v) zero=error;
      if(error<best){best=error;dx=u;dy=v;}
    }
    if(best<210 && (best<zero*.85 || (!dx && !dy)))votes.push({dx,dy,x,y});
  }
  if(votes.length<5)return null;
  const median=key=>votes.map(v=>v[key]).sort((a,b)=>a-b)[votes.length>>1];
  const dx=median("dx"),dy=median("dy");
  const inliers=votes.filter(v=>Math.hypot(v.dx-dx,v.dy-dy)<1.5);
  if(inliers.length<Math.max(5,.6*votes.length) ||
      !inliers.some(v=>v.x<80) || !inliers.some(v=>v.x>80))return null;
  const offset=4*(dy*160+dx);
  let xx=0, xy=0, yy=0, xt=0, yt=0;
  // Refine the winning translation between texels. Keep the discrete shift
  // for the depth raster so the foreground boundary never gets interpolated.
  for (const p of inliers) {
    for(let v=-2;v<=2;v++) for(let u=-2;u<=2;u++) {
      const k=4*((p.y+v)*160+p.x+u)+1, j=k+offset;
      const t=reference[k]-current[j];
      if(Math.abs(t)>35) continue;
      const gx=(reference[k+4]-reference[k-4]+current[j+4]-current[j-4])*.25;
      const gy=(reference[k+640]-reference[k-640]+current[j+640]-current[j-640])*.25;
      xx+=gx*gx;xy+=gx*gy;yy+=gy*gy;xt+=gx*t;yt+=gy*t;
    }
  }
  const det=xx*yy-xy*xy;
  const fx=det>1e5 ? (yy*xt-xy*yt)/det : 0;
  const fy=det>1e5 ? (xx*yt-xy*xt)/det : 0;
  const refine=Math.hypot(fx,fy)<.85;
  return {dx,dy,x:(dx+(refine?fx:0))/160,y:(dy+(refine?fy:0))/90};
}

// A nearby tabletop can move differently from the background. Match the
// original footprint directly, without accumulating per-frame tracking error.
function matchFoot(a,b,x,y,dx,dy) {
  if (x<5 || x>=155 || y<4 || y>=86) return null;
  let best=Infinity,second=Infinity,u=0,v=0;
  const origin=4*(160*y+x)+1;
  const costs=[];
  for (let j=dy-4;j<=dy+4;j++) for (let i=dx-5;i<=dx+5;i++) {
    if (x+i<5 || x+i>=155 || y+j<4 || y+j>=86) continue;
    const offset=4*(160*j+i);
    let sum=0,squares=0;
    for (let r=-3;r<=3;r++) for (let c=-4;c<=4;c++) {
      const k=origin+4*(160*r+c);
      const d=a[k]-b[k+offset];
      sum+=d;
      squares+=d*d;
    }
    const cost=squares-sum*sum/63;
    costs.push({i,j,cost});
    if (cost<best) { best=cost; u=i; v=j; }
  }
  if (best>63*12*12 || Math.abs(u-dx)===5 || Math.abs(v-dy)===4) return null;
  for (const q of costs) {
    if (Math.hypot(q.i-u,q.j-v)>=2) second=Math.min(second,q.cost);
  }
  if (second<best*1.5+63*9) return null;
  const refine=(i,j)=>{
    const left=costs.find(q=>q.i===u-i && q.j===v-j)?.cost;
    const right=costs.find(q=>q.i===u+i && q.j===v+j)?.cost;
    return .5*(left-right)/(left+right-2*best) || 0;
  };
  return {u,v,x:u+refine(1,0),y:v+refine(0,1)};
}

export function footprintShift(a,b,p,global) {
  if (!a || !b || a===b) return null;
  const x=Math.floor(p.x*160),y=Math.floor(p.y*90);
  const f=matchFoot(a,b,x,y,global?.dx ?? 0,global?.dy ?? 0);
  if (!f) return null;
  const back=matchFoot(b,a,x+f.u,y+f.v,-f.u,-f.v);
  if (!back || Math.hypot(f.x+back.x,f.y+back.y)>.85) return null;
  return {x:f.x/160,y:f.y/90};
}

// The same frame object travels with each asynchronous depth request.
// Weak keys let the browser release thumbnails as soon as their jobs finish.
export class CameraPath {
  constructor() {
    this.reset();
  }

  reset() {
    this.poses=new WeakMap();
    this.last=null;
  }

  push(frame,t) {
    if (!frame || this.last===frame) return;
    const old=this.poses.get(this.last);
    const step=old && t>old.t && t-old.t<.2 && cameraShift(this.last,frame);
    const pose=step ? {x:old.x+step.x,y:old.y+step.y,origin:old.origin,t} :
      {x:0,y:0,origin:Symbol(),t};
    this.poses.set(frame,pose);
    this.last=frame;
  }

  between(a,b) {
    const from=this.poses.get(a),to=this.poses.get(b);
    if (!from || !to || from.origin!==to.origin || from.t>to.t) return cameraShift(a,b);
    const x=to.x-from.x,y=to.y-from.y;
    return {x,y,dx:Math.round(x*160),dy:Math.round(y*90)};
  }
}

export function registerDepth(map,current,shift=cameraShift(map?.reference,current)) {
  if (!shift || !map.reference) return map;
  const {width,height}=map;
  const dx=Math.round(shift.x*width),dy=Math.round(shift.y*height);
  if (Math.abs(dx)>=width || Math.abs(dy)>=height) return null;
  if (!dx && !dy && !shift.dx && !shift.dy) return shift.x || shift.y ? {...map,shift} : map;
  // Camera thumbnails always use 160x90. Depth retains the input aspect.
  const move=(src,w,h,stride,u,v)=>{
    const dest=new Uint8Array(src.length);
    for(let y=Math.max(0,-v);y<Math.min(h,h-v);y++){
      const start=y*w+Math.max(0,-u),end=(y+1)*w-Math.max(0,u);
      dest.set(src.subarray(start*stride,end*stride),(start+v*w+u)*stride);
    }
    return dest;
  };
  const data=move(map.data,width,height,1,dx,dy);
  const reference=move(map.reference,160,90,4,shift.dx,shift.dy);
  // The segment identifies the original depth samples that motion transport
  // replaces. Keep that footprint in the same camera frame as the samples.
  const s=map.segment;
  const segment=s && {...s,mask:move(s.mask,width,height,1,dx,dy),
    left:Math.max(0,s.left+dx),right:Math.min(width,s.right+dx),
    top:Math.max(0,s.top+dy),bottom:Math.min(height,s.bottom+dy)};
  return {...map,data,reference,shift,segment};
}

// Relative inverse depth. A single camera provides no absolute length scale.
// Keep this gauge fixed across supports, flight, the matte and gaze.
export const plane=143;
export const bodyHeight=.095;

export function supportRange(map,p) {
  const value=p.kind==="desk" && Number.isFinite(p.depth) ? p.depth*255 :
    depthAt(map,{x:p.x,y:p.y+(p.kind==="shoulder" ? .035 : .01)});
  return value==null ? null : rangeFor(value,plane,map);
}

export function turnToward(current,desired,dt) {
  const d=desired-current;
  const shortest=Math.atan2(Math.sin(d),Math.cos(d));
  return current+Math.sign(shortest)*Math.min(6*dt,Math.abs(shortest)*(1-Math.exp(-10*dt)));
}


// Advance in Euclidean camera coordinates. Convert velocities with the
// projection Jacobian so a depth change does not inject sideways momentum.
export function advanceFlight(body,goal,aspect,rate,dt,settle) {
  const {x,y,z}=body;
  const axes=[x,y].map((axis,i)=>{
    const factor=i ? -2 : 2*aspect;
    return {factor,p:factor*(axis.p-.5)*z.p,
      v:factor*(axis.v*z.p+(axis.p-.5)*z.v)};
  });
  const target=unproject(goal,aspect);
  settle(axes[0],target.x,rate,dt);
  settle(axes[1],target.y,rate,dt);
  settle(z,goal.z,rate,dt);
  for(const [i,axis] of [x,y].entries()) {
    const a=axes[i];
    axis.p=.5+a.p/(a.factor*z.p);
    axis.v=(a.v/a.factor-(axis.p-.5)*z.v)/z.p;
  }
}


// Find a visible receiver below the soles at the same camera range. A
// positive disparity gradient and a wide, nearly planar patch are required.
export function receiverBelow(map,p,penetration=false) {
  if (!map || (!map.world?.sceneRange && (p.z<.71 || p.z>1.38))) return null;
  const {width:w,height:h,data}=map;
  const x=Math.floor(p.x*w),d=plane+185*(1/p.z-1);
  if (x<6 || x>=w-6) return null;
  const stop=Math.min(h-4,h*(p.y+1.6*bodyHeight/p.z));
  for(let y=Math.max(4,Math.ceil(p.y*h)-(penetration ? Math.ceil(h*.32) : 0));y<stop;y++) {
    const k=y*w+x;
    if(Math.abs(data[k]-d)>5) continue;
    const dy=(data[k+3*w]-data[k-3*w])/6;
    const dx=(data[k+5]-data[k-5])/10;
    if(dy<1 || dy>9 || Math.abs(dx)>.45*dy) continue;
    let outside=0;
    for(let v=-3;v<=3;v++) for(let u=-5;u<=5;u++)
      if(Math.abs(data[k+v*w+u]-data[k]-v*dy-u*dx)>5)outside++;
    if(outside>6)continue;
    const row=(y+.5+(d-data[k])/dy)/h;
    if((!penetration && row<p.y) || Math.abs(row*h-y) > 3)continue;
    if (row<p.y && data[Math.min(h-1,Math.floor(p.y*h))*w+x]<d) continue;
    return {x:p.x,y:row,range:p.z,slope:-dx*w/(dy*h),width:11/w,height:7/h,
      kind:"receiver",heightAbove:(row-p.y)*p.z/bodyHeight};
  }
  return null;
}
