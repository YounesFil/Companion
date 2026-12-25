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
  const z=rangeFor(depth,plane);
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
  return {dx,dy,x:dx/160,y:dy/90};
}

export function registerDepth(map,current) {
  const shift=cameraShift(map?.reference,current);
  if(!shift || (!shift.dx && !shift.dy) || map.width!==160 || map.height!==90)return map;
  const data=new Uint8Array(14400),reference=new Uint8Array(57600);
  for(let y=Math.max(0,-shift.dy);y<Math.min(90,90-shift.dy);y++){
    const start=y*160+Math.max(0,-shift.dx),end=(y+1)*160-Math.max(0,shift.dx);
    const dst=start+shift.dy*160+shift.dx;
    data.set(map.data.subarray(start,end),dst);
    reference.set(map.reference.subarray(start*4,end*4),dst*4);
  }
  return {...map,data,reference,shift};
}

// Relative inverse depth. A single camera provides no absolute length scale.
// Keep this gauge fixed across supports, flight, the matte and gaze.
export const plane=143;
export const bodyHeight=.095;

export function supportRange(map,p) {
  const value=p.kind==="desk" && Number.isFinite(p.depth) ? p.depth*255 :
    depthAt(map,{x:p.x,y:p.y+(p.kind==="shoulder" ? .035 : .01)});
  return value==null ? null : rangeFor(value,plane);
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
  if (!map || p.z<.71 || p.z>1.38) return null;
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
