import {plane as referencePlane} from "./spatial.js";
import {depthOffset} from "./tracks.js";
import {contains,depthOrder} from "./layers.js";
import {handSize, paintHand, predictHand} from "./hands.js";

function sample(map, x, y) {
  const u = Math.min(map.width-1, Math.max(0, Math.floor(x*map.width)));
  const v = Math.min(map.height-1, Math.max(0, Math.floor(y*map.height)));
  return map.data[u+map.width*v];
}

// Fit z = center + ax + by on the actual footprint. A coherent local
// plane can remain visible when higher ranked proposals fill the response.
function fitFootprint(p,map) {
  const cx=Math.floor(p.x*map.width),cy=Math.floor(p.y*map.height);
  const rx=Math.round(.04*map.width),ry=Math.round(.04*map.height);
  if (rx<2 || ry<2 || cx<rx || cy<ry || cx+rx>=map.width || cy+ry>=map.height) return null;
  let total=0,xx=0,yy=0,xz=0,yz=0;
  const at=(x,y)=>map.data[(cy+y)*map.width+cx+x];
  for (let y=-ry;y<=ry;y++) for (let x=-rx;x<=rx;x++) {
    const z=at(x,y);
    total+=z;
    xx+=x*x;
    yy+=y*y;
    xz+=x*z;
    yz+=y*z;
  }
  const n=(2*rx+1)*(2*ry+1),center=total/n,a=xz/xx,b=yz/yy;
  if (b*2*ry<10 || Math.abs(a/b)>.38 || Math.abs(a/b+p.anchorSlope)>.2 ||
      Math.abs(center/255-p.anchorDepth)>.055 || Math.abs(center/255-p.depth)>.045) return null;
  let error=0;
  for (let y=-ry;y<=ry;y++) for (let x=-rx;x<=rx;x++) {
    const residual=Math.abs(at(x,y)-center-a*x-b*y);
    if (residual>9) return null;
    error+=residual*residual;
  }
  if (error/n>8 || Math.abs(at(0,0)-center)>5) return null;
  return {...p,site:undefined,depth:center/255,slope:-a/b,revalidated:true,localFit:true};
}

// A ranked search can move to a neighboring grid cell while the original
// point still lies on the same plane. Revalidate that point against fresh
// depth before moving the feet. A missing proposal requires an independent local plane fit.
export function selectPatch(patches, prior, person, hands, depth) {
  const clear = patches.filter(d => (!d.continuation ||
    (prior?.planted && depth && depth.stamp-prior.observedAt<=.65)) &&
    clearFootprint(d,person,hands));
  const tracked=prior?.site && clear.find(p=>p.site===prior.site);
  if (tracked) return tracked;
  // Only the occupied location may accept a replacement pin. A continuation
  // cannot initiate a landing or renew a lost patch indefinitely.
  if (prior?.planted) {
    const replacement=clear.find(p=>p.site && Math.abs(p.x-prior.x)<.035 &&
      Math.abs(p.y-prior.y)<.035 && Math.abs(p.depth-prior.depth)<.08);
    if (replacement) return replacement;
  }
  // An equally plausible free area elsewhere is no reason to jump seats.
  const same = prior && clear.find(p => Math.abs(prior.x-p.x)<.01 &&
    Math.abs(prior.y-p.y)<.01 && Math.abs(prior.depth-p.depth)<.12);
  if (same) return same;
  if (prior && depth && clearFootprint(prior,person,hands)) {
    const neighbor=clear.find(p=>Math.abs(p.x-prior.x)<p.width*.4 &&
      Math.abs(p.y-prior.y)<p.height*.4 && Math.abs(prior.depth-p.depth)<.1);
    const age=depth.stamp-prior.observedAt;
    const bridge=age>0 && age<=.35 && prior.planted;
    if (!neighbor && patches.length>=24 && prior.planted && age>0 && age<=1.2 && Number.isFinite(prior.anchorDepth)) {
      const fit=fitFootprint(prior,depth);
      if (fit) return fit;
    }
    if (neighbor || bridge) {
      const z=sample(depth,prior.x,prior.y);
      const slope=neighbor ? neighbor.slope*depth.width/depth.height : prior.slope;
      const dz=sample(depth,prior.x,prior.y+.04)-sample(depth,prior.x,prior.y-.04);
      let error=0;
      for (const dx of [-.04,0,.04]) for (const dy of [-.04,0,.04]) {
        const predicted=z+dz*(dy-slope*dx)/.08;
        error=Math.max(error,Math.abs(sample(depth,prior.x+dx,prior.y+dy)-predicted));
      }
      const drift=Math.abs(z/255-prior.depth);
      if (neighbor && dz>=9 && error<9 && drift<.08)
        return {...neighbor,site:undefined,x:prior.x,y:prior.y,depth:z/255};
      if (!neighbor && dz>=9 && error<6 && drift<.045)
        return {...prior,site:undefined,slope:slope*depth.height/depth.width,depth:z/255,revalidated:true};
    }
  }
  return clear[0] || null;
}

export function clearFootprint(desk, person, hands) {
  if (!desk) return null;
  if (person) {
    for (const dx of [-.45,0,.45]) {
      for (const dy of [-.45,0,.45]) {
        if (sample(person,desk.x+desk.width*dx,desk.y+desk.height*dy) > 96) return null;
      }
    }
  }
  if (hands.some(points => points.some(p => Math.abs(p.x-desk.x)<.085 &&
      Math.abs(p.y-desk.y)<.09))) return null;
  return desk;
}

// A temporary motion target from successive thumbnails. Broad illumination
// steps or a camera pan should release the current scene, never mimic a toy.
export function change(previous, next) {
  if (!previous) return {spot:null, cut:false};
  let total=0, x=0, y=0, count=0;
  for (let v=0;v<90;v+=3) {
    for (let u=0;u<160;u+=3) {
      const i=4*(v*160+u);
      const d=Math.abs(previous[i+1]-next[i+1]);
      if (d<26) continue;
      total+=d;
      x+=(u+.5)*d;
      y+=(v+.5)*d;
      count++;
    }
  }
  // Flash photography can change most pixels without changing the view.
  // Test spatial structure under an affine exposure change on large deltas.
  if (count>750) {
    let a=0,b=0,aa=0,bb=0,ab=0,n=0;
    for (let i=1;i<160*90*4;i+=4*11) {
      const u=previous[i],v=next[i];
      a+=u; b+=v; aa+=u*u; bb+=v*v; ab+=u*v; n++;
    }
    const spread=Math.sqrt((n*aa-a*a)*(n*bb-b*b));
    const flash=spread>100*n*n && n*ab-a*b>.78*spread;
    return {spot:null,cut:!flash};
  }
  const spot = count<8 ? null :
    {x:x/(160*total), y:y/(90*total), energy:Math.min(1,total/11500)};
  return {spot,cut:false};
}

// A local change should attract attention where it occurred. A global
// centroid between two moving regions often points at empty background.
// Sample on a 2-pixel grid and pool into overlapping 24 x 24 windows.
export function localMotion(previous,current,head,prior) {
  if (!previous || !current) return null;
  const weights=new Float32Array(20*12);
  let total=0,active=0,offset=0;
  for (let i=1;i<current.length;i+=64) offset+=current[i]-previous[i];
  offset/=current.length/64;
  for (let y=0;y<90;y+=2) for (let x=0;x<160;x+=2) {
    const i=4*(160*y+x)+1;
    const d=Math.abs(current[i]-previous[i]-offset);
    if (d<24) continue;
    active++;
    if (head && x/160>head.left && x/160<head.right &&
        y/90>head.top && y/90<head.bottom) continue;
    const weight=Math.min(90,d-16);
    weights[(y>>3)*20+(x>>3)]+=weight;
    total+=weight;
  }
  if (active>900 || total<220) return null;
  let best=null,score=0;
  for (let v=1;v<11;v++) for (let u=1;u<19;u++) {
    let sum=0,x=0,y=0;
    for (let j=v-1;j<=v+1;j++) for (let i=u-1;i<=u+1;i++) {
      const w=weights[j*20+i];
      sum+=w;
      x+=w*(i+.5);
      y+=w*(j+.5);
    }
    if (sum<220 || sum<total*.17) continue;
    x/=20*sum;
    y=Math.min(.99,y*8/(90*sum));
    const near=prior && Math.hypot((x-prior.x)*1.78,y-prior.y)<.19;
    const value=sum*(near ? 1.45 : 1);
    if (value>score) {
      best={x,y,energy:Math.min(1,sum/1800)};
      score=value;
    }
  }
  return best;
}

export function anchorDepth(depth, patch) {
  if (!depth || !patch) return null;
  if (patch.kind==="palm") return sample(depth,patch.x,patch.y+.014);
  if (patch.kind === "desk") return Math.round(255*patch.depth);
  const values = [-.022,0,.022].map(dx => sample(depth, patch.x+dx, patch.y+.041+dx*patch.slope));
  return values.sort((a,b) => a-b)[1];
}

// Depth is relative to one image. In flight, use the last observed support
// or torso as the nominal flight distance. With neither, reserve only the
// nearer part of the map for occluders. Never anchor to the crossed object.
export function flightPlane(depth, state, face, span, aspect, person) {
  const surface = state.landed===false ? null : anchorDepth(depth, state.patch);
  if (Number.isFinite(surface)) return surface;
  if (face && person) {
    const chest = face.y + .47*span*aspect;
    if (depth.segment?.kind==="hand" && chest<1 &&
        depth.segment.mask[Math.floor(chest*depth.height)*depth.width+Math.floor(face.x*depth.width)]) return 143;
    if (chest < .97 && sample(person,face.x,chest) > 150) {
      return anchorDepth(depth,{x:face.x,y:chest-.041,slope:0});
    }
  }
  return 143;
}

function unchanged(reference, current, x, y) {
  const i=4*(Math.min(89,Math.floor(y*90))*160+Math.min(159,Math.floor(x*160)));
  return Math.abs(reference[i]-current[i])<30 &&
    Math.abs(reference[i+1]-current[i+1])<25 && Math.abs(reference[i+2]-current[i+2])<30;
}

// A nose landmark is only a search region. The current segmentation supplies
// coverage, including the hairline. Avoid hiding the body behind the whole shirt.
function paintHead(mask, face, person, span, aspect) {
  const {width,height,data} = mask;
  const cx=face.x*width, cy=(face.y-.057*span*aspect)*height;
  const rx=.265*span*width, ry=rx*1.32;
  const x0=Math.max(0,Math.floor(cx-rx)), x1=Math.min(width,Math.ceil(cx+rx));
  const y0=Math.max(0,Math.floor(cy-ry)), y1=Math.min(height,Math.ceil(cy+ry));
  for (let y=y0;y<y1;y++) {
    const dy=(y+.5-cy)/ry;
    for (let x=x0;x<x1;x++) {
      const distance=((x+.5-cx)/rx)**2 + dy*dy;
      if (distance>=1) continue;
      const coverage=sample(person,(x+.5)/width,(y+.5)/height);
      if (coverage<50) continue;
      const i=y*width+x;
      data[i]=Math.max(data[i],Math.round(coverage*Math.min(1,(1-distance)*3)));
    }
  }
}

// Motion and the hand tracker run faster than the depth estimator. Reject
// changed samples before using an old observation to order a palm or object.
export function matte({depth, thumbnail, layer, hands=[], person, aspect, span, state,
  face, head, people=[], previousHands, previousHandStamp, handStamp, time}) {
  if (time-depth?.stamp > .46) depth=null;
  if (time-handStamp > .135) hands=[];
  span=span || .38;
  const registered=depth?.reference && thumbnail;
  const support=state.patch?.kind==="palm" && Math.abs(state.x-state.patch.x)<.12 &&
    Math.abs(state.y-state.patch.y)<.13 ? state.patch : null;
  const plane = !depth ? null : state.spatial ? referencePlane : flightPlane(depth,state,face,span,aspect,person);
  const travel = depthOffset(state.z);
  const threshold = plane == null ? null : plane + 24 + travel;
  const relation=depthOrder(layer,plane==null ? null : plane+travel);
  const width=384, height=Math.round(width/aspect);
  let mask;
  const allocate = () => mask ??= {width,height,data:new Uint8Array(width*height)};
  function order(points) {
    if (!registered) return null;
    const values=[];
    for (const p of points) {
      if (p.x<0 || p.x>=1 || p.y<0 || p.y>=1 ||
          !unchanged(depth.reference,thumbnail,p.x,p.y)) continue;
      values.push(sample(depth,p.x,p.y)-plane-travel);
    }
    if (values.length<Math.ceil(points.length*.6)) return null;
    return values.sort((a,b)=>a-b)[Math.floor(values.length/2)];
  }
  const palms=[];
  for (const points of hands) {
    const size=handSize(points,aspect);
    if (size<.045) continue;
    const moved=predictHand(points,previousHands,aspect,handStamp-previousHandStamp,time-handStamp);
    const apparent=size/Math.max(.32,span*aspect);
    const center=moved[9];
    if (support && Math.hypot((points[0].x-support.wrist.x)*aspect,points[0].y-support.wrist.y)<.13) continue;
    if (layer?.kind==="hand" && contains(layer,center,.035) &&
        (relation==="behind" || relation==="front")) continue;
    const gap=order([moved[0],moved[5],center,moved[13],moved[17]]);
    // Negative depth evidence beats size. When the old depth has been
    // invalidated by movement, use only clearly near apparent hand sizes.
    if (gap!=null && gap < -22) continue;
    const close = apparent > .215/Math.max(.5,state.z);
    if (!close && (gap==null || gap<18 || apparent<.115)) continue;
    if (person && !close && sample(person,center.x,center.y)<60) continue;
    palms.push({points:moved,size});
  }
  if (registered && threshold<255) {
    for (let y=0;y<depth.height;y++) {
      const v=(y+.5)/depth.height;
      for (let x=0;x<depth.width;x++) {
        const index=y*depth.width+x;
        if (support && Math.abs((x+.5)/depth.width-support.x)<support.width*.65 &&
            Math.abs(v-support.y)<.055) continue;
        const hit=layer?.mask[index];
        const ordered=relation==="front" || relation==="behind";
        if (ordered && (hit || depth.segment?.mask[index])) {
          if (!hit || relation==="behind") continue;
        }
        const d=hit && relation==="front" ? 24 : depth.data[index]-threshold;
        if (d<=0) continue;
        const u=(x+.5)/depth.width;
        if (!hit && !unchanged(depth.reference,thumbnail,u,v)) continue;
        const alpha = Math.min(255,d*12);
        const left=Math.round(x*width/depth.width), right=Math.round((x+1)*width/depth.width);
        const bottom=Math.round((y+1)*height/depth.height);
        const data=allocate().data;
        for (let j=Math.round(y*height/depth.height);j<bottom;j++) {
          data.fill(alpha,j*width+left,j*width+right);
        }
      }
    }
  }
  const regions=people.length ? people : [head].filter(Boolean);
  for (const region of person ? regions : []) {
    const data=allocate().data;
    const left=Math.max(0,Math.floor(region.left*width)), right=Math.min(width,Math.ceil(region.right*width));
    const bottom=Math.min(height,Math.ceil(region.bottom*height));
    for (let y=Math.max(0,Math.floor(region.top*height));y<bottom;y++) {
      for (let x=left;x<right;x++) {
        const u=(x+.5)/width, v=(y+.5)/height;
        // Override the conservative silhouette only with fresh, co-located
        // evidence of a clear gap ahead of the measured surface.
        if (registered && time-depth.stamp<.24 && travel>24 &&
            unchanged(depth.reference,thumbnail,u,v) && sample(depth,u,v)<threshold-48) continue;
        const alpha=sample(person,u,v);
        const i=y*width+x;
        data[i]=Math.max(data[i],Math.min(255,alpha*1.5));
      }
    }
  }
  if (!regions.length && face && person && state.z>.89 && sample(person,face.x,face.y)>96) {
    const gap=order([face,{x:face.x-.07*span,y:face.y},{x:face.x+.07*span,y:face.y}]);
    if (gap==null || gap>=-12) paintHead(allocate(),face,person,span,aspect);
  }
  for (const {points,size} of palms) paintHand(allocate(),points,size);
  return mask || null;
}

export function suggestion(subject, flight) {
  switch (subject) {
    case "person": return flight.pose ? "approach" : null;
    case "hand": return flight.pose?.hands.length ? "observe" : null;
    case "book": return flight.landed ? "rest" : "observe";
    case "desk": return flight.desk ? "perch" : "observe";
    case "animal": return "observe";
    case "room": return flight.pose ? null : "explore";
    default: return null;
  }
}


export function visibleDepth(depth,thumbnail,layer) {
  if (!depth?.reference || !thumbnail) return null;
  const {width,height}=depth;
  const data=new Uint8Array(width*height);
  // The shader also tests per-fragment depth. Moving only the alpha matte
  // leaves a second occluder at the old location on similar backgrounds.
  const moved=layer?.samples && layer.stamp===depth.stamp && layer.samples.length===data.length;
  for(let y=0;y<height;y++) for(let x=0;x<width;x++) {
    const i=y*width+x;
    if (moved && (layer.mask[i] || depth.segment?.mask[i])) {
      data[i]=layer.samples[i];
      continue;
    }
    if (unchanged(depth.reference,thumbnail,(x+.5)/width,(y+.5)/height))
      data[y*width+x]=depth.data[y*width+x];
  }
  return {width,height,data};
}
