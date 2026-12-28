import {readFileSync} from "node:fs";
import {decodeLayer,transport,depthOrder} from "./web/layers.js";
import {matte,visibleDepth} from "./web/room.js";

const bytes=s=>Buffer.from(s,"base64");
const frames=JSON.parse(readFileSync(0,"utf8")).map((f,i)=>{
  const info={width:160,height:90,layer:f.bits ? "hand" : null};
  const maps=decodeLayer(info,Buffer.concat([bytes(f.depth),bytes(f.bits)]));
  return {...info,...maps,stamp:i/30,reference:bytes(f.rgb),truth:bytes(f.truth)};
});

function stats() {
  return {matched:0,union:0,front:0,miss:0,behind:0,falseCover:0,spill:0,outside:0};
}

function metrics(row,mask,truth,front,composite,texture,plane) {
  for (let i=0;i<truth.length;i++) {
    const x=i%160,y=Math.floor(i/160);
    const pixel=mask?.[i] || 0;
    if (truth[i] || pixel) row.union++;
    if (truth[i] && pixel) row.matched++;
    // Body-sized footprint at center. Score only ground-truth hand pixels.
    if (Math.abs(x-80)>12 || Math.abs(y-50)>15) continue;
    const u=Math.floor((x+.5)*2.4),v=Math.floor((y+.5)*2.4);
    // At a constant virtual depth, smoothstep(12,26,delta) crosses .5 at 19.
    const hidden=(composite?.data[v*384+u] || 0)>127 || texture?.data[i]>plane+19;
    if (!truth[i]) {
      row.outside++;
      if (hidden) row.spill++;
      continue;
    }
    if (front) { row.front++; if (!hidden) row.miss++; }
    else { row.behind++; if (hidden) row.falseCover++; }
  }
}

for (const delay of [2,4,6]) {
  const stale=stats(),moved=stats(),controlled=stats(),times=[];
  const originalTexture=stats(),alignedTexture=stats();
  let matches=0,front=0,behind=0;
  for (let i=delay;i<frames.length;i++) {
    const map=frames[i-delay],now=frames[i];
    const start=performance.now();
    const layer=transport(map,now.reference,now.stamp);
    times.push(performance.now()-start);
    if (layer) matches++;
    const original=visibleDepth(map,now.reference);
    const aligned=visibleDepth(map,now.reference,layer);
    function render(depth,tracked,z) {
      return matte({depth,thumbnail:now.reference,layer:tracked,time:now.stamp,
        state:{z},aspect:16/9});
    }
    // Two virtual depth hypotheses on the same RGB sequence. No physical
    // hand distance can be recovered from the cutout's translation alone.
    for (const z of [1,.56]) {
      const near=z===1;
      const order=depthOrder(layer,143+(1/z-1)*185);
      if (near && order==="front") front++;
      if (!near && order==="behind") behind++;
      metrics(stale,map.segment?.mask,now.truth,near,render(map,null,z));
      const alpha=render(map,layer,z);
      const plane=143+(1/z-1)*185;
      metrics(moved,layer?.mask,now.truth,near,alpha);
      metrics(originalTexture,layer?.mask,now.truth,near,alpha,original,plane);
      metrics(alignedTexture,layer?.mask,now.truth,near,alpha,aligned,plane);
    }
    // Swap sides during peak overlap, then swap back on the return pass.
    const isNear=frame=>frame<10 || frame>=30;
    const near=isNear(i), prior=isNear(i-delay), d=prior ? 215 : 75;
    const data=Uint8Array.from(map.truth,v=>v ? d : 75);
    const obs=layer && {...layer,depth:d,spread:0};
    metrics(controlled,layer?.mask,now.truth,near,render({...map,data},obs,1));
  }
  const summarize=r=>({iou:+(r.matched/r.union).toFixed(3),
    missed:+(r.miss/r.front).toFixed(3),falseCover:+(r.falseCover/r.behind).toFixed(3),
    spill:+(r.spill/r.outside).toFixed(3),frontPixels:r.front,behindPixels:r.behind});
  console.log(JSON.stringify({delay,matches,front,behind,total:times.length,
    p95ms:+times.sort((a,b)=>a-b)[Math.floor(.95*times.length)].toFixed(2),
    stale:summarize(stale),moved:summarize(moved),controlled:summarize(controlled),
    originalTexture:summarize(originalTexture),alignedTexture:summarize(alignedTexture)}));
}
