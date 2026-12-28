// Keep the mask in its source frame. Re-register from that frame on every
// camera update to avoid compounding interpolation and velocity drift.
export function decodeLayer(info, bytes) {
  const {width,height,layer:kind}=info;
  const n=width*height;
  if (!Number.isInteger(n) || n<1 || n>51200 ||
      bytes.length!==n+(kind ? Math.ceil(n/8) : 0)) throw Error("Invalid depth payload");
  const data=bytes.subarray(0,n);
  if (!kind) return {data};
  const mask=new Uint8Array(n), values=[];
  let left=width,right=0,top=height,bottom=0;
  for (let i=0;i<n;i++) {
    if (!(bytes[n+(i>>3)] & (1<<(i&7)))) continue;
    mask[i]=1;
    const x=i%width, y=Math.floor(i/width);
    left=Math.min(left,x); right=Math.max(right,x+1);
    top=Math.min(top,y); bottom=Math.max(bottom,y+1);
    values.push(data[i]);
  }
  if (values.length<24 || values.length>n*.48) return {data};
  values.sort((a,b)=>a-b);
  const quantile=q=>values[Math.floor(q*values.length)];
  return {data,segment:{kind,mask,left,right,top,bottom,depth:quantile(.5),
    spread:quantile(.75)-quantile(.25)}};
}

function difference(a,b,i,j) {
  return Math.abs(a[i]-b[j])+Math.abs(a[i+1]-b[j+1])+Math.abs(a[i+2]-b[j+2]);
}

// A short translation search on foreground colors, followed by one-pixel
// refinement. The thumbnail is always 160 by 90 even for portrait input.
export function transport(map,current,t) {
  const {segment:s,reference:ref,width:w,height:h,stamp}=map;
  if (!s || !ref || !current || t<stamp || t-stamp>.24 || s.kind==="head") return null;
  const points=[];
  const step=Math.max(1,Math.floor(Math.sqrt((s.right-s.left)*(s.bottom-s.top)/150)));
  for (let y=s.top;y<s.bottom;y+=step) {
    for (let x=s.left;x<s.right;x+=step) {
      if (!s.mask[y*w+x]) continue;
      const u=Math.floor((x+.5)*160/w),v=Math.floor((y+.5)*90/h);
      points.push({u,v,i:4*(v*160+u)});
    }
  }
  if (points.length<12) return null;
  let cost=Infinity,dx=0,dy=0;
  function test(a,b) {
    let sum=0;
    for (const {u,v,i} of points) {
      sum+=u+a<0 || u+a>=160 || v+b<0 || v+b>=90 ? 150 :
        Math.min(150,difference(ref,current,i,i+4*(a+b*160)));
    }
    const score=sum/points.length+.10*(Math.abs(a)+Math.abs(b));
    if (score<cost) { cost=score; dx=a; dy=b; }
  }
  test(0,0);
  if (cost>5) {
    for (let b=-16;b<=16;b+=2) for (let a=-26;a<=26;a+=2) test(a,b);
    const x=dx,y=dy;
    for (let b=y-1;b<=y+1;b++) for (let a=x-1;a<=x+1;a++) test(a,b);
  }
  if (cost>60) return null;
  const sx=Math.round(dx*w/160), sy=Math.round(dy*h/90);
  const mask=new Uint8Array(w*h);
  const samples=new Uint8Array(w*h);
  let count=0;
  for (let y=s.top;y<s.bottom;y++) {
    for (let x=s.left;x<s.right;x++) {
      if (!s.mask[y*w+x] || x+sx<0 || x+sx>=w || y+sy<0 || y+sy>=h) continue;
      const u=Math.floor((x+.5)*160/w),v=Math.floor((y+.5)*90/h);
      if (u+dx<0 || u+dx>=160 || v+dy<0 || v+dy>=90) continue;
      const i=4*(v*160+u);
      if (difference(ref,current,i,i+4*(dx+160*dy))>125) continue;
      const destination=(y+sy)*w+x+sx;
      mask[destination]=1;
      samples[destination]=map.data[y*w+x];
      count++;
    }
  }
  if (count<24) return null;
  return {kind:s.kind,depth:s.depth,spread:s.spread,mask,samples,stamp,t,cost,
    left:(s.left+sx)/w,right:(s.right+sx)/w,top:(s.top+sy)/h,bottom:(s.bottom+sy)/h,
    dx:dx/160,dy:dy/90};
}

export function depthOrder(layer,plane) {
  if (!layer || !Number.isFinite(plane)) return "unknown";
  const gap=layer.depth-plane;
  const band=18+Math.min(26,.35*layer.spread+.2*layer.cost);
  return gap>band ? "front" : gap < -band ? "behind" : "contact";
}

export function contains(layer,p,margin=0) {
  return layer && p.x>=layer.left-margin && p.x<=layer.right+margin &&
    p.y>=layer.top-margin && p.y<=layer.bottom+margin;
}
