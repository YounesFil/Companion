// A hand mesh proxy. Preserve the spaces between fingers even when the
// person mask merges an outstretched hand and a shirt into one region.
const clamp = (v, max) => Math.max(0, Math.min(v, max));
const fingers = [1, 5, 9, 13, 17];
const palm = [0, 1, 2, 5, 9, 13, 17];

function capsule(mask, a, b, r0, r1) {
  const {width, height, data} = mask;
  const r = Math.max(r0, r1) + 1;
  const x0 = Math.max(0, Math.floor(Math.min(a.x,b.x)-r));
  const x1 = Math.min(width, Math.ceil(Math.max(a.x,b.x)+r));
  const y0 = Math.max(0, Math.floor(Math.min(a.y,b.y)-r));
  const y1 = Math.min(height, Math.ceil(Math.max(a.y,b.y)+r));
  const dx = b.x-a.x, dy = b.y-a.y;
  const inv = 1 / Math.max(.001, dx*dx+dy*dy);
  for (let y=y0;y<y1;y++) {
    for (let x=x0;x<x1;x++) {
      const u = x+.5-a.x, v = y+.5-a.y;
      const t = clamp((u*dx+v*dy)*inv, 1);
      const distance = Math.sqrt((u-t*dx)**2+(v-t*dy)**2);
      const alpha = clamp((r0+(r1-r0)*t + 1-distance)*.5,1);
      const i = y*width+x;
      data[i] = Math.max(data[i], Math.round(255*alpha));
    }
  }
}

export function handSize(points, aspect) {
  if (points?.length !== 21 || !points.every(p =>
    Number.isFinite(p?.x) && Number.isFinite(p.y) &&
    Math.abs(p.x-.5) < 1 && Math.abs(p.y-.5) < 1)) return 0;
  const distance = (a,b) => Math.hypot((points[a].x-points[b].x)*aspect, points[a].y-points[b].y);
  return Math.max(distance(5,17), distance(0,9)*.73);
}

// Match by palm position and shape rather than array index. A worker can
// report two hands in either order. Never extrapolate through an ambiguous swap.
export function predictHand(points, previous, aspect, interval, age) {
  const size = handSize(points, aspect);
  if (!size || !(interval >= .015 && interval <= .145 && age > 0) || !previous?.length) {
    return points;
  }
  let best, first = Infinity, second = Infinity;
  for (const old of previous) {
    const ratio = handSize(old, aspect) / size;
    if (ratio < .7 || ratio > 1.4) continue;
    let cost = 0;
    for (const i of [0,5,9,13,17]) {
      cost += Math.hypot((points[i].x-old[i].x)*aspect, points[i].y-old[i].y);
    }
    cost /= 5;
    if (cost < first) {
      second = first;
      first = cost;
      best = old;
    } else second = Math.min(second,cost);
  }
  if (!best || first > size*.85 || second-first < size*.18 || first < .003) return points;
  // Limit the prediction to half a palm. Keep the current articulation.
  const gain = Math.min(.85, Math.min(age,.05)/interval, .5*size/first);
  let dx = 0, dy = 0;
  for (const i of [0,5,9,13,17]) {
    dx += (points[i].x-best[i].x)*gain/5;
    dy += (points[i].y-best[i].y)*gain/5;
  }
  return points.map(p => ({...p,x:p.x+dx,y:p.y+dy}));
}

export function paintHand(mask, points, size) {
  if (!size) return;
  const {width,height,data} = mask;
  const p = points.map(q => ({x:q.x*width, y:q.y*height}));
  const span = size * height;
  const poly = palm.map(i => p[i]);
  for (let y=0;y<height;y++) {
    const hits = [];
    for (let i=0; i<poly.length; i++) {
      const a=poly[i], b=poly[(i+1)%poly.length];
      if ((a.y>y+.5) === (b.y>y+.5)) continue;
      hits.push(a.x + (y+.5-a.y)*(b.x-a.x)/(b.y-a.y));
    }
    hits.sort((a,b)=>a-b);
    for (let i=1; i<hits.length; i+=2) {
      data.fill(255, y*width+clamp(Math.floor(hits[i-1]),width),
        y*width+clamp(Math.ceil(hits[i]),width));
    }
  }
  for (let i=0; i<poly.length; i++) {
    capsule(mask, poly[i], poly[(i+1)%poly.length], span*.13, span*.13);
  }
  capsule(mask, p[0], p[9], span*.33, span*.22);
  for (const base of fingers) {
    const r = span*(base === 1 ? .18 : base === 17 ? .115 : .143);
    for (let j=0;j<3;j++) {
      capsule(mask, p[base+j], p[base+j+1], r*(1-.1*j), r*(.9-.1*j));
    }
  }
}
