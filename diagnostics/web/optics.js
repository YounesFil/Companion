// All image coordinates use the original top-left origin, before preview mirroring.
const clamp = (n, lo, hi) => Math.min(hi, Math.max(lo, n));
const mix = (a, b, t) => a + (b - a) * t;
const luma = (data, p) => .2126*data[p] + .7152*data[p+1] + .0722*data[p+2];

// A downsample can indicate a low-detail or noisy picture. It cannot recover
// the full-resolution lens response. Keep both corrections deliberately small.
export function measureImage(image, focus = {x:.5, y:.5}) {
  const {width, height, data} = image ?? {};
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 3 || height < 3 ||
      data?.length !== width*height*4) return null;
  const stride = width*4;
  let total = 0, squares = 0, count = 0, neutral = 0, warmth = 0, tint = 0;
  let leftLight=0,rightLight=0,leftWeight=0,rightWeight=0;
  let near = 0, weight = 0, texture = 0, flat = 0, edge = 0, crisp = 0;
  for (let y = 1; y < height-1; y++) {
    const dy = ((y+.5)/height - focus.y)/.24;
    for (let x = 1; x < width-1; x++) {
      const p = y*stride + x*4;
      const r = data[p], g = data[p+1], b = data[p+2];
      const value = luma(data,p);
      const dx = ((x+.5)/width - focus.x)/.16;
      const proximity = Math.max(0, 1 - dx*dx - dy*dy);
      if (dx<0) {leftLight+=value*proximity;leftWeight+=proximity;}
      else {rightLight+=value*proximity;rightWeight+=proximity;}
      near += value*proximity;
      weight += proximity;
      total += value;
      squares += value*value;
      count++;

      // Saturated objects and clipped highlights are poor white references.
      const spread = Math.max(r,g,b) - Math.min(r,g,b);
      if (spread < 55 && value > 24 && value < 235) {
        const vote = 1 - spread/55;
        warmth += (r-b)*vote;
        tint += (g-(r+b)*.5)*vote;
        neutral += vote;
      }
      const left = luma(data,p-4), right = luma(data,p+4);
      const top = luma(data,p-stride), bottom = luma(data,p+stride);
      const range = Math.max(left,right,top,bottom,value) - Math.min(left,right,top,bottom,value);
      if (range < 18) {
        texture += Math.abs(value - (left+right+top+bottom)*.25);
        flat++;
      }
      if (range > 12) {
        edge += range;
        crisp += Math.max(0, range-32);
      }
    }
  }
  const mean = total/count;
  const level = clamp((mean + .27*clamp((weight ? near/weight : mean)-mean,-78,78))/255, 0, 1);
  const deviation = Math.sqrt(Math.max(0, squares/count - mean*mean));
  const reference = 255*Math.max(neutral, count*.12);
  const noise = flat > count*.04 ? texture/flat : 0;
  const detail = edge > count*.4 ? crisp/edge : .23;
  return {
    direction:leftWeight && rightWeight ? (rightLight/rightWeight-leftLight/leftWeight)/255 : 0,
    level, warmth:clamp(warmth/reference, -.16, .16), tint:clamp(tint/reference, -.08, .08),
    softness:clamp(1.15 - .85*detail + .22*(.5-level), .45, 1.32),
    grain:clamp(.005 + .0035*noise + .012*Math.max(0,.43-level), .005, .026),
    contrast:clamp(.91 + .0022*deviation, .91, 1.07),
    saturation:clamp(.80 + .19*level + .0008*deviation, .82, 1.02),
  };
}

export class CameraMatch {
  constructor() { this.reset(); }

  reset() {
    this.sample = null;
    this.stamp = -Infinity;
  }

  observe(image, stamp, focus, detail, sourceHeight = 720) {
    if (!Number.isFinite(stamp) || stamp <= this.stamp) return;
    const next = measureImage(image, focus);
    if (!next) return;
    const native = detail && measureImage(detail);
    if (native) {
      next.softness = mix(next.softness, native.softness, .65);
      next.grain = mix(next.grain, native.grain, .82);
    }
    next.sourceHeight = Number.isFinite(sourceHeight) ? clamp(sourceHeight, 320, 1440) : 720;
    const dt = stamp - this.stamp;
    if (this.sample && dt < 1) {
      const switched = Math.abs(this.sample.level - next.level) > .14;
      for (const key of Object.keys(next)) {
        const rate = key === "level" ? (switched ? 18 : 5) : switched ? 6 : 2.6;
        next[key] = mix(this.sample[key], next[key], 1 - Math.exp(-dt*rate));
      }
    }
    // Only scalars and a timestamp survive the call.
    this.sample = next;
    this.stamp = stamp;
  }

  settings(light, time) {
    const current = time - this.stamp < .75 ? this.sample : null;
    return {
      level:clamp(current ? mix(light.level, current.level, .8) : light.level, 0, 1),
      direction:clamp(current ? mix(light.direction,current.direction,.65) : light.direction, -.42, .42),
      warmth:clamp(current ? mix(light.warmth, current.warmth, .82) : light.warmth, -.18, .18),
      tint:current?.tint ?? 0,
      sourceHeight:current?.sourceHeight ?? 720,
      softness:current?.softness ?? .8, grain:current?.grain ?? .008,
      contrast:current?.contrast ?? .98, saturation:current?.saturation ?? .94,
    };
  }
}

export function validMatte(mask) {
  return Number.isInteger(mask?.width) && Number.isInteger(mask.height) &&
    mask.width > 0 && mask.height > 0 && mask.data instanceof Uint8Array &&
    mask.data.length === mask.width*mask.height;
}

// The patch has a local tangent, not measured depth. Only cast while close
// enough in all three directions for the same patch to remain plausible.
export function shadowState({patch, size, x, y, z, landed, angle}, aspect) {
  if (!patch || !(size > 0)) return null;
  const desk = patch.kind === "desk" || patch.kind === "palm";
  if (desk && !(patch.width > 0 && patch.width <= 1 && patch.height > 0 && patch.height <= 1)) return null;
  size/=z;
  const dx = x - patch.x;
  const gap = (patch.y + dx*patch.slope - y)/size;
  const lateral = Math.abs(dx)*aspect/size;
  const depth = Math.abs(z - (patch.range ?? 1))/size;
  const proximity = Math.max(lateral / (desk ? .54 : .28), depth/.32, gap/.56, -gap/.045);
  if (!Number.isFinite(proximity) || proximity >= 1) return null;
  return {
    desk, tilt:landed ? angle : -Math.atan(patch.slope/aspect),
    bounds:desk ? [patch.x, patch.y, patch.width/2, patch.height/2] : null,
    strength:(1 - proximity*proximity)**2,
    contact:landed ? 1 : 0, height:Math.max(0,gap),
  };
}

// A valid support fixes the projected origin between the soles. Compare
// against the independently composed model pose before drawing any pixels.
export function contactDrift(patch, projected, aspect) {
  if (!patch || !projected) return 0;
  const x=(1+projected.x)/2, y=(1-projected.y)/2;
  return Math.hypot((x-patch.x)*aspect,y-patch.y);
}

// NDC to WebGL's lower-left origin, including texture filtering at reduced resolution.
export function compositeRect({min,max},width,height,blur,travel,ratio) {
  const range = (axis,extent) => {
    const padding = extent*Math.max(blur[axis],Math.abs(travel[axis])) + 2/ratio;
    const start = Math.max(0,Math.floor((1+min[axis])*extent/2-padding));
    const end = Math.min(extent,Math.ceil((1+max[axis])*extent/2+padding));
    return [Math.min(start,extent),Math.max(0,end-start)];
  };
  const [x,w] = range("x",width), [y,h] = range("y",height);
  return [x,y,w,h];
}
