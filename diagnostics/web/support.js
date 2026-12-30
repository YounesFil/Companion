// MediaPipe Pose landmarks. The indices designate anatomy, not image sides.
const NOSE = 0;
const EARS = [7, 8];
const SHOULDERS = [11, 12];
const ELBOWS = [13, 14];
const WRISTS = [15, 16];

function quality(point) {
  if (!Number.isFinite(point?.x) || !Number.isFinite(point.y)) return 0;
  const score = Math.min(point.visibility ?? 0, point.presence ?? 1);
  return Number.isFinite(score) && score <= 1 ? score : 0;
}

function inFrame({x, y}) {
  return x > 0 && x < 1 && y > 0 && y < 1;
}

function position({x, y}) {
  return {x, y};
}

// The mask merges hands and torso. Reject an approaching wrist or a forearm
// crossing the candidate even when it makes a smooth, plausible silhouette.
function blocked(points, x, y, span, aspect) {
  if (Math.abs(points[NOSE].x - x) < 0.23 * span) return true;
  for (const i of EARS) {
    if (quality(points[i]) >= 0.5 && Math.abs(points[i].x - x) < 0.12 * span) return true;
  }
  for (let i = 0; i < 2; i++) {
    const elbow = points[ELBOWS[i]];
    const wrist = points[WRISTS[i]];
    const a = quality(elbow) >= 0.5 ? elbow : wrist;
    const b = quality(wrist) >= 0.5 ? wrist : elbow;
    if (quality(a) < 0.5) continue;

    // Distance to the closest point of the segment, in fractions of image width.
    const dx = b.x - a.x;
    const dy = (b.y - a.y) * aspect;
    const px = x - a.x;
    const py = (y - a.y) * aspect;
    const length2 = dx * dx + dy * dy;
    const t = length2 ? Math.max(0, Math.min(1, (px * dx + py * dy) / length2)) : 0;
    if (Math.hypot(px - t * dx, py - t * dy) < 0.16 * span) return true;
  }
  return false;
}

// Find the first upward-facing silhouette. Demand clear air above and a
// connected band of foreground extending below the joint. Never skip a
// foreground obstruction to search for a more convenient edge underneath.
function contour(mask, column, jointRow, spanPx) {
  const {width, height, data} = mask;
  const start = Math.floor(jointRow - 0.28 * spanPx);
  const end = Math.min(height-1,Math.ceil(jointRow + 0.09 * spanPx));
  if (start < 0) return null;
  const read = row => data[row * width + column];
  let row = start;
  while (row <= end && read(row) < 0.5) row++;
  const margin = Math.max(3,Math.ceil(0.03 * spanPx));
  if (row - margin < start || row + margin > end) return null;
  const above = read(row - margin);
  const below = read(row + margin);
  if (!(above <= 0.3 && below >= 0.7)) return null;
  for (let r = row; r <= end; r++) {
    if (!(read(r) >= 0.5)) return null;
  }
  const previous = read(row - 1);
  const y = row - 0.5 + (0.5 - previous) / (read(row) - previous);
  return {y, contrast: below - above};
}

function shoulderPatch(points, joint, inward, span, mask, offset=.08) {
  if (!mask || quality(joint) < 0.6 || !inFrame(joint)) return null;
  const {width, height, data} = mask;
  const spanPx = span * width;
  if (!Number.isInteger(width) || !Number.isInteger(height) || height <= 0 ||
      data?.length !== width * height || spanPx < 44) return null;

  // Sample a footprint 14% of the shoulder span just inside the joint.
  // Fit in pixels so the angle limit is independent of camera aspect ratio.
  const center = Math.floor((joint.x + inward * offset * span) * width);
  const radius = Math.round(0.07 * spanPx);
  if (center - radius < 0 || center + radius >= width) return null;
  const rows = [];
  let confidence = quality(joint);
  let sum = 0, cross = 0, squares = 0;
  for (let dx = -radius; dx <= radius; dx++) {
    const edge = contour(mask, center + dx, joint.y * height, spanPx);
    if (!edge) return null;
    rows.push(edge.y);
    confidence = Math.min(confidence, edge.contrast);
    sum += edge.y;
    cross += dx * edge.y;
    squares += dx * dx;
  }
  const slope = cross / squares;
  const intercept = sum / rows.length;
  if (Math.abs(slope) > 0.65) return null;
  const tolerance = 0.75 + 0.012 * spanPx;
  let worst = 0;
  for (let i = 0; i < rows.length; i++) {
    worst = Math.max(worst, Math.abs(rows[i] - intercept - slope * (i - radius)));
  }
  if (worst > tolerance) return null;
  const x = (center + 0.5) / width;
  const y = intercept / height;
  if (blocked(points, x, y, span, height / width)) return null;
  return {x, y, offset, measured:true, slope: slope * width / height, confidence: confidence * (1 - 0.25 * worst / tolerance)};
}

/**
 * Single-frame observations in unmirrored normalized image coordinates.
 * The nose and wrists are attention targets. A patch gives a local contour
 * tangent (normalized dy/dx) and a heuristic quality, never depth or a cloth
 * anchor. Hair and hidden limbs can still mimic shoulders. The caller owns
 * sample age, temporal agreement, support release and motion estimation.
 */
export function observePose(landmarks, mask, sampleBand=false) {
  const nose = landmarks?.[NOSE];
  if (quality(nose) < 0.5 || !inFrame(nose)) return null;
  const shoulders = SHOULDERS.map(i => landmarks[i]);
  if (shoulders.some(p => quality(p) < 0.35)) return null;
  const [a, b] = shoulders.sort((p, q) => p.x - q.x);
  const span = b.x - a.x;
  if (span > 1.2 || nose.y >= (a.y + b.y) / 2) return null;
  const hands = WRISTS.filter(i=>quality(landmarks[i])>=.65 && inFrame(landmarks[i]))
    .map(index=>{
      const tips=[2,4,6].map(offset=>landmarks[index+offset]);
      const wrist=position(landmarks[index]);
      if (tips.every(q=>quality(q)>=.65 && inFrame(q))) wrist.tips=tips.map(position);
      return wrist;
    });
  // A side view foreshortens the shoulder line. Landmark z is approximately
  // in image-width units. Use it for body scale only, never for a foothold.
  if (span < 0.08) {
    const width = Math.hypot(span, a.z - b.z);
    if (!(width >= .08 && width <= 1.2) || !inFrame(a) || !inFrame(b)) return null;
    return {face: position(nose), span: width, hands, left: null, right: null, profile: true};
  }
  const band=(joint,direction)=>[.04,0,-.04,-.08,.12]
    .map(offset=>shoulderPatch(landmarks,joint,direction,span,mask,offset)).filter(Boolean);
  return {
    ...(sampleBand ? {bands:{left:band(a,1),right:band(b,-1)}} : {}),
    face: position(nose), span, hands,
    left: shoulderPatch(landmarks, a, 1, span, mask),
    right: shoulderPatch(landmarks, b, -1, span, mask),
  };
}

// Estimate a head independently of shoulder visibility. Ear separation and
// eye spacing are complementary when one side turns away from the lens.
export function headRegion(points,aspect) {
  const nose=points?.[NOSE];
  if (quality(nose)<.5 || !inFrame(nose)) return null;
  const pair=ids=>ids.map(i=>points[i]).filter(p=>quality(p)>.45 && inFrame(p));
  const ears=pair(EARS), eyes=pair([2,5]);
  const separation=ps=>ps.length===2 ? Math.abs(ps[1].x-ps[0].x) : 0;
  const radius=Math.max(.62*separation(ears),1.42*separation(eyes));
  if (radius*aspect<.035) return null;
  const rx=Math.min(.38/aspect,radius);
  const x=ears.length===2 ? (ears[0].x+ears[1].x)/2 : nose.x;
  return {left:Math.min(x-rx,nose.x-.55*rx),right:Math.max(x+rx,nose.x+.55*rx),
    top:nose.y-1.73*rx*aspect,bottom:nose.y+1.04*rx*aspect};
}
