import {FilesetResolver, PoseLandmarker} from "/assets/vision_bundle.mjs";
import {observePose, headRegion} from "./support.js";
import {PairTracker, supplementHeads} from "./tracks.js";

const bodies=new PairTracker();
let tracker, primary, faces, resolveFrame;

function startFaces() {
  // One outstanding frame. A missing optional detector must not stall pose.
  const worker = new Worker("/face-worker.js", {type: "module"});
  worker.onerror = event => {
    event.preventDefault();
    faces = null;
    worker.terminate();
    resolveFrame?.([]);
    resolveFrame = null;
  };
  worker.onmessage = ({data}) => {
    if (data === "ready") faces = worker;
    else {
      resolveFrame?.(data);
      resolveFrame = null;
    }
  };
}

function detectFaces(bitmap, stamp, scanTiles) {
  if (!faces || resolveFrame) return [];
  return new Promise(resolve => {
    const timer = setTimeout(() => resolve([]), 100);
    resolveFrame = boxes => {
      clearTimeout(timer);
      resolve(boxes);
    };
    faces.postMessage({bitmap, stamp, scanTiles});
  });
}

function compactMask(mask) {
  let person = null;
  if (mask) {
    const width = 256, height = Math.round(width * mask.height / mask.width);
    const data = new Uint8Array(width * height);
    for (let j=0; j<height; j++) {
      const row = Math.floor((j+.5)*mask.height/height) * mask.width;
      for (let i=0; i<width; i++) {
        const k=row+Math.floor((i+.5)*mask.width/width);
        data[j*width+i]=255*mask.data[k];
      }
    }
    person = {width, height, data};
  }
  return person;
}

async function initialize() {
  const files = await FilesetResolver.forVisionTasks("/assets", true);
  tracker = await PoseLandmarker.createFromOptions(files, {
    baseOptions: {modelAssetPath: "/assets/pose_landmarker_lite.task", delegate: "CPU"},
    runningMode: "VIDEO",
    numPoses: 1,
    outputSegmentationMasks: true,
    minPoseDetectionConfidence: 0.52,
    minTrackingConfidence: 0.5,
  });
  startFaces();
  // Compile and execute the same graph before accepting any camera frames.
  const empty = new OffscreenCanvas(512, 288);
  empty.getContext("2d").fillRect(0, 0, empty.width, empty.height);
  const warmup = empty.transferToImageBitmap();
  try {
    tracker.detectForVideo(warmup, 0, () => {});
  } finally {
    warmup.close();
  }
  postMessage({kind: "ready"});
}

initialize().catch(error => {
  postMessage({kind: "failed", message: String(error).slice(0, 200)});
});

self.onmessage = async ({data: {bitmap, stamp, sequence, scanTiles}}) => {
  try {
    const boxes=detectFaces(bitmap, stamp, scanTiles);
    const aspect=bitmap.width/bitmap.height;
    let observed;
    tracker.detectForVideo(bitmap, stamp, result => {
      // MediaPipe owns the mask buffer only until this callback returns.
      observed=result.landmarks.map((points,i)=>{
        const segmentation=result.segmentationMasks?.[i];
        const mask=segmentation && {width:segmentation.width,height:segmentation.height,
          data:segmentation.getAsFloat32Array()};
        const pose=observePose(points,mask,true);
        const head = headRegion(points,aspect);
        // Keep association independent of whether a secondary face box is
        // present. Projected shoulder width collapses during a profile turn.
        const width=pose && Math.hypot(points[11].x-points[12].x,points[11].z-points[12].z);
        return {pose,head,bodyWidth:width,person:compactMask(mask)};
      }).filter(p=>p.head || p.pose);
    });
    // Keep independent face evidence separate from the head inferred by pose.
    const verified=new Set();
    const detected=supplementHeads(observed,await boxes,bitmap.width,bitmap.height,5,verified);
    detected.forEach(({head},i)=>{
      if (head) head.detected=i>=observed.length || verified.has(i);
    });
    const subjects=detected.slice(0,2);
    const positions=subjects.map(({pose,head,bodyWidth})=>({
      x:pose ? pose.face.x : (head.left+head.right)/2,
      y:pose ? pose.face.y : (head.top+head.bottom)/2,
      size:(pose ? (bodyWidth || pose.span)*.5 : head.right-head.left)*aspect,
    }));
    const tracks=bodies.update(positions,stamp/1000,aspect);
    const people=tracks.map((p,i)=>({...p,...subjects[i]}));
    const selected=people.find(p=>p.pose) || people.find(p=>p.id===primary) || people[0];
    primary=selected?.id;
    const pose=selected?.pose;
    const head=selected?.head;
    const person=selected?.person;
    if (pose) {
      pose.owner=primary;
      pose.since=selected.since;
    }
    const heads=people.filter(p=>p.head).map(p=>({...p.head,owner:p.id,since:p.since}));
    // Extra rectangles are current barriers. They have no physical track.
    for (const {head} of detected.slice(2))
      heads.push({...head,owner:-heads.length-1,since:stamp/1000});
    if (head) head.owner=primary;
    postMessage({kind: "observation", stamp, sequence, pose, person, head, heads});
  } catch (error) {
    postMessage({kind: "failed", message: String(error).slice(0, 200)});
  } finally {
    bitmap.close();
  }
};
