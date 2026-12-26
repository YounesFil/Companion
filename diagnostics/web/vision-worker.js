import {FilesetResolver, PoseLandmarker, FaceDetector} from "/assets/vision_bundle.mjs";
import {observePose, headRegion} from "./support.js";
import {PairTracker, supplementHeads} from "./tracks.js";

const bodies=new PairTracker();
let tracker,primary,faces;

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
  try {
    // Each task needs a fresh WASM factory in this module worker.
    const faceFiles={...files,wasmLoaderPath:files.wasmLoaderPath+"?faces"};
    faces=await FaceDetector.createFromOptions(faceFiles,{
      baseOptions:{modelAssetPath:"/assets/blaze_face_short_range.tflite",delegate:"CPU"},
      runningMode:"VIDEO",
    });
  } catch {
    // Older offline installations can still run the pose model.
    faces=null;
  }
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

self.onmessage = ({data: {bitmap, stamp, sequence}}) => {
  try {
    const boxes=faces?.detectForVideo(bitmap,stamp).detections.map(d=>d.boundingBox) || [];
    tracker.detectForVideo(bitmap, stamp, result => {
      const aspect=bitmap.width/bitmap.height;
      const observed=result.landmarks.map((points,i)=>{
        const segmentation=result.segmentationMasks?.[i];
        const mask=segmentation && {width:segmentation.width,height:segmentation.height,
          data:segmentation.getAsFloat32Array()};
        const pose=observePose(points,mask,true);
        const head = headRegion(points,aspect);
        return {pose,head,mask};
      }).filter(p=>p.head || p.pose);
      const subjects=supplementHeads(observed,boxes,bitmap.width,bitmap.height);
      const positions=subjects.map(({pose,head})=>({
        x:head ? (head.left+head.right)/2 : pose.face.x,
        y:head ? (head.top+head.bottom)/2 : pose.face.y,
        size:(head ? head.right-head.left : pose.span*.5)*aspect,
      }));
      const tracks=bodies.update(positions,stamp/1000,aspect);
      const people=tracks.map((p,i)=>({...p,...subjects[i]}));
      const selected=people.find(p=>p.pose) || people.find(p=>p.id===primary) || people[0];
      primary=selected?.id;
      const pose=selected?.pose;
      const head=selected?.head;
      const mask=selected?.mask;
      if (pose) pose.owner=primary;
      const heads=people.filter(p=>p.head).map(p=>({...p.head,owner:p.id,since:p.since}));
      if (head) head.owner=primary;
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
      postMessage({kind: "observation", stamp, sequence, pose, person, head, heads});
    });
  } catch (error) {
    postMessage({kind: "failed", message: String(error).slice(0, 200)});
  } finally {
    bitmap.close();
  }
};
