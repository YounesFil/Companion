import {FilesetResolver, HandLandmarker} from "/assets/vision_bundle.mjs";

let detector;
const crop=new OffscreenCanvas(224,224).getContext("2d",{willReadFrequently:true});

function upright(bitmap,points) {
  const x=points.map(p=>p.x*bitmap.width), y=points.map(p=>p.y*bitmap.height);
  const cx=(Math.min(...x)+Math.max(...x))/2,cy=(Math.min(...y)+Math.max(...y))/2;
  const radius=Math.max(...x.map((u,i)=>Math.hypot(u-cx,y[i]-cy)));
  if (radius<12) return null;
  const angle=Math.atan2(x[9]-x[0],y[0]-y[9]);
  crop.resetTransform();
  crop.fillStyle="#808080";
  crop.fillRect(0,0,224,224);
  crop.translate(112,112);
  crop.scale(88/radius,88/radius);
  crop.rotate(-angle);
  crop.drawImage(bitmap,-cx,-cy);
  return {pixels:crop.getImageData(0,0,224,224).data,angle};
}
async function start() {
  const files = await FilesetResolver.forVisionTasks("/assets", true);
  detector = await HandLandmarker.createFromOptions(files, {
    baseOptions: {modelAssetPath: "/assets/hand_landmarker.task", delegate: "CPU"},
    runningMode: "VIDEO", numHands: 2,
    minHandDetectionConfidence: .52, minTrackingConfidence: .5,
  });
  postMessage({kind:"ready"});
}

start().catch(() => postMessage({kind:"failed"}));

self.onmessage = ({data:{bitmap, stamp, refine}}) => {
  try {
    const result = detector.detectForVideo(bitmap, stamp);
    const detail=refine && result.landmarks.length ? upright(bitmap,result.landmarks[0]) : null;
    postMessage({kind:"observation",stamp,hands:result.landmarks,world:result.worldLandmarks,
      sides:result.handedness.map(([side])=>side.categoryName==="Right" ? side.score : 1-side.score),
      detail},detail ? [detail.pixels.buffer] : []);
  } catch {
    postMessage({kind:"failed"});
  } finally {
    bitmap.close();
  }
};
