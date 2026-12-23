import {FilesetResolver, PoseLandmarker} from "/assets/vision_bundle.mjs";
import {observePose, headRegion} from "./support.js";

let tracker;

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
    tracker.detectForVideo(bitmap, stamp, result => {
      const segmentation = result.segmentationMasks?.[0];
      const mask = segmentation && {
        width: segmentation.width, height: segmentation.height,
        data: segmentation.getAsFloat32Array(),
      };
      const points = result.landmarks?.[0];
      const pose = observePose(points, mask, true);
      const head = headRegion(points, bitmap.width/bitmap.height);
      let person = null;
      if (mask) {
        const width = 256, height = Math.round(width * mask.height / mask.width);
        const data = new Uint8Array(width * height);
        for (let j=0; j<height; j++) {
          const row = Math.floor((j+.5)*mask.height/height) * mask.width;
          for (let i=0; i<width; i++) {
            data[j*width+i] = 255 * mask.data[row+Math.floor((i+.5)*mask.width/width)];
          }
        }
        person = {width, height, data};
      }
      postMessage({kind: "observation", stamp, sequence, pose, person, head});
    });
  } catch (error) {
    postMessage({kind: "failed", message: String(error).slice(0, 200)});
  } finally {
    bitmap.close();
  }
};
