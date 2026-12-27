import {FilesetResolver, FaceDetector} from "/assets/vision_bundle.mjs";

const files = await FilesetResolver.forVisionTasks("/assets", true);
const faces = await FaceDetector.createFromOptions(files, {
  baseOptions: {modelAssetPath: "/assets/blaze_face_short_range.tflite", delegate: "CPU"},
  runningMode: "VIDEO",
});

self.onmessage = ({data: {bitmap, stamp}}) => {
  try {
    const result = faces.detectForVideo(bitmap, stamp);
    postMessage(result.detections.map(d => d.boundingBox));
  } finally {
    bitmap.close();
  }
};
postMessage("ready");
