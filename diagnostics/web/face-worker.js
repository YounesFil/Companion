import {FilesetResolver, FaceDetector} from "/assets/vision_bundle.mjs";

const files = await FilesetResolver.forVisionTasks("/assets", true);
const faces = await FaceDetector.createFromOptions(files, {
  baseOptions: {modelAssetPath: "/assets/blaze_face_short_range.tflite", delegate: "CPU"},
  runningMode: "IMAGE",
});

const tile=new OffscreenCanvas(192,192);
const ctx=tile.getContext("2d");

self.onmessage = ({data: {bitmap, scanTiles=true}}) => {
  try {
    const boxes=faces.detect(bitmap).detections.map(d=>d.boundingBox);
    // The short-range model shrinks distant faces below its useful scale.
    // Skip the second pass when a nearby person already fills the view.
    const {width,height}=bitmap;
    if (scanTiles && !boxes.some(b=>b.width>.2*width)) {
      const size=Math.ceil(.64*Math.max(width,height));
      const offsets=n=>n<=size ? [(n-size)/2] : [0,n-size];
      for (const x of offsets(width)) for (const y of offsets(height)) {
        ctx.clearRect(0,0,192,192);
        ctx.drawImage(bitmap,x,y,size,size,0,0,192,192);
        const k=size/192;
        for (const {boundingBox:b} of faces.detect(tile).detections) {
          if (b.originX<2 || b.originY<2 || b.originX+b.width>190 || b.originY+b.height>190) continue;
          boxes.push({originX:x+k*b.originX,originY:y+k*b.originY,width:k*b.width,height:k*b.height});
        }
      }
    }
    postMessage(boxes);
  } finally {
    bitmap.close();
  }
};
postMessage("ready");
