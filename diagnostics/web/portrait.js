// Video is only sampled at the input boundary. The composited scene is never
// fed back into inference. No queued ImageBitmaps or rolling frame history.
// Compare the same small shoulder region at the original pose timestamp
// and at video rate. Both a visible edge and local texture are required.
export function shoulderSample(image, patch) {
  if (!image || !patch) return null;
  const {width, height, data}=image;
  const values=[];
  let above=0, below=0, squares=0;
  const cx=Math.round(patch.x*width);
  for (let j=-3;j<8;j++) {
    for (let i=-6;i<=6;i++) {
      const x=cx+i, y=Math.round((patch.y+patch.slope*i/width)*height)+j;
      if (x<0 || x>=width || y<0 || y>=height) return null;
      const k=4*(y*width+x);
      const v=(data[k]+2*data[k+1]+data[k+2])*.25;
      values.push(v);
      if (j<0) above+=v/39;
      if (j>=1) {
        below+=v/91;
        squares+=v*v/91;
      }
    }
  }
  if (Math.abs(above-below)<14 || squares-below*below<49) return null;
  return values;
}

export function unchanged(a,b) {
  if (!a || !b || a.length!==b.length) return false;
  let delta=0, changed=0;
  for (let i=0;i<a.length;i++) {
    const d=Math.abs(a[i]-b[i]);
    delta+=d;
    if (d>22) changed++;
  }
  return delta < 7*a.length && changed < .08*a.length;
}

// Estimate translation relative to the most recent segmented frame. The
// zero-motion prior breaks ties along a textureless straight edge. Never
// chain matches across frames, which would integrate drift during occlusion.
export function followEdge(source, image, patch) {
  if (!source || !patch || source.width!==image.width || source.height!==image.height) return null;
  const {width:w,height:h}=image;
  const x=Math.round(w*patch.x), y=Math.round(h*patch.y);
  if (x<13 || x>=w-13 || y<11 || y>=h-11) return null;
  const gray=(data,i)=>(data[i]+2*data[i+1]+data[i+2])*.25;
  const samples=[];
  let contrast=0;
  for (let i=-7;i<=7;i++) {
    const k=4*((y+Math.round(i*patch.slope*h/w))*w+x+i);
    contrast+=Math.abs(gray(source.data,k-12*w)-gray(source.data,k+12*w));
    for (let j=-4;j<=4;j+=2) {
      const index=k+4*w*j;
      samples.push([index,gray(source.data,index)]);
    }
  }
  if (contrast<15*13) return null;
  const costs=new Float32Array(63);
  let best=13, match=null;
  for (let v=-3;v<=3;v++) for (let u=-4;u<=4;u++) {
    let cost=.65*(Math.abs(u)+Math.abs(v));
    const offset=4*(v*w+u);
    for (const [i,value] of samples) {
      cost+=Math.abs(value-gray(image.data,i+offset))/samples.length;
    }
    costs[(v+3)*9+u+4]=cost;
    if (cost<best) {
      best=cost;
      match={u,v};
    }
  }
  if (!match) return null;
  // Subpixel minimum of the local photometric error. A discrete winner
  // alone moves the rendered foot by a full tracking texel at a time.
  const {u,v}=match,k=(v+3)*9+u+4;
  const refine=step=>{
    if (best===.65*(Math.abs(u)+Math.abs(v))) return 0;
    const left=costs[k-step],right=costs[k+step];
    const curvature=left+right-2*costs[k];
    return curvature>0 ? .5*(left-right)/curvature : 0;
  };
  return {x:patch.x+(u+(Math.abs(u)<4 ? refine(1) : 0))/w,
    y:patch.y+(v+(Math.abs(v)<3 ? refine(9) : 0))/h};
}

export class Portrait {
  constructor(onPose, onStatus, onLight, confirm) {
    this.confirm = confirm;
    this.onPose = onPose;
    this.onStatus = onStatus;
    this.onLight = onLight;
    this.image = new OffscreenCanvas(512, 288);
    this.context = this.image.getContext("2d", {alpha: false});
    this.witness = new OffscreenCanvas(240,135).getContext("2d", {willReadFrequently:true});
    this.tiles = new OffscreenCanvas(12, 8);
    this.tileContext = this.tiles.getContext("2d", {willReadFrequently: true});
    this.reset();
  }

  reset() {
    this.worker?.terminate();
    this.worker = null;
    this.ready = this.busy = false;
    this.witness.canvas.width=240;
    this.latest=this.pending=this.reference=this.patch=this.anchor=null;
    this.lastLight = this.lastFrame = -Infinity;
    this.sequence = 0;
    this.latency = this.interval = 0;
    this.inputWidth = this.image.width = 512;
    this.tiles.width = 12;
    clearTimeout(this.timeout);
  }

  start() {
    this.reset();
    this.onStatus("Starting tracker");
    const worker = new Worker("/vision-worker.js", {type: "module"});
    this.worker = worker;
    const fail = reason => {
      if (worker !== this.worker) return;
      console.warn("Pose tracker unavailable", reason);
      this.reset();
      this.onStatus("Pose offline");
    };
    this.timeout = setTimeout(() => fail("Initialization timeout"), 15000);
    worker.onerror = event => fail(event.message);
    worker.onmessage = ({data}) => {
      if (worker !== this.worker) return;
      clearTimeout(this.timeout);
      if (data.kind === "ready") {
        this.ready = true;
        this.onStatus("Tracker ready");
      } else if (data.kind === "observation") {
        this.busy = false;
        const age = Math.max(0,performance.now()-data.stamp);
        this.latency = this.latency ? .82*this.latency + .18*age : age;
        // Compare observations at their capture times. A newer display
        // frame must never be used as the source of a delayed pose fit.
        const witness=this.anchor && this.pending && this.patch ?
          followEdge(this.anchor,this.pending,this.patch) : null;
        this.patch=this.onPose(data.pose, data.stamp, data.person, data.head, data.heads, witness);
        this.anchor=this.patch && this.pending;
        this.reference=shoulderSample(this.pending,this.patch);
        this.pending=null;
        // Reconcile a delayed pose immediately with the newest frame.
        if (this.anchor && this.latest?.stamp>data.stamp)
          this.verify(this.latest.image,this.latest.stamp);
      } else fail(data.message);
    };
  }

  verify(snapshot,stamp) {
    const still=unchanged(this.reference,shoulderSample(snapshot,this.patch));
    this.confirm(stamp,still ? this.patch : followEdge(this.anchor,snapshot,this.patch));
  }

  sample(video, width, height, stamp) {
    if (stamp - this.lastLight >= 130) {
      this.lastLight = stamp;
      this.tileContext.drawImage(video, 0, 0, 12, 8);
      const pixels = this.tileContext.getImageData(0, 0, 12, 8).data;
      let left = 0, right = 0, warmth = 0;
      for (let i = 0; i < 96; i++) {
        const p = i*4;
        const light = (.21*pixels[p] + .72*pixels[p+1] + .07*pixels[p+2]) / 255;
        if (i % 12 < 6) left += light / 48;
        else right += light / 48;
        warmth += (pixels[p] - pixels[p+2]) / (255*96);
      }
      this.onLight({level: (left+right)/2, direction: right-left, warmth});
    }
    if (!this.ready) return;
    const witnessHeight=Math.round(240*height/width);
    if (this.witness.canvas.height!==witnessHeight) this.witness.canvas.height=witnessHeight;
    this.witness.drawImage(video,0,0,240,witnessHeight);
    const snapshot=this.witness.getImageData(0,0,240,witnessHeight);
    this.latest={image:snapshot,stamp};
    if (this.anchor) this.verify(snapshot,stamp);
    if (this.busy || stamp-this.lastFrame<21) return;
    this.pending=snapshot;
    const gap = stamp-this.lastFrame;
    if (gap>0 && gap<500) this.interval=this.interval ? .85*this.interval+.15*gap : gap;
    this.lastFrame = stamp;
    this.busy = true;
    // Once overloaded, keep the cheaper crop until the next camera start.
    if (this.sequence>8 && this.latency>36) this.inputWidth=384;
    const w=this.inputWidth, h=Math.round(w*height/width);
    if (this.image.width !== w) this.image.width=w;
    if (this.image.height !== h) this.image.height = h;
    this.context.drawImage(video, 0, 0, w, h);
    const bitmap = this.image.transferToImageBitmap();
    this.worker.postMessage({bitmap, stamp, scanTiles:this.scanTiles, sequence: ++this.sequence}, [bitmap]);
    this.timeout = setTimeout(() => {
      this.reset();
      this.onStatus("Pose offline");
    }, 4500);
  }
}

// User gesture required. An obsolete permission response must never re-open
// a camera after cancellation or a tab switch.
export class BrowserFeed {
  constructor(video, onFrame, onError, acquire = navigator.mediaDevices?.getUserMedia?.bind(navigator.mediaDevices)) {
    this.acquire = acquire;
    this.video = video;
    this.onFrame = onFrame;
    this.onError = onError;
    this.revision = 0;
  }

  stop() {
    this.revision++;
    clearTimeout(this.limit);
    if (this.callback) this.video.cancelVideoFrameCallback(this.callback);
    this.stream?.getTracks().forEach(track => track.stop());
    this.stream = null;
    this.video.srcObject = null;
  }

  async start() {
    this.stop();
    const key = this.revision;
    const active = () => key === this.revision && !document.hidden;
    const fail = message => {
      if (!active()) return;
      this.stop();
      this.onError(message);
    };
    try {
      if (!this.acquire || !this.video.requestVideoFrameCallback) {
        fail("This browser cannot access a camera here. Try Windows capture.");
        return;
      }
      const stream = await this.acquire({
        video: {width: {ideal: 1280}, height: {ideal: 720}, frameRate: {ideal: 30}},
        audio: false,
      });
      if (!active()) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      this.stream = stream;
      stream.getVideoTracks()[0].onended = () => fail("Camera disconnected.");
      this.limit = setTimeout(() => fail("No video arrived. Try Windows capture."), 8000);
      this.video.srcObject = stream;
      await this.video.play();
      const read = (now, info) => {
        if (!active()) return;
        clearTimeout(this.limit);
        this.limit = setTimeout(() => fail("Camera stopped sending frames."), 4500);
        this.onFrame(this.video, this.video.videoWidth, this.video.videoHeight, now, info.presentedFrames);
        this.callback = this.video.requestVideoFrameCallback(read);
      };
      if (active()) this.callback = this.video.requestVideoFrameCallback(read);
    } catch (error) {
      const reasons = {
        NotAllowedError: "Camera access was declined. Allow camera access for this site to try again.",
        NotFoundError: "No camera was found. Check the device connection.",
        NotReadableError: "Camera unavailable. Stop other previews or try Windows capture.",
      };
      fail(reasons[error.name] || "Browser capture failed. Try Windows capture.");
    }
  }
}

// Alternate input for browsers without camera support. Same exclusive lease as
// the raw diagnostics page, with explicit start and a single in-flight request.
export class WindowsFeed {
  constructor(canvas, post, onFrame, onError) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.post = post;
    this.onFrame = onFrame;
    this.onError = onError;
    this.revision = 0;
  }

  stop() {
    this.revision++;
    if (this.generation) {
      this.post("stop", {generation: this.generation}, true).catch(() => {});
    }
    this.generation = null;
    this.canvas.width = 1;
  }

  async start() {
    this.stop();
    const key = this.revision;
    try {
      const response = await this.post("start", {device: 0});
      const {generation} = await response.json();
      if (key !== this.revision || document.hidden) {
        await this.post("stop", {generation}, true);
        return;
      }
      this.generation = generation;
      let after = -1;
      while (key === this.revision) {
        const frame = await this.post("live", {generation, after});
        if (frame.status === 204) {
          await new Promise(resolve => setTimeout(resolve, 12));
          continue;
        }
        const meta = JSON.parse(frame.headers.get("X-Frame"));
        const bitmap = await createImageBitmap(await frame.blob());
        try {
          if (key !== this.revision || document.hidden) return;
          after = meta.index;
          if (this.canvas.width !== meta.width || this.canvas.height !== meta.height) {
            this.canvas.width = meta.width;
            this.canvas.height = meta.height;
          }
          this.ctx.drawImage(bitmap, 0, 0);
          this.onFrame(this.canvas, meta.width, meta.height, performance.now(), after, meta.backend);
        } finally {
          bitmap.close();
        }
      }
    } catch (error) {
      if (key !== this.revision) return;
      this.stop();
      this.onError(error.message);
    }
  }
}
