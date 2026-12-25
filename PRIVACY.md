# Camera privacy and data flow

The Companion application uses local inference. It makes no external inference request and includes no remote analytics. The browser connects to the launch-specific loopback service. The page limits network connections to its own origin. A local process with access to the same machine remains in the trust boundary.

| Stage | Processing and transport |
| --- | --- |
| Input | Video starts on a user gesture. Browser mode requests video only. Windows mode reads device 0 in Python and serves JPEG previews over local HTTP. The capture lab uses its own native capture controls. |
| Browser | MediaPipe workers estimate landmarks and a person mask. Thumbnail, motion, texture and light checks use the raw input. WebGL draws a transparent creature layer. |
| Depth | Reduced raw RGBA samples, normally up to 352 pixels on the longest side, travel to /depth on 127.0.0.1. Python runs Depth Anything V2 Small locally on CPU. |
| Visual review | A canvas combines the camera and glider only. The browser buffers up to three recent composites, up to 352 pixels on the long side, in working memory. It sends these frames in time order, the contact mode and optional palm coordinates to /review on this PC. Python passes the images as in-memory JPEGs with a fixed question to an authenticated, offline llama.cpp process on a separate loopback port. These are pictures of the scene, including anything visible in the camera. The images exclude the browser UI and desktop. |
| Fallback | If GPU review fails, /interpret accepts a reduced raw frame for local SmolVLM instead. No cloud fallback exists. |
| Retention | The app keeps recent pixels and derived geometry in working memory. Stop, hide or leave the page to release input and invalidate pending results. Already submitted work can finish. The model process normally exits around 36 seconds after its last request or with orderly server shutdown. An abnormal termination may leave a process alive. Buffers and GPU allocations are not securely erased. |
| Persistence | No video, screenshots, audio, raw prompts, visual labels, model answers or identity records are written by the live feature. Remember interactions is opt-in. The browser stores a bounded numeric history of manual requests and learned preferences until cleared. Reset clears the active and saved history for this origin. Local storage is readable to other scripts on the same origin and people with access to that browser profile. |

The server uses local HTTP, host and origin checks, a page capability and no-store responses. Model downloads and optional public test fixtures contact outside hosts during explicit setup or testing. No user media is included. This assessment covers the application code and a local listener check. It excludes independent browser extensions, screen sharing, other software, OS paging, diagnostics and crash dumps. It is not a packet-level audit.

Review [camera acquisition](diagnostics/web/portrait.js), [sampling](diagnostics/web/senses.js), [server](diagnostics/workbench.py), [GPU helper](companion/reviewer.py) and [persistence](diagnostics/web/stage.js).

While the creature is on a surface, depth requests include the normalized position and relative depth of its current footprint in the local X-Footprint header. The server can reserve a result slot for a nearby measured patch. The browser keeps the last inspected position with short-lived goal outcomes in scene memory. These values are excluded from saved interaction history.

The spatial controller keeps region bounds and temporary IDs in browser memory for association across frames. It excludes observations older than two seconds from matching. Camera cuts and session resets discard the map. The interaction history does not store these regions or Hide requests.

The experimental service on port 8766 also receives a temporary view identifier and one normalized hand, object or head region along with the reduced camera frame over loopback. Its streaming depth and segmentation features are held in process memory. A new view or a two-second idle timer invalidates history after any active inference. Model weights and reserved GPU allocations may remain until the service exits. No visual history is written to disk by this service. Browser permissions and preferences are per origin.

The local reviewer returns coarse people counts, activity and object categories, a grid cell and a relationship from the same sampled sequence. Recent palm positions, motion estimates, segmentation and these scene cues remain in working memory. The application does not enroll faces or save this information in interaction history.

On 8766 the browser may send an upright 224 × 224 hand crop, including surrounding pixels, to /articulation on the same loopback server. A local CUDA model returns joint estimates. Neither the crop nor the sequence is written to interaction history. Stopping capture discards the browser sequence. In-flight work may finish.

The experimental hybrid preview on 8767 uses the same local image and hand inputs as 8766. The optional geometry worker keeps a bounded attention cache, the latest tracking grayscale image, depth and relative camera geometry in RAM and GPU memory. The browser receives sparse 3D samples, estimated camera pose and focal lengths, tracking quality, tracked locations and a potential support on the same loopback connection. Scene changes and the existing two-second server idle timeout invalidate the working map. Model weights may remain resident. Stop the server to release them. The browser keeps recent target preferences only for the current scene. No room map or learned site preferences enter saved history.

The public playback server on 18771 has its own process and no physical camera driver. It disables browser camera and microphone permissions. Its clip selector plays local test fixtures only. Close playback before switching to live video to avoid GPU contention.

With optional YOLOX weights present, the temporal and spatial previews also send a reduced raw frame to the local /objects endpoint at most once per 160 ms of input. The local detector returns bounding boxes, categories, confidence scores and coarse colour histograms of object interiors. Histograms help match returning objects across gaps shorter than two seconds. Person detections are discarded. Transient category and motion tracks are held in browser memory. They are excluded from saved preferences. This detector does not require an external service.
