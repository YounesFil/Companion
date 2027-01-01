# Companion setup and diagnostics

Use this guide to run the camera view, check tracking and reproduce the diagnostics. The baseline setup is separate from the optional CUDA experiments. The benchmark clips, historical builds and model weights must be supplied separately.

## Run on Windows

After [preparing the environment](#reproduce-the-environment), run the following from the repository root.

```powershell
..\.venv\Scripts\python.exe -B -m diagnostics.workbench --open
```

Open [Live view](http://127.0.0.1:8765/) while the process is running. Use the power icon to end the server or press Ctrl+C in the launch window. Stop any direct browser cameras in other tabs separately. Closing a preview tab stops its camera session and leaves the server available. To use another loopback port, add `--port 8766`.

## Meet the glider

- Start on the island. Move the pointer to direct its gaze or click a point to send it flying. Try **Come here**, **Spin** and **Fly**. Choose **Land** to return. In the camera view **Auto** allows the controller to look for a landing spot.
- Choose **Inspect** and drag horizontally to examine the body and folding wings. **Done** returns to normal scale. The corner icon enters fullscreen.
- Press **Start camera** and grant video access for this site. Stop other previews first. The default path requests video only through the browser. If it fails, use the arrow beside Start, select **Windows capture**, then explicitly start that source. It uses Python device 0 and the native driver path below. The app never switches from a rejected browser permission to a native device automatically.
- A visible raised wrist can attract attention. Bring a hand near the glider to prompt a dodge. A stable, unobstructed shoulder can attract a landing. A tight crop, occlusion or outdated result keeps it airborne. The pose and person mask are approximate. Hair, clothing and overlapping limbs can still produce false support.
- **Stop camera**, switching tabs or leaving the page releases this preview. The first frame after a new start resets tracking. Both camera paths send reduced raw images and occasional composites to this computer’s loopback server for analysis. Full-resolution browser video stays in the page. The Windows preview travels from Python to the page over loopback. No microphone, recording or remote model is used.

### Perching and interaction history

- **Automatic** scores available shoulders, hand supports and surface candidates. Choose **Surface only** to test an unobstructed surface in the lower part of the frame. Brighter areas in the small map are relatively closer. An amber rectangle is under consideration. A green rectangle means the controller can attempt a landing. The glider may still take its own trips. **Fly** disables landing.
- Pass an open hand in front of the glider. The tracker masks individual fingers and the palm. A wrist close to the character can also trigger a dodge. Very fast motion, crossed fingers, covered hands and distant overlaps can be ambiguous.
- Observe the visible mood, focus, energy, curiosity, trust and favorite. Repeated interactions change the weights of future decisions. **Remember interactions** is off initially. It saves the last 24 deliberate requests as event codes, bounded counts, learned affinities, preferences and interaction trust in local browser storage. It is specific to the current browser and origin. Camera-derived changes to mood or trust stay transient. Older six-value records are ignored and cleared on save or reset. Clear the checkbox to erase the saved copy. **Reset** also resets the active character. There is no saved video, transcript or identity.
- The scene label shows a tentative interpretation and sometimes an action to consider. A separate local controller can ignore a proposal, become accustomed to repeated cues, respond to motion or rest. Qwen assesses the setting, focus, next action and possible contact errors. [Camera privacy and local inference](PRIVACY.md) explains the data flow. There is no open conversation or instruction following in this version.

### How the glider selects a target

The browser compares small regions in successive frames. Motion near a hand or a detected object reinforces that target. Motion elsewhere can form a temporary target even if the detector has no name for it. The controller also considers the tracked person, nearby shapes in the depth map and, in the hybrid build, groups of tracked points.

A target can draw the glider's gaze without starting a flight. For travel the controller searches for a clear viewing position, checks the cost of reaching it and compares it with other eligible goals. A detour can keep an investigation active. After arriving, the glider may try another viewing angle if the target is steady and the path remains clear. This uses projected positions and approximate depth. It can miss obstructions and mistake camera movement for object movement.

### Reading live diagnostics

Render fps measures drawing. Pose ms estimates sampling-to-result time, Hz measures submission rate, and Room ms measures a single depth request including transport. They exclude sensor latency. **Tracker ready** means the pose graph ran a warmup. **Pose offline** leaves flight and other independent features available. A first model load can take longer. Slow frames defer scene interpretation and reduce depth and hand frequency. Restart the preview if a first load stalls.

The desk detector fits a finite receding patch in relative inverse depth. A smooth floor can resemble a tabletop, and textured surfaces can be rejected. Its score measures geometry. It cannot verify load-bearing capacity, physical units or a particular object. At a shoulder, contour fitting and a short-lived texture check can still slide on clothing. The compositor applies approximate lighting, local grain, motion blur and shadow receivers to the virtual layer. Uncertain pixels can be misordered, especially away from a landing site. The live view does not provide voice or video-call output.

## Capture lab

Open [Capture lab](http://127.0.0.1:8765/lab) to inspect raw input or replay test scenes. **Live companion** returns to the glider.

### Inspect a generated frame

1. Choose **Ball bounce**. Pause shortly before the first impact. Step between frames 13 and 14 and watch the impact count. Each step is 1/30 s. Changing speed changes playback only.
2. Click a point on the platform. Compare **Color** and **Depth**. The readout gives the original RGB triplet and axial distance before preview compression. The background and decorative lip have no depth. The false-color scale stays fixed between 1.8 and 4.0 m.
3. Choose **Remove platform**. At frame 60 the surface disappears. At 61 the ball is falling. **Roll off edge** crosses the platform boundary between frames 67 and 68. In both tests negative height means the ball's base is below the former support level.
4. Choose **Timing chart** to compare the visible digits with the Frame ID. Its moving bar is tied to that same index.

| Key | Action |
| --- | --- |
| Space | Pause or resume |
| Left or right | Step backward or forward |
| R | Return to frame zero |
| D | Switch between color and depth |
| F | Enter or exit fullscreen |
| Escape | Clear a pixel sample or leave fullscreen |

The keyboard button shows the controls. Focus on a slider or selection field gives that field priority.

### Inspect in 3D

**Open in Rerun** opens the complete selected test loop in another tab. The viewer has its own playhead. Select the **frame** timeline to match an exact ID or **simulation** for elapsed seconds. Drag in **Visible samples** to orbit and scroll to zoom. The two image panes retain the source viewpoint.

The local [exporter](diagnostics/inspection.py) samples the same motion at 320 × 180 and back-projects every second pixel in each direction when depth is positive. A hole behind the ball represents missing evidence. The pale outline and orange center are reference geometry. The viewer has its own depth palette. Traces contain only generated samples. Regenerate them after changing motion, projection, palettes or geometry. If the optional files are absent the control is hidden.

### Inspect the raw webcam

Select **Webcam**, choose a device index (usually 0), then press **Start camera**. OpenCV tries DirectShow. On an early failure or a first-frame delay of 3.5 seconds, an active preview can retry with Media Foundation under the same ten-second opening deadline. These backends may assign the same index to different devices. No driver switch occurs after publishing a frame. The request is 1280 × 720 at 30 fps. Read the returned size and observed rate from the inspector. If opening fails, check Windows desktop camera access, close other camera applications or try another device number.

**Stop camera**, switching inputs, hiding the tab or closing the page clears the preview and requests release. After five seconds without a poll the server revokes the lease independently. Driver shutdown has a bounded grace period. Only one tab owns native capture. A second tab cannot consume that stream through the normal controls. There is no automatic reconnect, microphone capture, rolling buffer, upload or camera export.

The development server binds only to 127.0.0.1 and expects an exact local origin and a launch-specific capability on control requests. It trusts processes on this computer. Keep it local. Browser previews are JPEG quality 92, unmirrored. Use the raw arrays in Python for numerical tests.

### Reading lab measurements

| Value | Definition |
| --- | --- |
| Frame ID | Camera read index since opening, or repeatable fixture index 0–119. Hover for the stream generation. |
| Simulation time | Exact sample time from the fixture index, independent of wall time. |
| Since first arrival | Time since the first successful camera read. Hover for the monotonic reading in nanoseconds. Sensor exposure time is unknown. |
| Capture rate | Rate over up to 30 observed read intervals. Driver-internal losses cannot be counted here. |
| Preview rate | Completed canvas draws over up to 30 intervals. Display scanout is excluded. |
| Preview skips | IDs bypassed by a slow consumer or missed playback ticks. Deliberate seeks do not count. |
| Age at fetch | Interval from a successful read to retrieval by the preview handler. |
| Request to draw | Browser request through JPEG decoding and canvas drawing. Hover for server preparation time. Neither measure gives sensor-to-screen latency. |

## Reproduce the environment

Windows x64, CPython 3.12.10. For a clean checkout with no existing environment, run these commands from this directory. The depth requirements include the base capture environment and the CPU runtime shared by both neural models. Asset preparation adds the live view. Use Node 24 for the JavaScript tests.

```powershell
py -3.12 -m venv ..\.venv
..\.venv\Scripts\python.exe -I -m pip install --only-binary=:all: --require-hashes -r requirements-depth-win-py312.txt
..\.venv\Scripts\python.exe -B -m diagnostics.assets
..\.venv\Scripts\python.exe -B -m diagnostics.depth_setup
..\.venv\Scripts\python.exe -B -m diagnostics.mind_setup
..\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
node --test tests/*.test.mjs
```

[Asset preparation](diagnostics/assets.py) verifies the Three.js 0.180.0 and MediaPipe Tasks Vision 1.5.0 archives plus the Lite pose and hand landmark tasks. Run with `--offline` to use cached sources only. Keep the MIT and Apache license texts in the environment. Use a recent browser with WebGL 2, WebAssembly, OffscreenCanvas and video frame callbacks.

[Depth setup](diagnostics/depth_setup.py) retrieves the pinned [Depth Anything V2 Small conversion](https://huggingface.co/onnx-community/depth-anything-v2-small). [Interpreter setup](diagnostics/mind_setup.py) retrieves three quantized [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) graphs. Both weight sets are Apache-2.0. Use `--verify-only` with each setup command for an offline integrity check. Keep upstream notices and license terms with any permitted redistribution. Setup requires internet access on an empty cache. Startup and inference are offline. Neither weights nor browser libraries belong in source control.

### Optional local GPU review

From the repository root, run `..\.venv\Scripts\python.exe -B -m diagnostics.gpu_setup` once on Windows x64 with an NVIDIA CUDA-compatible driver. Stop the app before replacing runtime files. Use `--verify-only` to check the cached archives and weights without extraction. [The manifest](diagnostics/gpu_setup.py) pins the [llama.cpp b13502 Windows CUDA 12.4 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13502) and [Qwen3-VL-4B-Instruct GGUF](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF) Q4_K_M plus its Q8_0 projector. Preserve the upstream llama.cpp MIT, Qwen Apache-2.0, bundled notices and NVIDIA runtime terms. These machine-local artifacts are excluded from the application.

When camera mode starts, Qwen loads on demand. The Room panel shows the active model. A failed GPU request selects local SmolVLM for the session. Empty or ambiguous areas stay eligible for flight. A surface must pass geometric checks regardless of its label. The current contact estimator favors visible, relatively planar regions. It cannot model the compliance of bedding.

### Browser verification

For browser integration testing run `..\.venv\Scripts\python.exe -B -m tests.browser_fixture` and open http://127.0.0.1:18768/. It injects a generated stream and an alternate chart driver. Add `--public-sample` to load public MediaPipe test photographs into memory and alternate a moving portrait with a blank interval. At the test server only, append `?hands` to see the hand sample or `?desk` to use a generated table. Do not use that option for offline tests. Use `?gap` for a deliberate 30% vertical render error during a generated landing. The projection check should immediately correct the feet. The main server exposes no fixture photo endpoint.

For optional spatial inspection, use the additional [locked dependencies](requirements-rerun-win-py312.txt). The preparation command checks the SDK's bundled web assets, generates three local traces and reads back every dynamic frame ID. It writes to the environment's `companion-viewer` folder. No hosted viewer or CLI is required.

```powershell
..\.venv\Scripts\python.exe -I -m pip install --only-binary=:all: --require-hashes -r requirements-rerun-win-py312.txt
..\.venv\Scripts\python.exe -I -m pip check
..\.venv\Scripts\python.exe -B -m diagnostics.inspection
```

## Code map

- [Portrait input](diagnostics/web/portrait.js) and [pose worker](diagnostics/web/vision-worker.js) feed a [support fitter](diagnostics/web/support.js). [Attention](diagnostics/web/mind.js) initiates actions. [Flight](diagnostics/web/flight.js) handles approach, release and steering. [Rig](diagnostics/web/glider.js) and [scene](diagnostics/web/habitat.js) render one three-dimensional pose per draw.

- [Local processing](diagnostics/web/senses.js) schedules [relative depth](companion/room.py), [scene interpretation](companion/interpreter.py) and [hand landmarks](diagnostics/web/hand-worker.js). [Foreground masks](diagnostics/web/room.js) combine near-object evidence and [finger geometry](diagnostics/web/hands.js). [Camera matching](diagnostics/web/optics.js) estimates the properties of the raw stream.
- [Frame](companion/frames.py) carries a read-only RGB array, generation, index, timestamp and clock type. [Capture](companion/capture.py) owns a single latest-frame slot and an isolated driver process.
- [Motion](diagnostics/motion.py) resolves free fall and impacts analytically. Tangential braking is prescribed after bounces. Edge release occurs at the center crossing. It does not model rim impacts or frictional spin.
- [Studio](diagnostics/studio.py) intersects pinhole rays with a sphere and a finite plane. Shadow softness and the sky are illustration choices. [Workbench](diagnostics/workbench.py) exposes the inputs to the [browser](diagnostics/web/index.html) without importing the Rerun SDK.
- [Tests](tests/test_capture.py) inject substitutes for all camera checks. [HTTP checks](tests/test_workbench.py) run on private ephemeral loopback ports.

## Six-frame geometry diagnostic

Run `..\.venv\Scripts\python.exe -B -m diagnostics.replay contact.png` with a new output name if needed.

The six panels show a level support, a rotated support, a near occluder, the same occluder farther away, removal of the support and a late result from a previous camera view. The last two display the same free-space pose because the rejected result must leave the contact state unchanged. The diagnostic uses a fixed airborne probe. It does not simulate flight.

### Geometry interfaces

[Projection](companion/camera.py) uses pixel-center coordinates with X right, Y down and Z forward in meters. [Depth ordering](companion/occlusion.py) needs same-frame, same-grid axial depths. A positive finite sample marks coverage. Uncertain ordering remains distinct from a missing creature pixel.

[Contact](companion/contact.py) handles one support track at a time. Each frame advances a monotonic clock. An absent observation allows a short gap. An observation explicitly missing the tracked patch releases both feet. Each new view must reset the generation. A fresh landing is always explicit. The enclosing system must supply the patch, motion, uncertainty and observation times.

The [diagnostic](diagnostics/replay.py) produces known inputs. The [tests](tests/test_replay.py) compare material positions with independent projection calculations and exercise opposite depth orders. These checks establish geometry behavior under exact inputs. They do not establish webcam accuracy, lighting quality or real-time throughput.

## Quiet flight and cover

In the live view the glider can watch a raised hand without flying toward it. A missed support sample can still end contact. It hovers nearby while checking again. The island retains its demonstration pacing.

In Room, **Hide** becomes available when a stable foreground region appears large enough. Try a large opaque upright book away from your face. **Seeking cover** means an approach is in progress. **Behind cover** requires the current mask to cover at least 58 of 63 projected body samples. Choose **Come out** to end the attempt early. A missing target, a failed approach or a ten-second limit also ends it. The sampled core excludes wing tips.

The local map tracks up to twelve regions by proximity and size. Only recent, repeated observations can steer the glider. Objects can merge or swap IDs. A camera cut discards the map. This is relative geometry within a view, without metric room reconstruction or persistent object recognition.

## Experimental CUDA preview

Use the first command below from the repository root. Use one camera page at a time. The CPU reference remains at port 8765. Preview preferences and permissions are separate on 8766. In Room, VDA indicates streaming depth. SAM + VDA indicates a prompt was submitted. A rejected mask can still leave depth unchanged. Allow startup time on the first request. The preview falls back to CPU depth after a request failure.

```powershell
..\.venv\Scripts\python.exe -B -m diagnostics.workbench --port 8766 --temporal --open
..\.venv\Scripts\python.exe -B -m diagnostics.temporal_bench --size 294 --padding 0.03
..\.venv\Scripts\python.exe -B -m diagnostics.temporal_bench --service
```

Use a separate terminal for benchmarks. Stop capture before --service because the replay replaces the active view history. The prepared Windows environment requires the optional `../.venv/temporal` runtime. SAM 2.1 Tiny by Meta and Video Depth Anything Small by ByteDance and collaborators run locally. Upstream materials remain outside this application.

## Crossing and scene diagnostics

The temporal preview on 8766 returns a packed silhouette after the raw depth bytes when X-Depth includes a layer name. The browser registers recent hand and object silhouettes against the current thumbnail. The reference on 8765 omits this extra data. Reload existing pages after server restart.

From the repository root, run the following with the prepared public fixtures and CUDA runtime. The output separates silhouette intersection over union, missed near occlusion, false distant occlusion and spill outside the hand. The controlled sequence changes depth order without a corresponding change in appearance.

```powershell
..\.venv\Scripts\python.exe -B -m diagnostics.crossings
```

The local scene reviewer estimates people count, activity, a visible object and a coarse image region and relationship. Question marks indicate activity hypotheses. Repeated observations can influence quiet time and gaze. The preview cannot infer exact physical distance from a single image.

## Hand interaction

Reload the live view with Automatic perching and Auto flight. An open, stable palm with enough visible footprint can compete with the current support. The hand status changes to Open support while the geometry is plausible. Palm ready indicates a stable candidate. On palm means the controller accepted a hand as a support. It cannot verify physical contact. A rest preference, close obstacles, lost landmarks or rapid changes can prevent a transfer. Lift and roll the hand gently to test following and release.

The temporal preview optionally refines the first hand with a second MediaPipe regression on CUDA. The CUDA status indicates a recent successful regression. Geometry still requires agreement before using it. Both modes use the browser skeleton. The camera should be roughly level. No calibration or user gesture command is required.

The optional benchmark is `python -B -m diagnostics.interaction_bench` from the repository root. It requires the prepared public fixtures, Qwen and the OpenCV Zoo MediaPipe hand pose conversion under `../.venv/temporal/articulation`. The additional model and Apache 2.0 license stay alongside the isolated runtime. Run `node --test tests/affordance.test.mjs` for generated interaction checks.

## Continuous video evaluation on Windows

Run from this directory with the existing local model setup. The comparison requires the local fixture cache outside this application. No video files are bundled. Both comparison pages prohibit browser camera and microphone access and use a fake native driver.

```powershell
..\.venv\Scripts\python.exe -B -m tests.video_replay --gpu --compare
```

Open [updated playback](http://127.0.0.1:18769/?clip=vidyo) or [original playback](http://127.0.0.1:18770/?clip=vidyo). Press **Play public clip**. Switch builds with the header link. Keep one playback active. The services share local inference resources. Use Ctrl+C in the launching terminal to stop both.

For command-line measurement, run `..\.venv\Scripts\python.exe -B -m tests.video_replay --gpu foreman johnny vidyo meeting cups vidyo3`. Add `--old` to use the frozen web source. Each test starts a separate Chrome profile, plays muted video at normal speed with looping, and emits aggregate numbers after 19.8 seconds of rendering. No camera recording or screenshots. The harness uses the Windows Chrome installation in Program Files.

The comparison requires an earlier build saved locally. A fresh checkout can run the single-build benchmark with the required fixtures. The local cache uses `../.venv/replay/d18` for the old web directory, conference WebM streams and converted Foreman CIF under `../.venv/replay` from the [Xiph test collection](https://media.xiph.org/video/derf/), plus the existing [SAM 2 gallery](https://github.com/facebookresearch/sam2/tree/main/demo/data/gallery) in the temporal checkout. Exact input names are in [the runner](tests/video_replay.py). Camera motion, occlusion order and physical support still need independent labels. A controller reporting contact does not establish correct placement.

### Measuring pipeline cost

Run from the application directory with the hybrid weights and local footage installed. Place the clip names before the list of timing lanes.

```powershell
..\.venv\Scripts\python.exe -B -m tests.video_replay --hybrid johnny --profile pose render both depth objects full
```

Each lane uses a fresh browser. The server keeps models loaded across runs. Repeat in reverse order to check for warm-up or sustained load effects. The 19.8-second window starts at live rendering and excludes model preparation. All lanes retain video decoding and the controller. The first three measure pose with the secondary face detector, WebGL drawing, then both. The depth lane adds camera sampling, hand tracking and the configured depth backend. The objects lane adds general detection. Full runs include visual review.

Times ending in `95` are milliseconds at the 95th percentile. `submit95` measures time spent submitting a draw on the browser thread. GPU completion can occur later. `depth95`, `objects95`, `scene95` and `plan95` include transport and application processing, including unsuccessful attempts. Check the corresponding counts ending in `N`. An absent timing means there were no completed samples. `age95` measures the age of the available depth estimate at display time. `depth` is seconds with any estimate. `onTime` counts pose worker responses within 100 ms, including empty detections. Compare it with `samples` and `poses`. The `profiles` count covers narrow views where landmark depth helps estimate body width but no shoulder site is offered. The `bands` count covers observations with at least one projected shoulder contour candidate. Neither establishes safe contact. `modelArrivals` counts transitions into the controller's arrival state during a model-directed pursuit. It cannot verify what the creature saw.

### Tracing an inspection

Append `?decisions=1` to the preview URL or `&decisions=1` to a replay URL with a clip. The strip below the video shows current interests, the active pursuit and the last five decisions. It clears on a scene reset. IDs refer to temporary tracks. They do not identify people across sessions.

The pose worker estimates one skeleton. With the optional YOLOX detector, a separate tracker handles up to 20 person boxes per update. It matches detections to predicted locations using overlap, scale, colour and estimated camera translation. Assignment runs in two passes. A weaker detection can support a recent confirmed trajectory but cannot start one. This follows the association idea in [ByteTrack](https://arxiv.org/abs/2110.06864) with a different motion and appearance model.

The controller aims near the upper part of each body box. It does not know the exact head location of every pedestrian. A body box alone cannot authorize a landing. Missing body tracks can retain an investigation for less than 850 ms. The creature stops following the missing target until a new observation arrives. A hand can interrupt a flight. An unfinished body inspection gets at most one attempt to replan with fresh evidence after clearance, within the original deadline.

Without recent body detections the browser falls back to head and pose observations. Up to five head regions can inform avoidance. Extra face scans run when there is no recent confirmed body and no large face. The fallback can bridge gaps shorter than 480 ms. Scene resets clear both histories. People crossing or wearing similar colours can still exchange track numbers. Fast motion and flashes can cause false resets.

### Timing and movement

The camera callback and controller use the browser's monotonic clock. Depth replies use the input frame timestamp. The browser matches body masks and hand observations to that timestamp within 90 ms. Empty observations count as evidence of loss. A new view clears these samples. The segmentation prompt gives priority to hands and selected cover. Other prompts depend on potential overlap with the glider's projected path. A fast occluder can still enter between samples.

For body tracks, the controller accounts for observed camera translation separately from the person's estimated velocity. Gaze and arrival checks use the estimated current position. Steering can lead the target by 180 ms to compensate for flight response. The combined prediction horizon is capped at 300 ms. Motion estimates cannot refresh a detection, justify contact or extend an investigation.

In `--profile` results, `inputAge95` measures time since the latest frame callback at draw submission. `firstUse95` measures the age of each newly observed depth map on its first profiled draw. `age95` includes subsequent draws using the same map. All three use milliseconds. The browser cannot measure the full interval from sensor exposure through physical display with these counters. The Windows input path starts its clock after decoding the local frame.

In a profiled replay, `personVisits` counts distinct inspections that stay within the controller’s viewpoint tolerance for half a second of video after arrival. Each draw must have a matching person observation less than 200 ms old. Gaps longer than 200 ms restart the interval. The tolerance is 0.055 image heights in projection and 0.07 relative depth units. This metric cannot verify the real person’s identity, gaze or physical distance.

The command-line profiler also returns up to 256 `decisions` entries per clip. Each entry contains elapsed milliseconds, stage, track ID and optional detail. A submitted target can receive a watch or inspect choice. A planned inspection has passed the controller's checks. A local inspection came from the controller. A redirect changes a tentative choice before launch. Launch starts travel, arrival means the controller met its viewpoint tolerance, and finish records the outcome. Missing, replaced and stale targets cannot authorize a new flight. Pending reviews cannot reroute a model-directed flight in progress.

## Spatial preview

Use the following commands from the repository root in separate sessions. Use one GPU preview at a time and stop the previous server with its power button before switching to release model memory. Startup includes SHA-256 integrity checking and model initialization. The first depth request can take tens of seconds. Look for **Hybrid** in Room before evaluating.

```powershell
$env:OMP_NUM_THREADS = "4"
$env:HF_HUB_OFFLINE = "1"
..\.venv\Scripts\python.exe -B -m diagnostics.workbench --hybrid --port 8767 --open
..\.venv\Scripts\python.exe -B -m tests.video_replay --hybrid --serve 18771
```

Open [live preview](http://127.0.0.1:8767/) or [public replay](http://127.0.0.1:18771/?clip=coffee). Keep automatic perching to allow the controller to choose targets. Open **3D room view** and adjust Orbit. Violet dots sample the last neural depth keyframe. Cyan dots have survived multiple updates. The gold point represents a proposed landing site. Fresh geometry and clearance still govern the actual landing. Replay timeline colors denote other flight in gray, contact in green and a chosen investigation in violet. Only the first 19.8 seconds contribute to its summary. A preloaded command-line comparison can be run with `-m tests.video_replay --hybrid coffee cups`. Use `--world` for StreamVGGT alone as the depth source or `--gpu` for VDA.

The experimental setup adds the official StreamVGGT checkout at `../.venv/stream/source` (05682bcb05683c4c71522e9cb618fc8ca349063c) and [model.safetensors](https://huggingface.co/lch01/StreamVGGT/tree/f9ba55b1955bc4f34337c51142158a9aa2862c7f) at `../.venv/stream`. Retain the [StreamVGGT authors' license and attribution](https://github.com/wzzheng/StreamVGGT/blob/05682bcb05683c4c71522e9cb618fc8ca349063c/LICENSE.txt). The existing CUDA temporal runtime supplies Torch, torchvision and einops. Extra wheels in `../.venv/stream/deps` include transformers 4.52.4, huggingface-hub 0.33.5, safetensors 0.5.3 and tokenizers 0.21.4. No remote model lookup is required. The geometry profiler is `python -B -m tests.stream_bench johnny coffee foreman --width 294 518` using the application interpreter.

### Optional object recognition

The temporal and spatial previews detect an optional [OpenCV Zoo YOLOX model](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/object_detection_yolox) at startup. In the prepared CUDA environment, place the full-precision object_detection_yolox_2022nov.onnx file at `../.venv/temporal/detector/yolox.onnx` with its upstream Apache 2.0 license. Its SHA-256 is `c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063`. It uses the isolated ONNX Runtime GPU installation shared with the hand regressor. No model is downloaded on launch. Motion cues run with or without the detector. Without these weights the browser has no YOLOX category predictions.

Recognition proposes transient targets. The browser associates them by category, timing, predicted position, shape and a coarse colour histogram. A class alone cannot make a surface safe to land on. Geometric obstacles and body tracking have separate authority. The planner uses a camera-relative range derived from the current inverse depth scale. Distances are approximate and cannot be interpreted as metres. A view reset clears target associations. In Automatic mode the glider can watch first, inspect from a reachable position, or decline the opportunity.
### Deterministic decision replay

Use the prepared Windows environment and local public test fixtures. Run from the application directory. The trace builder accepts only named, cached clips. It does not open a camera. It uses the existing CUDA YOLOX detector and an explicit CPU Depth Anything session. Store generated traces outside the source tree. They contain model boxes, estimated depth samples and candidate support geometry, which can reveal scene structure.

```powershell
..\.venv\Scripts\python.exe -B -m tests.perception_trace cat1 cups coffee
$trace = Get-ChildItem ..\.venv\replay\cat1-????????????.json | Sort-Object LastWriteTime -Descending | Select-Object -First 1
node tests/decision_replay.mjs $trace.FullName 19 3 | Set-Content -Encoding utf8 ..\.venv\replay\decisions.json
```

The second command selects a trace. Use the same file and SHA-256 for paired runs. The numeric arguments are the random seed and observation latency in 30 Hz frames. Supply a web module directory as an optional final argument to compare another compatible controller. The report contains a digest of the trajectory and decisions. Regenerating model outputs can change the input digest. Only comparisons on an unchanged trace, controller, runtime and seed should reproduce exactly.

The runner samples public video at 6 Hz, advances flight at 30 Hz and calls attention at 10 Hz. At each decision the report lists recent recognized candidates with IDs, observation counts and decision reasons. For scored candidates the current policy exposes the utility terms. The older policy adapter estimates the first applicable constraint before selection. It is specific to the earlier controller. A row marked engaged can include preflight gaze. Arrived indicates that a viewpoint was reached at least once. Neither proves current visual alignment.

This isolated test excludes live model scheduling, vision-language responses, human landmarks, visual motion registration and rendering. Use the browser benchmark separately for those effects.

## Evaluating a session

Open the [local preview with counters](http://127.0.0.1:8767/?measure=1) and choose **Start camera**. The counters stay in this tab and reset on a new feed or aspect change. Stop the camera to keep the last displayed values. Starting a cold spatial preview can delay depth while the models load. After 35 seconds without a temporal request the server unloads the temporal worker, including its geometry model.

- Depth time counts render intervals with a recent depth map. A fresh map can still be wrong.
- Perched time and departures describe controller state. Some departures are deliberate.
- Visual watch counts time the reviewer’s selected track directs attention from the current position. Model trips counts new inspection goals assigned to the reviewer. A goal can be interrupted before takeoff.

The local Qwen reviewer compares three composites. When tracks are available, it can choose a numbered track to watch or inspect. The controller checks that the same track is still visible and computes a viewpoint from current geometry. A proposal can expire or fail a clearance check. Other decisions use programmed rules. The SmolVLM fallback supplies only a coarse category. No policy is trained during a session.

For a useful comparison, keep input resolution and the hardware load constant. Include a quiet period, a turn, a shoulder movement, a hand crossing and a reframe. Report missing contact and false contact alongside motion error. Neither high render throughput nor longer contact establishes realistic behavior.

## PyTorch visual review

This optional path runs [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) in BF16 on CUDA. It uses PyTorch and supporting packages from the temporal and StreamVGGT environments. It needs about 4.3 GB of disk space for the Apache-2.0 weights plus space for libraries. Allow several GB of additional GPU memory alongside tracking.

After setting up the hybrid dependencies, run these commands from the repository root with the server stopped.

```powershell
..\.venv\Scripts\python.exe -I -m pip install --only-binary=:all: --no-deps --target ..\.venv\visual32\lib transformers==4.57.3 tokenizers==0.22.1 huggingface-hub==0.36.0
..\.venv\Scripts\python.exe -B -m diagnostics.visual_setup
..\.venv\Scripts\python.exe -B -m diagnostics.visual_setup --verify-only
```

The server selects this reviewer on startup when the isolated Transformers directory and weights are present. Rename the sibling environment's `visual32` directory while stopped to return to the llama.cpp setup. The worker loads on demand. A failed request switches to the CPU fallback for the session.

The current 2B reviewer follows each candidate through three crops. It checks the most recent crop for the subject and compares answers to two independent questions about moving and staying. A tie between winning subjects produces no proposal. Track motion, missing crops, the presence of the rendered glider and the wording of the questions can all affect the result. These are uncalibrated model preferences. The browser rechecks the track and decides whether the proposed move is feasible. Scene questions run separately. The 2B path leaves contact faults unclassified. No free-form response can issue a movement command.

The browser uses a [short-range face detector](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector) alongside pose landmarks. Run `python -B -m diagnostics.assets` in the project environment to update older browser assets. A face without pose landmarks can become a gaze target or route obstacle. It cannot support a landing. The optional `?measure=1` display includes recent face and hand counts.

Add `?measure=1&tracks=1` to the page URL to inspect face boxes and hand centers. The numbers identify short-lived tracks. Amber marks a model proposal under consideration. The overlay is separate from the images sent to the local reviewer.

### Preparing the GPU

In temporal and spatial modes, starting video first sends an authenticated request to the local server. It loads the model instances that will process the video and runs depth and segmentation once on generated noise. It resets this temporal state before a real view. The camera stays closed during preparation. **Cancel** prevents capture. **Start now** skips the wait. Model loading can continue in both cases. The first load can exceed a minute. The first usable depth result still depends on frame delivery and the inference deadline.

A proposed view uses projected image separation. The physical distance remains unknown. Missing history stays blank. A route that was feasible during review can become invalid before flight. The controller rechecks identity and clearance. The model can evaluate another candidate during an investigation, but it cannot preempt the current flight. The model trip counter includes accepted investigations that can still be interrupted before takeoff.

### Reading the decision trace

Add `?decisions=1` to show the last five events. A subject can appear in multiple requests. Track IDs expire within a scene and cannot identify a person across sessions.

- `submitted` marks an option sent to visual review. The local controller can act while the request is outstanding. Body detections are presented as people, face detections as faces.
- `local` and `planned` start an investigation. A timely answer can confirm a tentative choice or redirect it before `launch`. A matching answer during flight is consumed without scheduling a duplicate visit.
- `arrival` means the controller reached its estimated viewpoint. `held` requires half a second of continuous proximity with fresh evidence. A temporary loss breaks that interval. A late arrival can use its observation window once. These events cannot verify the real subject’s identity or physical distance.
- `yield-hand` releases the flight controller. A single replan requires fresh evidence and clearance. `finish` includes the reason the investigation ended.

The controller divides inspection time between social subjects and other features. Time spent following a target affects which group gets the next review. The other group remains available when there are no eligible candidates in the preferred group. Local selection checks motivation and reachability, then considers how long a track has gone unanswered. Motion without an associated subject can direct a glance. These scheduling rules are programmed. The reviewer supplies visual choices and the flight controller checks each route.

### Optional scene depth

Complete the [spatial setup](#spatial-preview) first. This mode uses the same local hybrid pipeline with [Metric Video Depth Anything Small](https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Small) in place of the relative checkpoint. The additional download is 116,444,063 bytes. Keep the upstream Apache 2.0 license with the model. Review the [depth evaluation](docs/geometry.md) before choosing this mode.

```powershell
$base = 'https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Small/resolve'
$revision = '273d090f2ce17df50c2872d82c8322c45da5b4dd'
$file = '..\.venv\temporal\metric.pt'
Invoke-WebRequest "$base/$revision/metric_video_depth_anything_vits.pth" -OutFile $file
if ((Get-FileHash $file -Algorithm SHA256).Hash -ne '3c28432b4e1f0d7bb31cad5151b6313b49457db5aa58d82e85bfb0f8b1311b33') {
    throw 'Unexpected metric checkpoint'
}
$env:OMP_NUM_THREADS = '4'
..\.venv\Scripts\python.exe -B -m diagnostics.workbench --scene-depth --port 8768 --open
```

The server checks the hash again at initialization. The interface still reports Hybrid. Switching back to `--hybrid` selects the original relative model. Stop capture and shut down the previous server before switching.

### Optional surface re-identification

With the [hybrid setup](#spatial-preview), run `..\.venv\Scripts\python.exe -B -m diagnostics.workbench --revisit --port 8769 --open`. Use this mode separately from `--scene-depth`. It uses the standard hybrid depth model and OpenCV on the geometry worker. No additional weights are required. A short history allows a fresh candidate to recover the identifier of a previously observed site. Contact still requires current evidence. See the [recovery benchmark](docs/revisit.md) for the limits of the experiment.

### Experimental geometric landing sites

With the [hybrid setup](#spatial-preview), run `..\.venv\Scripts\python.exe -B -m diagnostics.workbench --surfaces --port 8770 --open`. Use this flag on its own. Start the camera and leave selection on automatic. The geometry worker searches for multiple visible footholds using the existing weights. Contact can still break during camera motion and clutter can look flat. See the [landing benchmark](docs/affordances.md).
