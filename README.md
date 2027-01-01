# Companion

Companion is a Windows webcam prototype. It draws an articulated 3D glider over live video and estimates where the character can perch. I built it to explore how much contact, occlusion and movement I could infer from one RGB camera.

The browser estimates one skeleton, up to five head regions and two hands. It renders the glider with Three.js. With the optional YOLOX detector, the browser can also follow multiple people using body boxes. A local Python server runs image analysis. The controller scores possible actions using movement, recent observations and travel distance. An optional [local visual model](GUIDE.md#pytorch-visual-review) compares three recent frames and can propose a target to watch or inspect. The flight policy is written in JavaScript.

**Current limitations.** The character can hover for long periods, lose its perch during movement and appear on the wrong side of a hand. Tracks can split or swap under occlusion. The model can choose only among observed tracks and can mistake a visible category for the wrong instance. Depth is relative. The glider has a fixed size in relative scene units. Its projected size and gaze depend on estimated depth and an assumed field of view. The optional 3D view shows sparse estimates from recent frames. It cannot tell whether an unseen surface is still there.

The optional hybrid tracker estimates camera motion from image features. It fits a pose on one set of landmarks, selects a candidate on another and checks reprojection on a third. If the check fails, it discards the 3D anchor and continues looking for visible support. The tracker fits small planes to 3D samples from up to three recent keyframes. It checks each occupied location against current depth before reusing an anchor. A missing surface proposal can be bridged for up to 650 ms with a fresh local plane fit. Hand and shoulder contacts use separate tracking. The tracker assumes square source pixels. The estimated camera parameters are used for tracking. Rendering still uses a fixed field of view.

## Run the baseline

Use CPython 3.12 on Windows, a recent WebGL 2 browser and an empty parent directory for the checkout. The commands below create a sibling environment one level above the repository. Use a dedicated parent folder to avoid sharing an existing environment.

```powershell
py -3.12 -m venv ..\.venv
..\.venv\Scripts\python.exe -I -m pip install --only-binary=:all: --require-hashes -r requirements-depth-win-py312.txt
..\.venv\Scripts\python.exe -B -m diagnostics.assets
..\.venv\Scripts\python.exe -B -m diagnostics.depth_setup
..\.venv\Scripts\python.exe -B -m diagnostics.mind_setup
..\.venv\Scripts\python.exe -B -m diagnostics.workbench --open
```

Setup downloads browser dependencies and pretrained models. The application processes video locally. Camera access starts with the user's action. See [privacy and retention](PRIVACY.md) and the [setup and diagnostics guide](GUIDE.md).

Start on the island and click to guide the glider without opening the camera. To try tracking, choose **Start camera** and leave perching on **Automatic**. A shoulder and the space beside it should be visible. Use **Stop camera** to release the input. GPU modes prepare local models before opening the camera. Use **Start now** during preparation to begin with partial tracking.

## How it works

| Component | Responsibility |
| --- | --- |
| [Capture](companion/capture.py) and [browser input](diagnostics/web/portrait.js) | Timestamp frames, track poses and match local clothing features |
| [Optional spatial tracking](companion/world.py) | Track a bounded set of 3D landmarks and check reprojection against image motion |
| [Attention](diagnostics/web/mind.js) and [goal selection](diagnostics/web/goals.js) | Choose among tracked targets using a local visual proposal when available and a programmed ranking otherwise |
| [Flight](diagnostics/web/flight.js) | Check clearance, choose reachable viewpoints and manage contact |
| [Rendering](diagnostics/web/habitat.js) | Draw the glider, adapt its appearance and composite the scene |

## Evaluation

[Depth measurements](docs/geometry.md) compare the estimates used by the browser with synchronized RGB-D observations. [Pedestrian visits](docs/visits.md) compare the controller’s targets with annotated tracks. The [surface recovery test](docs/revisit.md) measures whether a location can be recognized after a tracking gap. The [landing benchmark](docs/affordances.md) checks the surface under the feet against independently recorded depth and camera poses. The [architecture review](docs/architecture.md) describes where the estimates break down.

I use two types of replay. [Browser replay](tests/video_replay.py) feeds video through the application and measures rendering, tracking and contact. [Decision replay](tests/decision_replay.mjs) gives the controller the same recorded model outputs and a fixed random seed to isolate changes in behavior.

A matching anchor ID can still slide across the image. I check foot displacement against visible background motion, monitor how often depth is available and count interrupted approaches. The clips lack ground truth for safe landings, and the controller can reduce apparent sliding by spending less time perched. See [evaluation limits](GUIDE.md#evaluating-a-session) for what the counters measure.

## Tests

Use Node.js 24 for the browser-side unit tests. Optional GPU and continuous-video benchmarks require additional local weights and fixtures described in the [guide](GUIDE.md#continuous-video-evaluation-on-windows).

```powershell
..\.venv\Scripts\python.exe -B -m unittest discover -s tests
node --test tests/*.test.mjs
```

Third-party code, model weights and benchmark footage have separate terms. The [guide](GUIDE.md) links to upstream projects and describes the local asset layout. No model checkpoints or video fixtures are bundled.
