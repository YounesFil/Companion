# Companion

A local augmented reality experiment with a small, articulated glider that shares a live webcam view. The glider can rest, choose a target to inspect, approach it and change course when it disappears. Its perception comes from a single RGB camera.

**Research prototype for Windows x64.** The baseline uses a Python loopback server, browser tracking and a Three.js renderer. Optional CUDA experiments add video segmentation, scene reconstruction and local visual reasoning.

## What to try

1. Start on the island and click a point to guide the glider. This works without camera access.
2. Start the camera and leave perching on Automatic. Move a hand slowly across the scene and watch how the glider chooses where to look or land.
3. In the experimental hybrid build, open **3D room view** and rotate the reconstruction. The gold point marks a possible landing site. Its position must still agree with a visible surface before touchdown.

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

## How it works

| Component | Responsibility |
| --- | --- |
| [Capture](companion/capture.py) and [browser input](diagnostics/web/portrait.js) | Timestamp frames, track poses and match local clothing features |
| [Spatial memory](companion/world.py) | Track a bounded set of 3D landmarks and check reprojection against image motion |
| [Attention](diagnostics/web/mind.js) | Rank observed targets by movement, novelty, energy, familiarity and travel cost |
| [Flight](diagnostics/web/flight.js) | Check clearance, choose reachable viewpoints and manage contact |
| [Rendering](diagnostics/web/habitat.js) | Draw the glider, adapt its appearance and composite the scene |

## What the experiments showed

On an RTX 4080 Laptop GPU, the 294-pixel-wide StreamVGGT adapter took 76–90 ms per update at the median across three public video clips. The renderer runs separately. On a camera-pan sequence, checking the estimated pose against tracked image features reduced median reprojection error from 14.62 to 3.15 pixels at an equivalent 720p height. Some features overlap the fitting inputs, so this is a tracking diagnostic, not an independent accuracy score.

The faster video depth backend remains useful. Reconstruction can introduce drift in a stationary view, and moving hands can interrupt contact. Depth is relative, hidden surfaces are uncertain and the current behavior policy uses designed drives and bounded scene memory. The project uses pretrained models. It does not train a general agent.

## Tests

Use Node.js 24 for the browser-side unit tests. Optional GPU and continuous-video benchmarks require additional local weights and fixtures described in the [guide](GUIDE.md#continuous-video-evaluation-on-windows).

```powershell
..\.venv\Scripts\python.exe -B -m unittest discover -s tests
node --test tests/*.test.mjs
```

Third-party code, model weights and benchmark footage have separate terms. The [guide](GUIDE.md) links to upstream projects and describes the local asset layout. No model checkpoints or video fixtures are bundled.
