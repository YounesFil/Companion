# Depth at presentation time

The question is whether a depth change in the video causes a corresponding change in the 3D coordinates used by the browser. The reference is a depth sensor that the application cannot read during playback.

## Two ways to assign distance

The hybrid baseline normalizes the relative model's inverse depth in each frame. With an 8-bit sample `d`, the controller limits `(d − 143) / 185` to the interval [−0.28, 0.42] before adding one and taking the reciprocal. This compresses estimated distances to approximately 0.70 through 1.39.

The experimental path runs the Small metric checkpoint in the [upstream streaming implementation](https://github.com/DepthAnything/Video-Depth-Anything). The authors describe streaming as experimental. The server takes the median positive finite depth M of the first usable map in a view. It encodes the estimated camera depth Z as `round(185 M / Z − 42)`, limited to 1 through 255. Zero represents missing data. The browser uses `185 / (d + 42)` for relative distance. A reset starts a new reference.

A fixed reference makes distance ratios meaningful within the available range. It cannot calibrate a webcam. The initial frame, detection of scene changes, model bias, depth saturation and assumed focal length all matter. This comparison changes both the model and the conversion, so it cannot assign the effect to either one alone.

## Method

The [TUM RGB-D benchmark](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/) supplies RGB images and registered depth. The [preparation script](../tests/prepare_rgbd.py) uses the most recent RGB observation at 30 Hz, 640 × 480, for 18 seconds. It pairs each RGB observation with the closest depth timestamp within 20 ms. A separate array stores 12 × 9 samples per frame. Invalid depths are excluded. Depth units cancel in the ratios.

Each run plays 17.5 seconds in headless Chrome on Windows with the RTX 4080 Laptop GPU, local visual review, detection, articulation and hybrid tracking enabled. The browser seed is 19. The [replay](../tests/profile_replay.js) samples the registered controller map on the first draw associated with each observed video timestamp. This includes the effects of inference lag and camera registration. It bypasses webcam acquisition and does not score the final composited pixels.

The [scorer](../tests/score_rgbd.py) uses only timestamps and grid locations valid in all compared runs. Spatial pairs are half an image width apart. Temporal pairs use the same pixel one second apart, which may belong to different objects. Error is the mean absolute difference between predicted and measured log depth ratios. Smaller is better. Order measures the fraction of pairs with a true depth ratio greater than 1.25 in either direction whose predicted ordering is correct. Ties fail. The additional 24-code margin is a separation diagnostic. It does not measure mask accuracy.

## Paired measurements

The first pass ran baseline then scene depth. The second reversed the order after both modes received the same detector alignment correction. Some unit tests overlapped the second baseline process. Timing is descriptive. These repeated samples are correlated and the two passes are not independent replications. The moving-camera sequence informed development. The seated sequence was first scored during the first pass and is now also development data.

| Sequence and pass | Mode | Frames with map | Spatial error | Temporal error | Temporal order | Depth age p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fr1/xyz A | Baseline | 503 | .117 | .197 | 70.0% | 280 ms |
| fr1/xyz A | Scene | 490 | .094 | .131 | 94.7% | 316 ms |
| fr1/xyz B | Baseline | 490 | .125 | .210 | 69.3% | 313 ms |
| fr1/xyz B | Scene | 486 | .099 | .139 | 91.1% | 314 ms |
| fr3/sitting_static A | Baseline | 493 | .159 | .069 | 90.0% | 297 ms |
| fr3/sitting_static A | Scene | 506 | .159 | .079 | 92.5% | 290 ms |
| fr3/sitting_static B | Baseline | 506 | .160 | .070 | 89.4% | 310 ms |
| fr3/sitting_static B | Scene | 506 | .160 | .079 | 92.1% | 313 ms |

In pass B the moving-camera comparison includes 31,273 temporal pairs. Of 12,232 large changes, 8,472 had the right direction in the baseline and 11,139 in scene mode. The new map hit a byte boundary at 35.9% of shared valid samples, up from 13.1% in pass A. Clipped ranges cannot describe continued movement past the boundary.

The seated sequence includes 32,281 temporal pairs in pass B. For 22,533 pairs with less than a factor of 1.03 between measured depths, error rose from .036 to .048. Only 1,950 of 3,028 large changes had the correct order and a 24-code margin, down from 2,114. Both modes registered one sustained person approach and zero time perched. There are no identity or contact labels in this comparison. A lower depth error on the moving sequence does not establish better interaction.

A third experimental pass blended the previous depth only when most of the image appeared unchanged and local colour and depth agreed. On the three-way intersection of timestamps, seated stable-point error was .0491 versus .0476 without filtering. The controller held zero visits in this run. Timing varied and this comparison cannot establish causality. The filter was removed.

## Reproduction

Use the [scene setup](../GUIDE.md#optional-scene-depth), [spatial dependencies](../GUIDE.md#spatial-preview), optional detector, hand regressor and [local reviewer](../GUIDE.md#pytorch-visual-review). Install Chrome in its standard Windows location. Download [fr1/xyz](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz) and [fr3/sitting_static](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_sitting_static.tgz) into a fresh sibling directory named `rgbd`. Allow about 1 GB for archives and outputs. Run from the repository root with capture stopped.

```powershell
$py = '..\.venv\Scripts\python.exe'
$env:OMP_NUM_THREADS = '4'
$env:HF_HUB_OFFLINE = '1'
$r = '..\rgbd'
& $py -B -m tests.prepare_rgbd "$r\rgbd_dataset_freiburg1_xyz.tgz" "$r\xyz"
& $py -B -m tests.prepare_rgbd "$r\rgbd_dataset_freiburg3_sitting_static.tgz" "$r\sitting"
$clips = @("$r\xyz\input.webm", "$r\sitting\input.webm")
& $py -B -m tests.visit_bench --seconds 17.5 --grid --scene-depth --output "$r\scene" @clips
& $py -B -m tests.visit_bench --seconds 17.5 --grid --output "$r\baseline" @clips
& $py -B -m tests.score_rgbd "$r\xyz\reference.npy" "$r\baseline\0-input-current.json" "$r\scene\0-input-current.json"
& $py -B -m tests.score_rgbd "$r\sitting\reference.npy" "$r\baseline\1-input-current.json" "$r\scene\1-input-current.json"
```

Use new output directories for a repeat. Inference is asynchronous. The seed does not control the timing of model replies or which frames Chrome presents.
