# Can a surface be recognized after tracking stops?

When camera tracking fails the controller releases its anchor. The optional `--revisit` mode separately retains up to three recent site references for six seconds. A reference can restore the identity of a currently visible candidate. It cannot keep the character landed, create a surface, prove that a moving object is stationary or survive a view reset.

## Implementation

The [geometry worker](../companion/spatial.py) extracts SIFT features from a low-resolution grayscale keyframe and associates them with nearby projected 3D samples. [Retrieval](../companion/revisit.py) matches descriptors, excludes the immediate support region from the camera fit, estimates pose with RANSAC and refines it on inliers. Background depth correspondences estimate the change in reconstruction scale. A local perspective warp checks the original texture against the predicted location. The warp approximates the neighbourhood with a front-facing plane.

The [foreground tracker](../companion/world.py) projects the result into the latest camera pose. It requires a current candidate, a compatible occupied location, a fit to recent surface geometry and agreement with the predicted depth. If frames arrived during inference, it checks local appearance again. A revision counter prevents a delayed calculation from overwriting a newer assignment of the same identifier. Geometry and matching can still be wrong together. The browser retains its own clearance and observation checks.

## Independent location test

The [TUM RGB-D sequences](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/) provide motion capture and depth measurements. The [benchmark](../tests/revisit_bench.py) feeds only RGB to StreamVGGT at width 224, every sixth image in timestamp order. It selects samples with a pose and depth frame within 20 ms. The scorer uses the [registered RGB-D convention](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats), default intrinsics and a static-world assumption to project a source point into a later frame.

Every fifth retained image supplies six fixed image locations. Queries span 1, 2 and 4 seconds within 150 ms. This tests retrieval across a gap, including points where no landing would be possible. It does not require that a real occlusion occurred. The comparison uses forward and reverse Lucas–Kanade optical flow between the same images with the same source and target plane requirements. Both methods can abstain. The location test uses one frame of geometry at each endpoint and uniform point confidence. The live controller checks its own multi-frame geometry and visibility.

- **Consistent** means the measured target depth is within 4% of the projected depth. A hit must also be within three pixels at 224 × 168. The denominator includes all consistent queries, even when no source plane could be fitted.
- **Changed** means the measured depth differs by more than 10%. Returning a location here is a warning. Motion, occlusion, registration errors and depth discontinuities can all produce this label.
- Missing or intermediate measurements are unknown. Out-of-view projections are counted separately. Unknown returns are excluded from hits.

| Sequence | Consistent | Flow hits | Revisit hits | Revisit returns on consistent points | Returns on changed points, flow / revisit | Changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fr1/xyz | 250 | 87 | 160 | 174 | 1 / 2 | 25 |
| fr3/sitting_static | 331 | 114 | 105 | 108 | 1 / 1 | 32 |
| fr1/desk | 120 | 5 | 11 | 16 | 0 / 0 | 32 |
| fr3/walking_xyz | 184 | 32 | 21 | 21 | 0 / 0 | 95 |
| fr1/desk2, reserved | 71 | 8 | 15 | 17 | 3 / 1 | 27 |

The first four sequences influenced development. The last sequence was scored after freezing the retrieval algorithm. Of 354 queries there, 172 projected outside the image and 84 had unknown depth agreement. Revisit returned four unknown locations and no out-of-view locations. Median position error among the 17 consistent returns was 1.36 pixels. Two of those returns missed the tolerance. The method missed most opportunities and did worse than flow on the two sequences with people.

On the reserved run, p95 feature extraction took 83.6 ms and p95 query time was 10.9 ms on the test laptop. The query figure excludes feature extraction and neural inference. This motivated putting extraction and matching on the keyframe worker. It does not establish real-time performance.

## Reproduction

Prepare [the hybrid environment](../GUIDE.md#spatial-preview). Use the original archives for [xyz](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz), [sitting](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_sitting_static.tgz), [desk](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz), [walking](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_walking_xyz.tgz) and [desk2](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk2.tgz). The preparation step creates local image, geometry and annotation caches. Keep them outside the repository. Use public test sequences only.

```powershell
$env:OMP_NUM_THREADS = '4'
$env:HF_HUB_OFFLINE = '1'
$py = '..\.venv\Scripts\python.exe'
$archives = (Get-ChildItem ..\rgbd\rgbd_dataset_freiburg*.tgz).FullName
& $py -B -m tests.revisit_bench --prepare ..\site-cache @archives
$caches = (Get-ChildItem ..\site-cache\*.npz).FullName
& $py -B -m tests.revisit_bench @caches
```

The original runs used CPython 3.12, OpenCV with one thread, seed 19, Windows and an RTX 4080 Laptop GPU. Numerical variation near decision boundaries can affect counts.

## Browser integration

These are separate runs through the actual controller, browser and GPU models. Each mode played 17.5 seconds per clip in the listed order. Standard hybrid ran first. The second run included keyframe-worker retrieval. Browser seed 19 cannot fix the order of asynchronous observations. Counts refer to distinct depth updates visible to the browser, not unique physical locations.

| Clip | Mode | Maps with candidates | Maps with a pin | Maps with a recovered pin | Perched seconds | Depth age p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| VOT cat1 | Hybrid | 125 | 87 | 0 | 5.86 | 290 ms |
| VOT cat1 | Revisit | 127 | 94 | 3 | 4.63 | 289 ms |
| fr1/xyz | Hybrid | 114 | 30 | 0 | 0.80 | 342 ms |
| fr1/xyz | Revisit | 115 | 48 | 2 | 0 | 348 ms |
| fr3/sitting_static | Hybrid | 0 | 0 | 0 | 0 | 319 ms |
| fr3/sitting_static | Revisit | 0 | 0 | 0 | 0 | 341 ms |

The browser can reject a recovered pin. Neither the presence of an identifier nor the total perched time verifies physical contact. The experiment recovered locations but did not improve overall contact time in this run. The seated sequence had no surface proposals in either mode. Recovering an identity cannot compensate for missing candidates.

To repeat, prepare [RGB playback](geometry.md#reproduction) and supply a local WebM of the VOT2018 cat1 sequence. The harness requires the full hybrid environment. It reports `proposals`, `trusted`, `pins`, `recovered` and `planted` in the metrics of each output file.

```powershell
$clips = @('..\replay\cat1.webm', '..\rgbd\xyz\input.webm', '..\rgbd\sitting\input.webm')
& $py -B -m tests.visit_bench --seconds 17.5 --output ..\standard @clips
& $py -B -m tests.visit_bench --seconds 17.5 --revisit --output ..\revisit @clips
```
