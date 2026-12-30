# Following a pedestrian through a moving scene

Does a flight end near the intended viewpoint while the controller still tracks the same pedestrian? This benchmark checks identity against external annotations and proximity against the controller’s own goal. A passing visit can still look awkward.

## Results

“Current” denotes the controller at the time of this experiment. Later changes to reject unsupported person detections and align object depth were made after these runs.

Each cell gives sustained visits divided by launched person approaches. A dash means no person approach started. Each run processes 15.5 seconds of continuous video per sequence. The second pass reverses which version runs first on each clip.

| MOT17 training sequence | Reference A | Current A | Reference B | Current B |
| --- | ---: | ---: | ---: | ---: |
| 05 | 1/1 | 1/1 | — | 1/1 |
| 10 | 1/2 | 1/3 | 1/3 | 1/2 |
| 04 | 2/2 | 1/1 | 2/2 | 1/1 |
| Total | 4/5 | 3/5 | 3/5 | 3/4 |

The evaluated controller recorded six sustained visits in nine attempts. The reference recorded seven in ten. The largest repeatable difference was one fewer visit per pass on sequence 04. There is no clear overall improvement in sustained interaction. On sequence 10, the current run also spent 0.18 seconds overlapping the estimated head region in pass A. The other runs recorded zero by that screen-space check.

These are development clips, with repeated measurements of the same scenes. GPU inference runs asynchronously. Timing changes which observations are available when a decision starts, even with a fixed seed. A separate video encode overlapped part of pass A. The sample is too small to infer performance on new scenes.

## Measurement

The [browser harness](../tests/visit_bench.py) plays decoded frames directly through the application. It logs the media timestamp, active pursuit, target estimate, observation age and proximity on every draw. Only the [offline scorer](../tests/visit_score.py) reads annotations.

1. Count a moving person pursuit once, including interrupted attempts. On its first draw, require a unique eligible pedestrian whose upper box contains the estimated target. Use the top 35% of the box with 5% extra height above it. Eligible pedestrians have a valid class 1 label, at least 50% visibility and at least 1/12 of the image height.
2. Require the same eligible identity, an observation younger than 200 ms, a projected position within 5.5% of image height of the chosen viewpoint and a relative depth difference below 0.07.
3. Require 500 ms of consecutive source time. A missed check or a gap longer than 150 ms on either clock breaks the interval. A pursuit without a unique initial match cannot earn credit later.

A box match cannot validate gaze, physical distance, occlusion or collision safety. The denominator counts attempts, so it also misses opportunities the controller ignored. The replay bypasses camera acquisition.

## Reproduction

Use Windows, Python 3.12, Chrome at its default Program Files path and the [hybrid](../GUIDE.md#spatial-preview) and [visual review](../GUIDE.md#pytorch-visual-review) dependencies. The recorded runs used an RTX 4080 Laptop GPU, Qwen3-VL-2B and browser seed 19. The reference uses the JavaScript from commit `5e2c318` with the same current server and instrumentation.

Obtain the [MOT17 training sequences](https://motchallenge.net/data/MOT17/) separately. Point `$train` at the folder containing the extracted FRCNN sequence directories. Run from the repository root with the live server stopped. Use fresh output directories for each trial.

```powershell
$train = 'D:\datasets\MOT17\train'
$py = '..\.venv\Scripts\python.exe'
$env:OMP_NUM_THREADS = '4'
$env:HF_HUB_OFFLINE = '1'
git archive -o ..\reference.zip 5e2c318 diagnostics/web
Expand-Archive ..\reference.zip ..\reference
$ref = '..\reference\diagnostics\web'
foreach ($id in '05','10','04') {
    & $py -m tests.prepare_mot "$train\MOT17-$id-FRCNN" "..\mot$id.webm"
}
$clips = '..\mot05.webm','..\mot10.webm','..\mot04.webm'
& $py -m tests.visit_bench --reference $ref --output ..\passA @clips
& $py -m tests.visit_bench --reference $ref --output ..\passB --current-first @clips
foreach ($id in '05','10','04') {
    $runs = (Get-ChildItem ..\passA, ..\passB -Filter "*-mot$id-*.json").FullName
    $size = if ($id -eq '05') { 14,640,480 } else { 30,1920,1080 }
    & $py -m tests.visit_score "$train\MOT17-$id-FRCNN\gt\gt.txt" @runs --fps $size[0] --width $size[1] --height $size[2]
}
```

The encoder uses the first 16 seconds at the source frame rate and scales to 540 pixels high. Scoring uses original annotation dimensions. The output includes per-draw counts for stale, missing, excluded, ambiguous and changed targets. The reference predates the controller’s internal study flag. Compare the independent holds, not the internal credit counter.
