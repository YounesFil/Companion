# Geometric landing sites

The standard hybrid pipeline fits a plane in a rectangular depth window and looks for a visible back edge. It sends one candidate through to the controller. A narrow shelf or a tabletop extending beyond the camera can fail those checks. In the experimental `--surfaces` mode, the controller can choose among several rigid sites, a shoulder and a palm. It can still choose to stay airborne or investigate something else.

## How a location becomes a landing site

[SurfaceField](../companion/affordances.py) runs on the StreamVGGT keyframe worker. It samples local image patches and fits reciprocal camera depth across each one. If the fitted coefficients in absolute pixel coordinates are a vector c and the camera matrix is K, the plane has normal proportional to Kᵀc. The residual is converted to a distance from that plane relative to the projected footprint. Changing the overall reconstruction scale does not affect this test.

The detector rejects low-confidence fits, steep or irregular patches and locations with visible geometry obstructing the column above the feet. The prevailing orientation among plausible patches provides a reference for other candidates at different heights. The camera is assumed to be approximately upright. A sloped panel or several similar surfaces can bias this estimate. There is no gravity measurement available to the live model.

A site stores a point and normal in the local reconstruction. At a new keyframe its position must still fall inside a compatible patch. The tracker retains the original point when that test succeeds. Up to 24 separated sites can survive. These identifiers describe locations. Two sites may be on one table.

At the current camera pose, the system projects each site back into the image and checks the local Video Depth Anything estimate for depth breaks and foreground obstructions. The [browser](../diagnostics/web/senses.js) checks the person mask and hands. The [controller](../diagnostics/web/flight.js) requires repeated observations, excludes blocked endpoints and passes eligible sites into the same selection process as body supports. Each site has its own contact history. A missing camera pose cannot renew a site. A short gap can preserve the age of an earlier observation. The existing approach, route and contact checks still apply.

The tests cannot establish material stability, weight capacity or free space outside the image. Smoothed depth may cover objects on a desk. The controller still plans around projected obstacles, and the visible character still uses an assumed camera field of view.

## Measurement

The browser plays public RGB video in automatic mode. It receives no position command, recorded route, reference pose or sensor depth. The benchmark records the last draw for each presented video time when scoring contacts. It separates rigid contact from shoulder and palm contact. A landing episode ends on release, a new touchdown timestamp or a gap of more than three video frames.

The [offline scorer](../tests/score_contacts.py) checks the projected sole against registered depth and motion capture using the [TUM RGB-D conventions](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats). RGB and labels are matched within 20 ms. At half resolution, a 15 by 7 pixel window must include the center and at least 75% valid depth. A local plane fit must be within 25 degrees of horizontal. The central and 90th percentile plane residuals must each be at most 15 mm.

A supported hold spans at least half a second. At least 70% of its presented frames must pass the support check, counting missing measurements against the total. At least 90% of the supported positions must lie within 6 cm of their median in world coordinates. Locations at least 15 cm apart are counted separately. This tests the visible surface under the projected feet. It cannot establish that the rendered creature has the correct metric depth or that a landing looks natural. Thin objects and depth noise can affect the result.

A separate grid checks for any locally horizontal patch every sixth frame. It gives a rough indication of available geometry without checking clearance, reachability or whether the patch belongs to a person.

## Continuous video results

Each input ran for 17.5 seconds in Chrome on Windows with an RTX 4080 Laptop GPU. Three recordings were new to this experiment. The seated static recording had already been used during development. Each run used RGB playback at 640 × 480 and fresh inference. The experiment used one pass per condition, with geometric mode first. Scheduling was not controlled across passes.

The first comparison used the original support selector in both modes. Entries show standard hybrid followed by the first geometric version. Candidate and contact counts use distinct presented video frames. A candidate can still fail stability and route checks.

| Sequence | Frames with a rigid candidate | Frames in rigid contact | Supported holds |
| --- | ---: | ---: | ---: |
| Walking, fixed camera | 18 → 326 | 0 → 28 | 0 → 1 |
| Seated, moving camera | 130 → 401 | 0 → 1 | 0 → 0 |
| Desk with person | 507 → 465 | 64 → 12 | 1 → 0 |
| Seated, fixed camera (development) | 0 → 459 | 0 → 90 | 0 → 1 |

Across the three new clips, candidates appeared on 655/1,552 frames in standard mode and 1,192/1,553 with geometry. The standard controller held a desk location for 1.17 seconds. The geometric controller held a floor location near a chair for 0.73 seconds, with 19 of 23 frames supported and a 5.5 cm radius. Its longest desk contact was 0.27 seconds. Neither mode demonstrated two successful locations in one recording.

The independent grid found a horizontal patch in all 254 pose-labeled samples across the three new recordings at 5 Hz. This is an opportunity check. A patch can include a person, lack overhead clearance or lie outside a feasible route. It provides no object identity or estimate of safe landing recall.

### Development iterations

In the first geometric version, only 13 of 96 uninterrupted selections of a site spanned at least half a second. The selector treated a newly sampled point as a novel destination. Keeping a feasible touchdown through its existing two-second evaluation period and resetting site identity on localization loss yielded zero supported holds on all four inputs. Two contacts on the development clip lasted over a second on poorly supported geometry.

Keeping a feasible approach and removing the novelty bonus for individual samples reduced the selection count to 45, including 20 sustained selections. No hold passed. One 1.8-second contact had a 12.2 cm radius with only 25 of 55 frames supported.

The current version requires a second geometry keyframe to confirm the same point before touchdown. Reprojection of one map cannot provide that confirmation. For an attached point the controller corrects camera motion using the age of the latest linked observation. The following results are development repeats on footage already examined. The commands below run this version and the standard hybrid control.

| Input | Selections lasting ≥0.5 s / all | Supported frames / contact frames | Longest contact | Passing holds | Depth age p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Walking, fixed | 5/11 | 20/22 | 0.70 s | 1 | 313 ms |
| Seated, moving | 5/24 | 0/14 | 0.43 s | 0 | 293 ms |
| Desk with person | 9/20 | 28/28 | 0.47 s | 0 | 259 ms |
| Seated, fixed (development) | 9/20 | 61/87 | 1.73 s | 1 | 289 ms |

The 0.70-second contact had a 4.5 cm radius. On the moving-camera recording, the depth sensor contradicted every frame of contact. On the desk recording two releases followed loss of a valid site and one followed a transfer. The moving-camera failure shows that repeated estimates can agree on a bad patch. The controller recorded zero completed person visits on the first three inputs in this repeat. This experiment provides no evidence of improved social interaction. Default mode remains unchanged.


## Reproduction

Use the [hybrid dependencies](../GUIDE.md#spatial-preview), object detector, hand model, visual reviewer and Chrome on Windows. The three evaluation inputs are [walking with a stationary camera](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_walking_static.tgz), [seated people with camera motion](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_sitting_xyz.tgz) and [desk with person](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_desk_with_person.tgz). The last input below is a [development sequence](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_sitting_static.tgz). Place the archives in a sibling directory named `rgbd`. The preparation script holds compressed stream members in RAM and writes local playback and label files. Allow several GB of available RAM and about 5 GB of disk space including the archives.

```powershell
$py = '..\.venv\Scripts\python.exe'
$env:OMP_NUM_THREADS = '4'
$env:HF_HUB_OFFLINE = '1'
$r = '..\rgbd'
$names = '3_walking_static','3_sitting_xyz','2_desk_with_person','3_sitting_static'
foreach ($name in $names) {
    & $py -B -m tests.prepare_rgbd "$r\rgbd_dataset_freiburg$name.tgz" "$r\$name" --surfaces
}
$clips = foreach ($name in $names) { "$r\$name\input.webm" }
& $py -B -m tests.visit_bench --seconds 17.5 --contacts --surfaces --output "$r\geometry" @clips
& $py -B -m tests.visit_bench --seconds 17.5 --contacts --output "$r\standard" @clips
for ($i=0; $i -lt $names.Count; $i++) {
    & $py -B -m tests.score_contacts "$r\$($names[$i])" "$r\standard\$i-input-current.json" "$r\geometry\$i-input-current.json"
}
```

Use fresh directories for repeated runs. The browser seed is 19. Thread scheduling, GPU load and frame delivery vary between runs.
