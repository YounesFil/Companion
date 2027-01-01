# What the companion knows about a scene

The application estimates a small part of a visible scene. A glider can move in perspective, turn toward an estimated point and follow a tracked surface. It cannot reliably return to a place after the camera turns away. The distinction matters when interpreting an apparently successful landing.

## Where decisions come from

| Stage | Learned estimates | Programmed decisions and assumptions |
| --- | --- | --- |
| People and objects | Pose, face and hand landmarks, optional YOLOX boxes | Short tracks, appearance matching, assignment and camera motion compensation. A body ID can switch between people. |
| Depth and contact | Optional Video Depth Anything, SAM 2 silhouette and StreamVGGT points and camera estimates | Feature tracking, pose validation, plane fits and local support tests. One prompted silhouette cannot describe all crossing objects. |
| Attention | Local Qwen can compare recent views and choose a candidate and action. SmolVLM supplies a coarse category in fallback mode. | Candidate generation, motion and novelty signals, confidence, timing, clearance, goal persistence and interruption. An omitted candidate is unavailable to the model. |
| Flight and appearance | Perception supplies the target, support and surrounding depth | Projected routes with a depth component, damped motion, articulated pose, camera matching and WebGL compositing. |
| Experience | No policy training in this path | Recent outcomes and optional saved command preferences. These provide limited adaptation. There is no persistent semantic map or open-ended planner. |

The [goal controller](../diagnostics/web/goals.js) can start a local investigation while a review is pending. A late proposal has to refer to the same visible target. Reaching a waypoint, sustaining proximity and verifying the correct identity are three different tests. The [pedestrian benchmark](visits.md) found no clear gain in sustained visits. Rejecting edge-clipped detections and requiring corroboration can suppress false starts, but these checks can also remove genuine opportunities.

## Why the glider can still appear detached

- **Geometry.** The [sparse map](../companion/world.py) tracks nearby camera motion and supports. The [flight controller](../diagnostics/web/flight.js) still plans around projected exclusions. The renderer assumes a 38° vertical field of view. A valid local plane does not establish a collision-free volume or a metric distance to a subject.
- **Scale.** The original hybrid path stretches inverse depth using each frame's distribution. Moving something into the foreground can change the distance assigned to an unchanged wall. The [scene-depth experiment](geometry.md) holds one reference per view. The sparse map still has its own scale. At long range or close to the lens the depth byte saturates.
- **Time.** A fast render can reuse an old observation. Previously, body boxes used registered depth while other detections sampled an unshifted map. [Sensor history](../diagnostics/web/senses.js) now selects a nearby depth observation for the detector timestamp and registers it once for both. Camera translation cannot account for an independently moving hand, large rotations or missing evidence. The application discards history on a detected cut.
- **Control.** A plausible goal can become invalid before arrival. Camera jitter changes projected clearance. Loss of support can end a landing even when the same surface remains visible. A physically conservative controller can spend most of its time hovering.

## What to change first

1. **Make physical evidence addressable across frames.** Keep a bounded set of keyframes, camera poses and support points with uncertainty. Separate independently moving objects. Track points in a source camera frame, verify them against later images and revise the transform on a revisit. Reproject contacts, gaze, routes and masks from the same revision. Reject inconsistent matches. Test support slip against background motion, loss during occlusion, false recovery after an object moves and depth order against registered measurements.
2. **Reduce the age of evidence used for contact.** Measure capture, inference completion, first display and reuse separately. Compare scheduling with and without visual review under identical inputs. Keep pose and masks responsive when mapping falls behind. A native renderer alone would leave stale observations and incompatible coordinate systems in place.
3. **Improve decisions once outcomes can be verified.** Offer the planner grounded alternatives with identity, uncertainty, reachable geometry and recent outcomes. Evaluate whether proposals cause more verified interactions than local selection alone. Count missed opportunities, interruptions, collisions and prolonged inactivity. Training on self-reported arrivals would reward wrong-subject visits.

## What to borrow from Memor

[Memor](https://arxiv.org/abs/2612.38632) computes a shared scene representation and allows different queries over it. The useful contract here is a source observation, a target time and an explicit coordinate frame. Its [tracking decoder](https://facebookresearch.github.io/memor/supplement/tracking.html) estimates a point at a later time in the original camera's frame. That separates camera motion from a moving support. An initial depth error can still displace the whole trajectory.

[Online memory](https://facebookresearch.github.io/memor/supplement/online-memory.html) also permits a new read of an old camera pose after revisiting the same place. A stored support should therefore refer to a keyframe and local coordinates. Caching its projected screen position indefinitely would prevent a later correction. The optional [surface re-identification experiment](revisit.md) stores a camera-relative point and checks it against a later view. It does not implement learned scene memory or global loop closure.

For a live system, measure at the end of each available input chunk. Views in a chunk can see one another. Offline results and poses revised after a revisit cannot be counted as correct decisions made earlier. Compare the same fixed alignment throughout a sequence, report drift before and after a revisit and include the cost of reading the memory.

The [released checkpoint](https://huggingface.co/facebook/memor) lists 30.8 GB for the backbone and geometry, with additional task weights. File size alone does not establish runtime memory. The [implementation](https://github.com/facebookresearch/memor) supports quantization, but token storage grows with sequence length even with a bounded projection cache. No simultaneous real-time run with the other models on a 12 GB GPU has been demonstrated here. The [reported limitations](https://facebookresearch.github.io/memor/supplement/limitations.html) include long occlusions and articulated motion. Its navigation results do not test glider flight or hand contact. No Memor code or weights are included.

## Landing geometry

The [geometric support experiment](affordances.md) separates the local 3D map, per-frame visibility checks and choice of foothold. A sample identifier tracks one point. Rewarding a new point as a new object can interrupt an approach even if both points lie on the same desk. The benchmark measures selection continuity and checks actual contacts against independent depth and pose data. Projected clearance, missing gravity information and lack of object-level support identity remain limitations.
