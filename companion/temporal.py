"""Optional causal video inference. One bounded history per active view."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import threading
from pathlib import Path
import sys

import cv2
import numpy as np

from .room import normalize_inverse
from .surfaces import confirm_footprint

ROOT = Path(__file__).resolve().parents[2] / ".venv/temporal"
CHECKPOINTS = {
    "sam.pt": "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69",
    "video.pt": "13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609",
}


METRIC_DIGEST = "3c28432b4e1f0d7bb31cad5151b6313b49457db5aa58d82e85bfb0f8b1311b33"


def verify(metric=False):
    checkpoints = {"sam.pt": CHECKPOINTS["sam.pt"], "metric.pt": METRIC_DIGEST} if metric else CHECKPOINTS
    for name, expected in checkpoints.items():
        with (ROOT / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected weights for {name}")


def fuse(depth, mask):
    """Transfer the depth of a coherent foreground target to its silhouette."""
    if mask is None or mask.sum() < 24 or mask.mean() > .48:
        return depth
    anchor = int(np.median(depth[mask]))
    if anchor < 168:
        return depth
    result = depth.copy()
    result[mask] = np.maximum(result[mask], anchor)
    return result


class SceneRange:
    """Use a single reference distance for one continuous camera view.

    The model predicts distances but can have substantial scale bias.
    Only ratios to the initial median are exposed to the renderer.
    """

    def __init__(self):
        self.reference = None

    def encode(self, distance):
        valid = np.isfinite(distance) & (distance > 0)
        if self.reference is None:
            if valid.sum() < distance.size / 2:
                raise ValueError("Insufficient valid scene depth")
            self.reference = float(np.median(distance[valid]))
        result = np.zeros(distance.shape, np.uint8)
        # Same inverse projection as the virtual depth shader. Zero is
        # reserved for unknown pixels, including uncovered image borders.
        disparity = 143 + 185 * (self.reference / distance[valid] - 1)
        result[valid] = np.clip(np.rint(disparity), 1, 255).astype(np.uint8)
        return result


class Temporal:
    metric = False

    def __init__(self, side=512, depth_size=294):
        verify(self.metric)
        sys.path.append(str(ROOT / "Lib/site-packages"))
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required")
        sys.path.extend(str(ROOT / name) for name in ("segment", "video"))
        from sam2.build_sam import build_sam2

        self.torch = torch
        self.side = side
        self.depth_size = depth_size
        self.sam = build_sam2(
            "configs/sam2.1/sam2.1_hiera_t.yaml", str(ROOT / "sam.pt"),
            hydra_overrides_extra=[f"++model.image_size={side}"],
            apply_postprocessing=False,
        )
        self.init_depth()
        self.mean = torch.tensor([.485, .456, .406], device="cuda")[:, None, None]
        self.std = torch.tensor([.229, .224, .225], device="cuda")[:, None, None]
        self.reset()

    def init_depth(self):
        from video_depth_anything.video_depth_stream import VideoDepthAnything
        torch = self.torch
        self.video = VideoDepthAnything(
            encoder="vits", features=64, out_channels=[48, 96, 192, 384]
        )
        weights = ROOT / ("metric.pt" if self.metric else "video.pt")
        self.video.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.video.cuda().eval()

    def reset(self):
        self.scale = SceneRange() if self.metric else None
        self.video.transform = None
        self.video.frame_id_list = []
        self.video.frame_cache_list = []
        self.video.id = -1
        self.reset_target()

    def reset_target(self):
        self.index = 0
        self.history = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}

    def depth(self, rgb):
        with self.torch.inference_mode():
            prediction = self.video.infer_video_depth_one(rgb, input_size=self.depth_size)
        h, w = rgb.shape[:2]
        small = cv2.resize(prediction, (160, round(160*h/w)), interpolation=cv2.INTER_AREA)
        if self.metric:
            return self.scale.encode(small)
        return normalize_inverse(small)

    def segment(self, rgb, box=None, kind=None):
        """Box is normalized xyxy. Omit it to propagate a previous prompt."""
        torch = self.torch
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            if box is not None:
                self.reset_target()
            elif self.index == 0:
                return None
            image = cv2.resize(rgb, (self.side, self.side))
            tensor = torch.as_tensor(image, device="cuda").permute(2, 0, 1).float()/255
            features = self.sam.forward_image(((tensor-self.mean)/self.std)[None])
            _, vision, positions, sizes = self.sam._prepare_backbone_features(features)
            prompt = None
            if box is not None:
                l, t, r, b = box
                points, labels = [(l, t), (r, b)], [2, 3]
                if kind == "head":
                    # A head box can select the whole person. Contrast its
                    # center with a separate torso sample when visible.
                    points.append(((l+r)/2, (t+b)/2))
                    labels.append(1)
                    if b + .16*(b-t) < 1:
                        points.append(((l+r)/2, b + .16*(b-t)))
                        labels.append(0)
                prompt = {
                    "point_coords": torch.tensor([points], device="cuda", dtype=torch.float32)*self.side,
                    "point_labels": torch.tensor([labels], device="cuda", dtype=torch.int32),
                }
            out = self.sam.track_step(
                self.index, self.index == 0, vision, positions, sizes,
                prompt, None, self.history, num_frames=self.index+1,
            )
            h, w = rgb.shape[:2]
            logits = out["pred_masks_high_res"][0, 0].float().cpu().numpy()
            mask = cv2.resize(logits, (160, round(160*h/w))) > 0
            memory = {key: out[key] for key in ("maskmem_features", "maskmem_pos_enc", "obj_ptr")}
            key = "cond_frame_outputs" if self.index == 0 else "non_cond_frame_outputs"
            self.history[key][self.index] = memory
            self.history[key].pop(self.index-16, None)
            self.index += 1
            return mask


def parse_prompt(value):
    if not value:
        return "", None
    kind, *parts = value.split(",")
    if kind not in {"head", "hand", "object"} or len(parts) != 4:
        raise ValueError("Invalid target")
    left, top, right, bottom = map(float, parts)
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("Invalid region")
    return kind, (left, top, right, bottom)


class Stream:
    """Serialize model access and expire temporal features after inactivity."""

    factory = Temporal

    def __init__(self):
        self.lock = threading.Lock()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="perception")
        self.model = self.worker.submit(self.factory).result()
        self.timer = None
        self.view = None

    def expire(self, timer):
        with self.lock:
            if self.timer is timer:
                self.model.reset()
                self.view = None
                self.timer = None

    def close(self):
        self.worker.shutdown(wait=True, cancel_futures=True)
        if self.timer:
            self.timer.cancel()
        self.model.reset()

    def prime(self):
        """Compile first-use kernels on generated pixels, then discard their history."""
        sample = np.random.default_rng(0).integers(0, 256, (198, 352, 3), dtype=np.uint8)
        try:
            self.surfaces(sample, None, "object,.3,.3,.7,.7")
        finally:
            with self.lock:
                if self.timer:
                    self.timer.cancel()
                    self.timer = None
                self.model.reset()
                self.view = self.previous = None

    def surfaces(self, rgb, view, prompt, occupied=None):
        # The HTTP slot admits one request. Preserve CUDA thread state across
        # different browser connections without buffering a queue of frames.
        return self.worker.submit(self._infer, rgb, view, prompt, occupied).result()

    def _infer(self, rgb, view, prompt, occupied):
        from .room import desk_candidates

        kind, box = parse_prompt(prompt)
        with self.lock:
            if self.timer:
                self.timer.cancel()
            timer = threading.Timer(2, lambda: self.expire(timer))
            timer.daemon = True
            self.timer = timer
            timer.start()
            identity = (view, rgb.shape)
            model = self.model
            if identity != self.view:
                model.reset()
                self.previous = None
                self.view = identity
            try:
                depth = model.depth(rgb)
                preview = cv2.resize(rgb, depth.shape[::-1], interpolation=cv2.INTER_AREA)
                world = getattr(model, "world", None)
                if world is not None and world.geometric:
                    patches = []
                    if world.trusted and world.surfaces.frames:
                        patches = world.field.visible(world.k, world.pose, world.gray.shape, depth)
                        for patch in patches:
                            patch["loadable"] = confirm_footprint(
                                depth, patch["x"], patch["y"], patch["depth"]) is not None
                    elif occupied is not None:
                        # Current local evidence may bridge a pose outage.
                        # It cannot create a map point or confirm a touchdown.
                        local = confirm_footprint(depth, *occupied)
                        if local is not None:
                            patches = [local]
                else:
                    patches = desk_candidates(depth, preview)
                    if world is not None and world.gray is not None:
                        patches = world.rank(patches, transport=model.transport, occupied=occupied, measured=depth)
                if box is None:
                    model.reset_target()
                    self.previous = None
                    return depth, patches, None
                renew = (not self.previous or kind != self.previous[0] or model.index >= 10
                         or max(abs(a-b) for a,b in zip(box, self.previous[1])) > .08)
                mask = model.segment(rgb, box if renew else None, kind)
                self.previous = kind, box
                h, w = mask.shape
                l, t, r, b = box
                y, x = np.ogrid[:h, :w]
                roi = (x >= l*w) & (x <= r*w) & (y >= t*h) & (y <= b*h)
                if (mask & roi).sum() < .12*roi.sum():
                    self.previous = None
                    return depth, patches, None
                target = mask & roi
                if target.sum() < 24 or target.mean() > .48:
                    return depth, patches, None
                # Preserve independent geometry and segmentation so the client
                # can transport the silhouette to the current camera timestamp.
                return depth, patches, (kind, target)
            except Exception:
                self.view = None
                model.reset()
                raise
