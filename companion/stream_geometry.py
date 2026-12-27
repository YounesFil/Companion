"""Optional local StreamVGGT inference. RGB in, relative camera geometry out."""
import hashlib
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / ".venv/stream"
DIGEST = "0ef9e440589da4f60445b463aec2174321ecc070cfe7939b14150e2bb0a5ed29"


def checkpoint_skeleton(torch, factory):
    # Linear and convolution weights will be replaced by strict assignment.
    # Keep the constructor's scalar schedules and normalization buffers real.
    class EmptyWeights(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            options = kwargs or {}
            if func is torch.empty and options.get("device") is None:
                options = dict(options, device="meta")
            return func(*args, **options)

    with EmptyWeights():
        return factory()


class Geometry:
    def __init__(self, width=294, window=12):
        if width % 14 or width < 140 or window < 2:
            raise ValueError("Invalid patch grid or history length")
        path = ROOT / "model.safetensors"
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != DIGEST:
                raise ValueError("StreamVGGT checkpoint digest mismatch")
        sys.path.extend(str(p) for p in (
            ROOT/"deps", ROOT.parent/"temporal/Lib/site-packages", ROOT/"source/src"))
        import torch
        from safetensors.torch import load_file
        from streamvggt.models.streamvggt import StreamVGGT
        from streamvggt.utils.pose_enc import pose_encoding_to_extri_intri

        self.torch = torch
        self.decode = pose_encoding_to_extri_intri
        self.width, self.window = width, window
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA with BF16 required")
        model = checkpoint_skeleton(torch, StreamVGGT)
        model.load_state_dict(load_file(path), strict=True, assign=True)
        model.track_head = model.point_head = None
        model.aggregator.bfloat16()
        self.model = model.eval().cuda()
        self.reset()

    def reset(self):
        self.keys = [None] * self.model.aggregator.depth
        self.camera = [None] * self.model.camera_head.trunk_depth
        self.count = 0
        self.shape = None

    def trim(self):
        # Keep the common origin and a rolling tail. Each camera update
        # appends one entry per refinement iteration, unlike image attention.
        for history, stride in ((self.keys, 1), (self.camera, 4)):
            for i, pair in enumerate(history):
                if pair[0].shape[2] > self.window * stride:
                    history[i] = tuple(self.torch.cat(
                        (v[:, :, :stride], v[:, :, -(self.window-1)*stride:]), dim=2)
                        for v in pair)

    def input_size(self, rgb):
        h, w = rgb.shape[:2]
        return (self.width, max(1, round(self.width*h/w/14))*14)

    def infer(self, rgb):
        torch = self.torch
        shape = self.input_size(rgb)
        if self.shape != shape:
            self.reset()
            self.shape = shape
        frame = cv2.resize(rgb, shape, interpolation=cv2.INTER_AREA)
        with torch.inference_mode():
            image = torch.from_numpy(frame).to("cuda", dtype=torch.bfloat16)
            image = image.permute(2, 0, 1)[None, None].contiguous() / 255
            features, start, self.keys = self.model.aggregator(
                image, past_key_values=self.keys, use_cache=True, past_frame_idx=self.count)
            self.count += 1
            features = [v.float() if i in self.model.depth_head.intermediate_layer_idx else v
                        for i, v in enumerate(features)]
            poses, self.camera = self.model.camera_head(
                features, past_key_values_camera=self.camera, use_cache=True)
            extrinsic, intrinsic = self.decode(poses[-1], image_size_hw=shape[::-1])
            depth, confidence = self.model.depth_head(
                features, images=image.float(), patch_start_idx=start)
            self.trim()
            return tuple(t[0, 0].cpu().numpy() for t in (
                depth[..., 0], confidence, extrinsic, intrinsic))
