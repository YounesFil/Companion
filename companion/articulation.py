"""Optional CUDA landmark regression on an upright, tightly cropped hand."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / ".venv/temporal"
MODEL = ROOT / "articulation/hand.onnx"
DIGEST = "db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c"


def cuda_runtime():
    # ORT skips DLL preloading when torch appears in sys.modules. Importing
    # here also waits for a concurrent depth loader to finish importing it.
    packages = str(ROOT / "Lib/site-packages")
    if packages not in sys.path:
        sys.path.append(packages)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA unavailable")
    import onnxruntime as ort
    return ort


class HandRegressor:
    def __init__(self):
        if hashlib.sha256(MODEL.read_bytes()).hexdigest() != DIGEST:
            raise ValueError("Hand model integrity check failed")
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hand")
        self.worker.submit(self._load).result()

    def _load(self):
        sys.path.insert(0, str(MODEL.parent))
        lib = ROOT / "Lib/site-packages/torch/lib"
        self.dll_dir = os.add_dll_directory(str(lib))
        ort = cuda_runtime()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(MODEL), options, providers=[("CUDAExecutionProvider", {
                "cudnn_conv_algo_search": "HEURISTIC", "use_tf32": "0",
            })])
        if self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("No CUDA hand provider")
        self.session.disable_fallback()
        self.input = self.session.get_inputs()[0].name

    def infer(self, rgb):
        if rgb.shape != (224, 224, 3):
            raise ValueError("Expected one upright 224 px RGB crop")
        return self.worker.submit(self._infer, rgb).result()

    def _infer(self, rgb):
        tensor = np.ascontiguousarray(rgb[None], dtype=np.float32)/255
        xy, confidence, right, world = self.session.run(None, {self.input: tensor})
        if not all(np.isfinite(v).all() for v in (xy, confidence, right, world)):
            raise ValueError("Invalid hand estimate")
        return dict(confidence=float(confidence.item()), right=float(right.item()),
                    joints=world.reshape(21, 3).tolist(), pixels=xy.reshape(21, 3).tolist())

    def close(self):
        self.worker.shutdown(wait=True)
        self.dll_dir.close()
