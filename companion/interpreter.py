"""Single-frame, constrained visual question answering with SmolVLM-256M."""

from hashlib import file_digest
from pathlib import Path
import sys

import cv2
import numpy as np

MODEL_DIR = Path(sys.prefix) / "companion-mind"

# Fixed prompt tokenized once with the pinned model tokenizer. The global
# thumbnail replaces 64 image tokens. Neither a transcript nor user text enters.
# "What is the main subject in this photo? Answer with one word."
PREFIX = (1, 11126, 42, 49189, 49152)
SUFFIX = (49189, 1780, 314, 260, 1085, 2138, 281, 451, 8003, 47, 19842,
          351, 582, 2229, 30, 49279, 198, 9519, 9531, 42)

# Include capitalized and space-prefixed answer forms. Never return free text.
ANSWERS = {
    "person": [10202, 26985, 1055, 13476, 1483, 7764, 555, 2506, 24626, 4166, 20336],
    "hand": [4564, 10985, 1369, 8411, 41648, 3288, 25742],
    "book": [3767, 15654, 1863, 6226, 8981, 27133, 2905, 9379],
    "desk": [10917, 6413, 8852, 3252, 9091, 20528, 24182, 2583, 10488, 17066],
    "animal": [32535, 32152, 3161, 11967, 9786, 27772, 2644, 9497, 22676, 44378, 2767, 16157],
    "room": [3066, 42122, 3589, 19690],
}


HASHES = {
    "embed_tokens": "4b919b829fe2bf225e42431230c56891116f0149e5170e36c99bcc0cfae0d2ef",
    "vision_encoder": "f82adc84246fbfe8651038470166385452682cc889538f5106544e622e5f1595",
    "decoder_model_merged": "33f14f3bca52699d733d86fcc9c5a0ec6f57afffa1dc9596abde53cde9df81aa",
}


def verify(path: Path, expected: str):
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected model digest for {path.name}")


def classify(logits):
    weights = np.exp(logits - logits.max())
    scores = {name: float(weights[ids].sum()) for name, ids in ANSWERS.items()}
    best, second = sorted(scores, key=scores.get, reverse=True)[:2]
    if scores[best] < .12 * weights.sum() or scores[best] < scores[second] * 1.8:
        return None
    return best


class Interpreter:
    def __init__(self):
        import onnxruntime as ort

        def load(name):
            path = MODEL_DIR / f"{name}_quantized.onnx"
            verify(path, HASHES[name])
            options = ort.SessionOptions()
            options.intra_op_num_threads = 3
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            return ort.InferenceSession(str(path),
                                        options, providers=["CPUExecutionProvider"])

        embed = load("embed_tokens")
        tokens = np.array([PREFIX + SUFFIX], dtype=np.int64)
        self.text = embed.run(None, {"input_ids": tokens})[0]
        self.vision = load("vision_encoder")
        self.decoder = load("decoder_model_merged")
        length = tokens.size + 64
        self.fixed = {
            "attention_mask": np.ones((1, length), np.int64),
            "position_ids": np.arange(length, dtype=np.int64)[None],
            **{item.name: np.empty((1, 3, 0, 64), np.float32)
               for item in self.decoder.get_inputs() if item.name.startswith("past_key_values.")},
        }

    def logits(self, rgb):
        image = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_CUBIC)
        pixels = (image.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)
        features, = self.vision.run(None, {
            "pixel_values": pixels[None, None],
            "pixel_attention_mask": np.ones((1, 1, 512, 512), bool),
        })
        i = len(PREFIX)
        combined = np.concatenate((self.text[:, :i], features, self.text[:, i:]), axis=1)
        result, = self.decoder.run(["logits"], {**self.fixed, "inputs_embeds": combined})
        return result[0, -1]

    def infer(self, rgb):
        if cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).std() < 10:
            return None
        return classify(self.logits(rgb))
