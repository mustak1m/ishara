"""Export the frozen PyTorch word model to a browser-friendly binary.

This script does not train or alter the model. It only copies the frozen
state_dict tensors (float32, little-endian) into `public/models/words/v1/`
together with a JSON manifest describing their shapes and offsets.

Usage:
    python ml/words/export_word_model.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "ml" / "words"
OUT = ROOT / "public" / "models" / "words" / "v1"

TENSOR_ORDER = [
    "pos",
    "stem.weight",
    "stem.bias",
    "convs.0.net.0.weight",
    "convs.0.net.0.bias",
    "convs.0.net.1.weight",
    "convs.0.net.1.bias",
    "convs.0.net.1.running_mean",
    "convs.0.net.1.running_var",
    "convs.1.net.0.weight",
    "convs.1.net.0.bias",
    "convs.1.net.1.weight",
    "convs.1.net.1.bias",
    "convs.1.net.1.running_mean",
    "convs.1.net.1.running_var",
]
for layer in range(2):
    prefix = f"encoder.layers.{layer}"
    TENSOR_ORDER.extend(
        [
            f"{prefix}.self_attn.in_proj_weight",
            f"{prefix}.self_attn.in_proj_bias",
            f"{prefix}.self_attn.out_proj.weight",
            f"{prefix}.self_attn.out_proj.bias",
            f"{prefix}.linear1.weight",
            f"{prefix}.linear1.bias",
            f"{prefix}.linear2.weight",
            f"{prefix}.linear2.bias",
            f"{prefix}.norm1.weight",
            f"{prefix}.norm1.bias",
            f"{prefix}.norm2.weight",
            f"{prefix}.norm2.bias",
        ]
    )
TENSOR_ORDER.extend(
    [
        "head.0.weight",
        "head.0.bias",
        "head.2.weight",
        "head.2.bias",
    ]
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def main() -> None:
    config = json.loads((SOURCE / "words_config.json").read_text(encoding="utf-8"))
    state = torch.load(SOURCE / "words_model.pt", map_location="cpu", weights_only=True)
    missing = [name for name in TENSOR_ORDER if name not in state]
    if missing:
        raise SystemExit(f"Missing tensors in words_model.pt: {missing}")
    extra = [
        name
        for name in state
        if name not in TENSOR_ORDER and not name.endswith(".num_batches_tracked")
    ]
    if extra:
        raise SystemExit(f"Unexpected tensors in words_model.pt: {extra}")

    OUT.mkdir(parents=True, exist_ok=True)
    chunks: list[bytes] = []
    tensors: dict[str, dict[str, object]] = {}
    offset = 0
    for name in TENSOR_ORDER:
        tensor = state[name].detach().cpu().contiguous().to(torch.float32)
        raw = tensor.numpy().astype("<f4", copy=False).tobytes()
        count = int(tensor.numel())
        tensors[name] = {
            "shape": list(tensor.shape),
            "offset": offset,
            "count": count,
        }
        chunks.append(raw)
        offset += count

    weights_bytes = b"".join(chunks)
    (OUT / "weights.bin").write_bytes(weights_bytes)

    manifest = {
        "schemaVersion": 1,
        "id": "ishara-words-v1",
        "version": "v1",
        "status": "frozen",
        "classes": config["words"],
        "seq": config["seq"],
        "aspect": config["aspect"],
        "posePoints": config["pose_points"],
        "featureCount": config["features"],
        "file": "weights.bin",
        "sha256": sha256_bytes(weights_bytes),
        "sizeBytes": len(weights_bytes),
        "dtype": "float32-le",
        "tensors": tensors,
        "architecture": {
            "type": "conv-transformer",
            "inputFeatures": 198,
            "seq": 32,
            "points": 49,
            "pointLayout": "left hand 0-20, right hand 21-41, pose [nose, left/right shoulders, left/right elbows, left/right wrists] 42-48",
            "featureLayout": "98 positions (x,y per point), 2 hand-present flags (left,right), 98 movement (next - previous where both frames saw the point)",
            "dims": {
                "model": 192,
                "heads": 4,
                "feedForward": 384,
                "encoderLayers": 2,
                "convKernel": 5,
                "convBlocks": 2,
                "dropout": 0.2,
            },
            "parameterCount": offset,
        },
        "featureRecipe": {
            "source": "MediaPipe Holistic landmarks: both hands (21 each) + pose points [0,11,12,13,14,15,16]",
            "steps": [
                "keep frames where either hand has at least one visible x coordinate; need at least 3 frames",
                "multiply x by aspect (0.75)",
                "subtract the mean of both shoulders over kept frames; divide by the mean shoulder width",
                "resample frames to 32 by nearest index from linspace(0, n-1, 32)",
                "flatten positions, append hand flags, append per-frame movement with missing points as 0",
            ],
        },
        "scores": {
            "testTop1": config["test_top1"],
            "testTop3": config["test_top3"],
            "testRecordings": config["test_recordings"],
            "testSigners": config["test_signers"],
            "note": "Reported by the Kaggle notebook on held-out participants (unseen signers). Correctness has not been verified by an ASL-fluent reviewer.",
        },
        "sourceArtifacts": {
            "notebook": "ml/words/ishara_words_kaggle.ipynb",
            "config": "ml/words/words_config.json",
            "model": "ml/words/words_model.pt",
            "notebookSha256": sha256_file(SOURCE / "ishara_words_kaggle.ipynb"),
            "configSha256": sha256_file(SOURCE / "words_config.json"),
            "modelSha256": sha256_file(SOURCE / "words_model.pt"),
            "torchVersion": torch.__version__,
        },
    }
    (OUT / "model.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {OUT / 'weights.bin'} ({len(weights_bytes)} bytes)")
    print(f"Wrote {OUT / 'model.json'} ({offset} parameters)")


if __name__ == "__main__":
    main()
