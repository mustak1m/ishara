"""Generate parity fixtures for the 245-class v2 word model.

Does not train anything. The fixtures record raw landmark frames at several
video aspect ratios, the expected 32 x 198 features produced by the notebook's
`preprocess()` + `features()` rules (with x scaled by aspect), and the softmax
probabilities produced by the frozen `words_model.onnx`.

Usage:
    python ml/words250/make_word_fixtures.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "ml" / "words250"
OUT = ROOT / "tests" / "word-fixtures.json"

SEQ = 32
POSE = [0, 11, 12, 13, 14, 15, 16]
FEATURE_COUNT = 198


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def random_frames(rng: np.random.Generator, frame_count: int, mode: int) -> np.ndarray:
    frames = np.full((frame_count, 49, 2), np.nan, dtype=np.float32)
    for t in range(frame_count):
        # Pose: shoulders and elbows/wrists mostly present; some holes.
        if mode == 0 or t % 4 != 3:
            for col in range(42, 49):
                frames[t, col] = rng.uniform(0.1, 0.9, size=2)
        if mode == 1 and t == 1:
            # Only left shoulder present in this frame (nanmean over coordinates).
            frames[t, 44] = rng.uniform(0.1, 0.9, size=2)
        # Hands: left, right, both, none patterns.
        if mode in (0, 2) or t % 2 == 0:
            frames[t, 0:21] = rng.uniform(0.05, 0.95, size=(21, 2))
        if mode in (1, 2) or t % 3 == 0:
            frames[t, 21:42] = rng.uniform(0.05, 0.95, size=(21, 2))
        if mode == 3 and t in (0, 1):
            frames[t, 0:42] = np.nan  # dropped because no hand in that frame
    return frames


def preprocess(p: np.ndarray, aspect: float) -> np.ndarray | None:
    has_hand = ~np.isnan(p[:, :42, 0]).all(axis=1)
    if has_hand.sum() < 3:
        return None
    p = p[has_hand].copy()
    p[:, :, 0] *= aspect
    shoulders = p[:, [43, 44]]
    if np.isnan(shoulders).all():
        return None
    centre = np.nanmean(shoulders, axis=(0, 1))
    width = np.nanmean(np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=1))
    if not width > 0:
        return None
    p = (p - centre) / width
    return p[np.linspace(0, len(p) - 1, SEQ).round().astype(int)]


def features(x: np.ndarray) -> np.ndarray:
    seen = ~np.isnan(x[..., 0])
    p = np.nan_to_num(x)
    flags = np.stack(
        [seen[:, :21].any(axis=1), seen[:, 21:42].any(axis=1)], axis=1
    ).astype(np.float32)
    move = np.zeros_like(p)
    move[1:] = (p[1:] - p[:-1]) * (seen[1:] & seen[:-1])[..., None]
    return np.concatenate(
        [p.reshape(len(x), -1), flags, move.reshape(len(x), -1)], axis=1
    ).astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max()
    exps = np.exp(shifted)
    return (exps / exps.sum()).astype(np.float64)


def json_number(value: float) -> float | None:
    return None if np.isnan(value) else float(value)


def frames_to_json(frames: np.ndarray) -> list[list[list[float | None]]]:
    return [
        [[json_number(float(p[0])), json_number(float(p[1]))] for p in frame]
        for frame in frames
    ]


def main() -> None:
    config = json.loads((SOURCE / "words_config.json").read_text(encoding="utf-8"))
    session = ort.InferenceSession(
        str(SOURCE / "words_model.onnx"),
        providers=["CPUExecutionProvider"],
    )

    rng = np.random.default_rng(0)
    plans = [
        ("left-hand-pose-aspect-0.75", 8, 0, 0.75),
        ("right-hand-pose-aspect-4-3", 10, 1, 4 / 3),
        ("both-hands-aspect-3-4", 12, 2, 3 / 4),
        ("dropped-empty-frames-aspect-16-9", 9, 3, 16 / 9),
    ]
    cases = []
    for name, frame_count, mode, aspect in plans:
        raw = random_frames(rng, frame_count, mode)
        prepared = preprocess(raw, aspect)
        assert prepared is not None, name
        feature_vector = features(prepared)[None].astype(np.float32)
        assert feature_vector.shape == (1, SEQ, FEATURE_COUNT)
        logits = session.run(["logits"], {"features": feature_vector})[0][0]
        proba = softmax(logits)
        assert len(proba) == len(config["words"]), name
        cases.append(
            {
                "name": name,
                "aspect": aspect,
                "frames": frames_to_json(raw),
                "features": feature_vector[0].reshape(-1).tolist(),
                "logits": logits.astype(float).tolist(),
                "proba": proba.tolist(),
            }
        )

    fixtures = {
        "meta": {
            "generator": "ml/words250/make_word_fixtures.py",
            "seed": 0,
            "tolerance": 0.001,
            "featureTolerance": 1e-5,
            "onnxruntimeVersion": ort.__version__,
            "modelSha256": sha256_file(SOURCE / "words_model.onnx"),
            "configSha256": sha256_file(SOURCE / "words_config.json"),
            "seq": SEQ,
            "posePoints": POSE,
            "trainingAspect": config["aspect"],
            "cases": len(cases),
        },
        "classes": config["words"],
        "cases": cases,
    }
    OUT.write_text(json.dumps(fixtures, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes, {len(cases)} cases)")


if __name__ == "__main__":
    main()
