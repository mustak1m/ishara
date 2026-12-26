"""Generate parity fixtures for the browser word model from PyTorch.

Does not train anything. The fixtures record raw landmark frames, the
expected preprocessed 32x198 features, and expected softmax probabilities
from the frozen `words_model.pt`.

Usage:
    python ml/words/make_word_fixtures.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from wordnet import ASPECT, POSE, SEQ, WordNet, preprocess_frames, word_features

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "ml" / "words"
OUT = ROOT / "tests" / "word-fixtures.json"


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


def json_number(value: float) -> float | None:
    return None if np.isnan(value) else float(value)


def frames_to_json(frames: np.ndarray) -> list[list[list[float | None]]]:
    return [
        [[json_number(float(p[0])), json_number(float(p[1]))] for p in frame]
        for frame in frames
    ]


def main() -> None:
    config = json.loads((SOURCE / "words_config.json").read_text(encoding="utf-8"))
    state = torch.load(SOURCE / "words_model.pt", map_location="cpu", weights_only=True)
    model = WordNet(len(config["words"]))
    model.load_state_dict(state)
    model.eval()

    rng = np.random.default_rng(0)
    plans = [
        ("left-hand-pose", 8, 0),
        ("right-hand-pose", 10, 1),
        ("both-hands", 12, 2),
        ("dropped-empty-frames", 9, 3),
    ]
    cases = []
    for name, frame_count, mode in plans:
        raw = random_frames(rng, frame_count, mode)
        prepared = preprocess_frames(raw)
        assert prepared is not None, name
        x = torch.tensor(prepared)[None]
        f = word_features(x)
        with torch.no_grad():
            proba = model(f).softmax(1)[0].tolist()
        cases.append(
            {
                "name": name,
                "frames": frames_to_json(raw),
                "features": f[0].reshape(-1).tolist(),
                "proba": proba,
            }
        )

    fixtures = {
        "meta": {
            "generator": "ml/words/make_word_fixtures.py",
            "seed": 0,
            "tolerance": 0.001,
            "featureTolerance": 1e-5,
            "torchVersion": torch.__version__,
            "modelSha256": sha256_file(SOURCE / "words_model.pt"),
            "configSha256": sha256_file(SOURCE / "words_config.json"),
            "seq": SEQ,
            "aspect": ASPECT,
            "posePoints": POSE,
            "cases": len(cases),
        },
        "classes": config["words"],
        "cases": cases,
    }
    OUT.write_text(json.dumps(fixtures, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes, {len(cases)} cases)")


if __name__ == "__main__":
    main()
