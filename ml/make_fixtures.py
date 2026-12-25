#!/usr/bin/env python3
"""Regenerate tests/fixtures.json from the frozen joblib model.

This does not retrain anything and does not modify the joblib. It needs the
scikit-learn version that wrote the joblib (1.6.1); see ml/README.md.

Usage (from anywhere):
    python ml/make_fixtures.py
    python ml/make_fixtures.py --allow-version-mismatch
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import sklearn

EXPECTED_SKLEARN = "1.6.1"
LETTERS = list("ABCDEFGHIKLMNOPQRSTUVWXY")
ASPECTS = (4 / 3, 16 / 9, 3 / 4)
CASES_PER_ASPECT = 10
SEED = 0
TOLERANCE = 0.001

ROOT = Path(__file__).resolve().parent.parent
JOBLIB_PATH = ROOT / "ml" / "ishara_letters.joblib"
OUT_PATH = ROOT / "tests" / "fixtures.json"


def normalise(points, aspect):
    """Same maths as the notebook training code (float32, 4:3 assumed there)."""
    p = np.array(points, dtype=np.float32)
    p[:, 0] *= aspect
    p[:, 2] *= aspect
    p -= p[0]
    size = np.linalg.norm(p, axis=1).max()
    if not np.isfinite(size) or size <= 0:
        return None
    return (p / size).ravel()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate tests/fixtures.json from the frozen joblib.")
    parser.add_argument(
        "--allow-version-mismatch",
        action="store_true",
        help="generate with a scikit-learn version other than the recorded 1.6.1 and record it",
    )
    args = parser.parse_args()

    if sklearn.__version__ != EXPECTED_SKLEARN:
        message = (
            f"scikit-learn {sklearn.__version__} is active, but the joblib was written by "
            f"{EXPECTED_SKLEARN}. Use Python 3.12/3.13 with scikit-learn=={EXPECTED_SKLEARN} "
            "(see ml/README.md), or pass --allow-version-mismatch to record another version."
        )
        if not args.allow_version_mismatch:
            print(f"error: {message}", file=sys.stderr)
            return 1
        print(f"warning: {message}", file=sys.stderr)

    model = joblib.load(JOBLIB_PATH)
    classes = [LETTERS[i] for i in model.classes_]
    if classes != LETTERS:
        raise SystemExit(f"unexpected class order in joblib: {classes}")
    if getattr(model, "n_features_in_", None) != 63 or getattr(model, "n_outputs_", None) != 24:
        raise SystemExit("unexpected joblib input/output width; refusing to generate fixtures")

    shapes = [(c.shape, b.shape) for c, b in zip(model.coefs_, model.intercepts_)]
    expected = [((63, 256), (256,)), ((256, 128), (128,)), ((128, 24), (24,))]
    if [tuple(s) for s in shapes] != expected:
        raise SystemExit(f"unexpected joblib parameter shapes: {shapes}")

    rng = np.random.default_rng(SEED)
    cases = []
    for aspect in ASPECTS:
        for _ in range(CASES_PER_ASPECT):
            raw = rng.random((21, 3))
            features = normalise(raw, aspect)
            if features is None:
                raise SystemExit("normalise returned None for random input")
            proba = model.predict_proba(features[None])[0]
            cases.append(
                {
                    "raw": raw.tolist(),
                    "aspect": aspect,
                    "features": features.tolist(),
                    "proba": proba.tolist(),
                }
            )

    payload = {
        "meta": {
            "generator": "ml/make_fixtures.py",
            "description": (
                "Parity oracle: Python normalise + joblib predict_proba on seeded random hands. "
                "Generated file; do not edit by hand."
            ),
            "seed": SEED,
            "aspects": list(ASPECTS),
            "casesPerAspect": CASES_PER_ASPECT,
            "tolerance": TOLERANCE,
            "joblib": "ml/ishara_letters.joblib",
            "joblibSha256": sha256(JOBLIB_PATH),
            "sklearnVersion": sklearn.__version__,
            "numpyVersion": np.__version__,
            "joblibVersion": joblib.__version__,
            "pythonVersion": platform.python_version(),
        },
        "classes": classes,
        "cases": cases,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_PATH.relative_to(ROOT)}: {len(cases)} cases, {len(classes)} classes")
    print(
        f"python {platform.python_version()}, scikit-learn {sklearn.__version__}, "
        f"numpy {np.__version__}, joblib {joblib.__version__}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
