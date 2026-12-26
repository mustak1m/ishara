"""Reference copy of the word model architecture and preprocessing.

Mirrors `ml/words/ishara_words_kaggle.ipynb` exactly. Used only to export
weights to the browser format and to generate parity fixtures; it never
retrains or changes the model.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

SEQ = 32
ASPECT = 0.75
POSE = [0, 11, 12, 13, 14, 15, 16]
POSE_COL = {p: 42 + i for i, p in enumerate(POSE)}
POINT_COUNT = 49
FEATURE_COUNT = 198


class Block(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(d, d, 5, padding=2),
            nn.BatchNorm1d(d),
            nn.GELU(),
            nn.Dropout(0.2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class WordNet(nn.Module):
    def __init__(self, classes: int, d: int = 192) -> None:
        super().__init__()
        self.stem = nn.Linear(FEATURE_COUNT, d)
        self.convs = nn.Sequential(Block(d), Block(d))
        self.pos = nn.Parameter(torch.zeros(1, SEQ, d))
        layer = nn.TransformerEncoderLayer(
            d, 4, d * 2, 0.2, "gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(d), nn.Dropout(0.3), nn.Linear(d, classes)
        )

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        h = self.convs(self.stem(f).transpose(1, 2)).transpose(1, 2)
        return self.head(self.encoder(h + self.pos).mean(1))


def preprocess_frames(frames: np.ndarray, aspect: float = ASPECT) -> np.ndarray | None:
    """(T, 49, 2) raw image landmarks with NaN for missing -> (32, 49, 2)."""
    p = np.asarray(frames, dtype=np.float32).copy()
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


def word_features(x: torch.Tensor) -> torch.Tensor:
    """(N, SEQ, 49, 2) -> (N, SEQ, 198): positions, hand flags, movement."""
    seen = ~torch.isnan(x[..., 0])
    p = torch.nan_to_num(x)
    flags = torch.stack(
        [seen[:, :, :21].any(2), seen[:, :, 21:42].any(2)], 2
    ).float()
    move = torch.zeros_like(p)
    move[:, 1:] = (p[:, 1:] - p[:, :-1]) * (seen[:, 1:] & seen[:, :-1])[..., None]
    return torch.cat([p.flatten(2), flags, move.flatten(2)], 2)
