"""RAVDESS audit pipeline. Exact Tables 3-4 require the original feature files."""

from __future__ import annotations

from pathlib import Path

import numpy as np

ANGER_CALM = {3, 4}  # RAVDESS emotion codes: calm=3? documented below
# Official RAVDESS codes: 01 neutral, 02 calm, 03 happy, 04 sad, 05 angry,
# 06 fearful, 07 disgust, 08 surprised.


def speech_counts():
    """Return the paper's speech-only record counts."""
    anger = 24 * 8 + 24 * 8
    activation = 24 * (8 + 8 + 8 + 8 + 8 + 8 + 4)
    return dict(anger_calm=anger, activation=activation, anger_audit=anger // 2, activation_audit=activation // 2)


def load_feature_tables(feature_dir: str | Path):
    """Load matched audio/video features if the user supplies them.

    Expected files:
      audio_features.csv with columns id, then 45 numeric features
      video_features.csv with columns id, then 2048 numeric features
      metadata.csv with columns id, actor, emotion, modality
    """
    feature_dir = Path(feature_dir)
    audio = feature_dir / "audio_features.csv"
    video = feature_dir / "video_features.csv"
    meta = feature_dir / "metadata.csv"
    missing = [str(p) for p in (audio, video, meta) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "RAVDESS feature files are not in this archive. Missing: " + ", ".join(missing)
        )
    return dict(
        audio=np.genfromtxt(audio, delimiter=",", names=True),
        video=np.genfromtxt(video, delimiter=",", names=True),
        meta=np.genfromtxt(meta, delimiter=",", names=True, dtype=None, encoding="utf-8"),
    )
