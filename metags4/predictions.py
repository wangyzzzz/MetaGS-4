from __future__ import annotations

import csv
from pathlib import Path

PREDICTION_COLUMNS = [
    "sample_id",
    "y_true",
    "y_pred",
    "trait",
    "fold",
    "model",
    "feature_branch",
    "split",
]


def build_prediction_frame(
    sample_ids: list[str],
    y_true: list[float],
    y_pred: list[float],
    trait: str,
    fold: int,
    model: str,
    feature_branch: str,
    split: str = "outer_test",
):
    import pandas as pd

    frame = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "y_true": y_true,
            "y_pred": y_pred,
            "trait": [trait] * len(sample_ids),
            "fold": [fold] * len(sample_ids),
            "model": [model] * len(sample_ids),
            "feature_branch": [feature_branch] * len(sample_ids),
            "split": [split] * len(sample_ids),
        }
    )
    return frame[PREDICTION_COLUMNS]


def write_csv(path: str | Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
