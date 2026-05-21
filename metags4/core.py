from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path


BRANCH_METHODS = [
    "BayesB__SNP_80",
    "SVR__SNP_80",
    "1DCNN__GRM_All",
    "TabPFN__Merge_GWAS_95",
]


DATASET_PREFIXES = {
    "Cotton": "Cotton",
    "Maize": "Maize",
    "Millet": "Millet",
    "Rapeseed": "Rapeseed",
    "Rice": "Rice",
    "Wheat": "Wheat",
}


@dataclass(frozen=True)
class ReferenceRecord:
    trait: str
    dataset: str
    meta_features: dict[str, float]
    branch_weights: dict[str, float]


def infer_reference_dataset(trait: str) -> str:
    """Infer the source dataset for the 83-trait EGGPT reference panel."""
    if trait.startswith("pigeon_"):
        return "Pigeon"
    for prefix, dataset in DATASET_PREFIXES.items():
        if trait.startswith(f"{prefix}_"):
            return dataset
    if trait.endswith("_BeiJing_2013"):
        return "Soybean"
    raise ValueError(f"Cannot infer reference dataset from trait name: {trait}")


def _to_float(value: str) -> float:
    if value is None:
        return 0.0
    text = str(value).strip()
    if not text or text.upper() in {"NA", "NAN", "NULL"}:
        return 0.0
    try:
        number = float(text)
    except ValueError:
        return 0.0
    return number if math.isfinite(number) else 0.0


def _read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_reference_records(
    meta_feature_path: str | Path,
    branch_weight_path: str | Path,
    branch_methods: list[str] | None = None,
) -> list[ReferenceRecord]:
    """Load reference meta-features and trait-level oracle branch weights."""
    methods = list(branch_methods or BRANCH_METHODS)
    weights_by_trait: dict[str, dict[str, float]] = {}
    for row in _read_csv_rows(branch_weight_path):
        trait = row["trait"]
        method = row["method"]
        if method not in methods:
            continue
        weights_by_trait.setdefault(trait, {})[method] = _to_float(row["weight"])

    records: list[ReferenceRecord] = []
    for row in _read_csv_rows(meta_feature_path):
        trait = row["trait"]
        features = {
            key: _to_float(value)
            for key, value in row.items()
            if key != "trait"
        }
        raw_weights = {
            method: weights_by_trait.get(trait, {}).get(method, 0.0)
            for method in methods
        }
        records.append(
            ReferenceRecord(
                trait=trait,
                dataset=infer_reference_dataset(trait),
                meta_features=features,
                branch_weights=normalize_weights(raw_weights, methods),
            )
        )
    return records


def normalize_weights(weights: dict[str, float], branch_methods: list[str]) -> dict[str, float]:
    total = sum(max(0.0, float(weights.get(method, 0.0))) for method in branch_methods)
    if total <= 0.0:
        equal = 1.0 / len(branch_methods)
        return {method: equal for method in branch_methods}
    return {
        method: max(0.0, float(weights.get(method, 0.0))) / total
        for method in branch_methods
    }


def _scaled_feature_maps(
    reference_records: list[ReferenceRecord],
    target_meta_features: dict[str, float],
) -> tuple[list[str], dict[str, tuple[float, float]]]:
    feature_names = sorted(
        set(target_meta_features).union(
            *(set(record.meta_features) for record in reference_records)
        )
    )
    scales: dict[str, tuple[float, float]] = {}
    for name in feature_names:
        values = [record.meta_features.get(name, 0.0) for record in reference_records]
        values.append(target_meta_features.get(name, 0.0))
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        std = math.sqrt(variance) if variance > 0.0 else 1.0
        scales[name] = (mean, std)
    return feature_names, scales


def predict_dataset_leaveout_weights(
    target_meta_features: dict[str, float],
    reference_records: list[ReferenceRecord],
    target_dataset: str,
    branch_methods: list[str] | None = None,
) -> dict[str, float]:
    """Predict MetaGS-4 weights with the target dataset fully left out."""
    methods = list(branch_methods or BRANCH_METHODS)
    usable_records = [
        record for record in reference_records
        if record.dataset != target_dataset
    ]
    if not usable_records:
        raise ValueError(f"No reference records left after excluding dataset {target_dataset!r}")

    feature_names, scales = _scaled_feature_maps(usable_records, target_meta_features)
    raw_weights = {method: 0.0 for method in methods}
    score_sum = 0.0
    for record in usable_records:
        distance_sq = 0.0
        for name in feature_names:
            mean, std = scales[name]
            target_value = (target_meta_features.get(name, 0.0) - mean) / std
            ref_value = (record.meta_features.get(name, 0.0) - mean) / std
            distance_sq += (target_value - ref_value) ** 2
        score = 1.0 / (math.sqrt(distance_sq) + 1e-6)
        score_sum += score
        for method in methods:
            raw_weights[method] += score * record.branch_weights.get(method, 0.0)

    if score_sum > 0.0:
        raw_weights = {method: value / score_sum for method, value in raw_weights.items()}
    return normalize_weights(raw_weights, methods)


def load_target_meta_features(path: str | Path, trait: str) -> dict[str, float]:
    matches = [row for row in _read_csv_rows(path) if row["trait"] == trait]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one meta-feature row for {trait!r}, got {len(matches)}")
    row = matches[0]
    return {key: _to_float(value) for key, value in row.items() if key != "trait"}


def load_branch_predictions(path: str | Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in _read_csv_rows(path):
        rows.append(
            {
                "sample_id": row["sample_id"],
                "trait": row["trait"],
                "fold": int(float(row["fold"])),
                "method": row["method"],
                "y_true": _to_float(row["y_true"]),
                "y_pred": _to_float(row["y_pred"]),
            }
        )
    return rows


def fuse_predictions(
    branch_predictions: list[dict[str, object]],
    weights: dict[str, float],
) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, int], dict[str, object]] = {}
    for row in branch_predictions:
        key = (str(row["sample_id"]), str(row["trait"]), int(row["fold"]))
        item = grouped.setdefault(
            key,
            {
                "sample_id": row["sample_id"],
                "trait": row["trait"],
                "fold": int(row["fold"]),
                "y_true": float(row["y_true"]),
                "y_pred": 0.0,
            },
        )
        item["y_pred"] = float(item["y_pred"]) + float(weights.get(str(row["method"]), 0.0)) * float(row["y_pred"])
    return [grouped[key] for key in sorted(grouped)]


def pearson_r(values_a: list[float], values_b: list[float]) -> float:
    if len(values_a) != len(values_b) or len(values_a) < 2:
        return 0.0
    mean_a = sum(values_a) / len(values_a)
    mean_b = sum(values_b) / len(values_b)
    numerator = sum((a - mean_a) * (b - mean_b) for a, b in zip(values_a, values_b))
    denom_a = math.sqrt(sum((a - mean_a) ** 2 for a in values_a))
    denom_b = math.sqrt(sum((b - mean_b) ** 2 for b in values_b))
    if denom_a <= 0.0 or denom_b <= 0.0:
        return 0.0
    return numerator / (denom_a * denom_b)


def r2_score(y_true: list[float], y_pred: list[float]) -> float:
    if not y_true:
        return 0.0
    mean_y = sum(y_true) / len(y_true)
    ss_res = sum((y - pred) ** 2 for y, pred in zip(y_true, y_pred))
    ss_tot = sum((y - mean_y) ** 2 for y in y_true)
    if ss_tot <= 0.0:
        return 0.0
    return 1.0 - ss_res / ss_tot


def write_csv(path: str | Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
