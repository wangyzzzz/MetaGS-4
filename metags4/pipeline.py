from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import math
from typing import Any, Protocol

from metags4.core import BRANCH_METHODS, fuse_predictions, predict_dataset_leaveout_weights, pearson_r, r2_score
from metags4.predictions import write_csv
from metags4.plink import validate_plink_prefix, read_fam_sample_ids


@dataclass(frozen=True)
class TrainResult:
    method: str
    prediction_frame: Any
    train_prediction_frame: Any
    val_prediction_frame: Any | None = None


class TrainerBackend(Protocol):
    def run_bayes(self, *, plink_prefix: str | Path, phenotype_csv: str | Path, trait: str, train_ids: list[str], val_ids: list[str], test_ids: list[str], outdir: str | Path) -> TrainResult: ...
    def run_svr(self, *, plink_prefix: str | Path, phenotype_csv: str | Path, trait: str, train_ids: list[str], val_ids: list[str], test_ids: list[str], outdir: str | Path) -> TrainResult: ...
    def run_cnn(self, *, plink_prefix: str | Path, phenotype_csv: str | Path, trait: str, train_ids: list[str], val_ids: list[str], test_ids: list[str], outdir: str | Path) -> TrainResult: ...
    def run_tabpfn(self, *, plink_prefix: str | Path, phenotype_csv: str | Path, trait: str, train_ids: list[str], val_ids: list[str], test_ids: list[str], outdir: str | Path, gwas_alpha: float, meff_alpha: float) -> TrainResult: ...


def _read_pheno_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _load_trait_targets(phenotype_csv: str | Path, trait: str) -> dict[str, float]:
    rows = _read_pheno_rows(phenotype_csv)
    targets: dict[str, float] = {}
    for row in rows:
        value = row.get(trait, "")
        if value in ("", "NA", "NaN", "nan", None):
            continue
        try:
            targets[str(row["sample_id"])] = float(value)
        except (TypeError, ValueError):
            continue
    return targets


def _split_ids(sample_ids: list[str], outer_folds: int = 5, inner_fraction: float = 0.2, seed: int = 123) -> tuple[list[str], list[str], list[str]]:
    if len(sample_ids) < 3:
        raise ValueError("样本数不足以划分 inner_train/inner_val/outer_test")
    import random

    rng = random.Random(seed)
    shuffled = sample_ids[:]
    rng.shuffle(shuffled)
    resolved_outer_folds = min(outer_folds, len(shuffled))
    fold_size = max(1, math.ceil(len(shuffled) / resolved_outer_folds))
    outer_test = shuffled[:fold_size]
    outer_train = shuffled[fold_size:]
    inner_val_size = max(1, int(round(len(outer_train) * inner_fraction)))
    inner_val = outer_train[:inner_val_size]
    inner_train = outer_train[inner_val_size:]
    if not inner_train:
        inner_train = outer_train[:-1]
        inner_val = outer_train[-1:]
    return inner_train, inner_val, outer_test


def _write_manifest(outdir: Path, rows: list[dict[str, object]]) -> None:
    write_csv(outdir / "run_manifest.csv", rows, list(rows[0].keys()) if rows else [])


def _rows_from_frame(frame: Any) -> list[dict[str, object]]:
    if frame is None:
        return []
    if isinstance(frame, list):
        return [dict(row) for row in frame]
    if hasattr(frame, "to_dict"):
        return [dict(row) for row in frame.to_dict(orient="records")]
    raise TypeError(f"Unsupported prediction frame type: {type(frame)!r}")


def _branch_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    branch_rows: list[dict[str, object]] = []
    for row in rows:
        method = row.get("method")
        if method is None:
            method = f"{row['model']}__{row['feature_branch']}"
        split = row.get("split", "outer_test")
        branch_rows.append(
            {
                "sample_id": row["sample_id"],
                "trait": row["trait"],
                "fold": row["fold"],
                "method": method,
                "split": split,
                "y_true": row["y_true"],
                "y_pred": row["y_pred"],
            }
        )
    return branch_rows


def run_rice529_yield_from_plink(
    *,
    plink_prefix: str | Path,
    phenotype_csv: str | Path,
    target_meta_features_csv: str | Path,
    outdir: str | Path,
    trainer_backend: TrainerBackend,
    gwas_alpha: float = 0.05,
    meff_alpha: float = 1.0,
) -> dict[str, object]:
    prefix = validate_plink_prefix(plink_prefix)
    sample_ids = read_fam_sample_ids(prefix.prefix)
    trait = "Yield"
    targets = _load_trait_targets(phenotype_csv, trait)
    matched_ids = [sid for sid in sample_ids if sid in targets]
    if len(matched_ids) < 2:
        raise ValueError("PLINK 与 phenotype 没有足够重叠样本")

    inner_train_ids, inner_val_ids, outer_test_ids = _split_ids(matched_ids)
    output_root = Path(outdir)
    output_root.mkdir(parents=True, exist_ok=True)

    branch_results = [
        trainer_backend.run_bayes(
            plink_prefix=plink_prefix,
            phenotype_csv=phenotype_csv,
            trait=trait,
            train_ids=inner_train_ids,
            val_ids=inner_val_ids,
            test_ids=outer_test_ids,
            outdir=output_root / "models" / "bayes",
        ),
        trainer_backend.run_svr(
            plink_prefix=plink_prefix,
            phenotype_csv=phenotype_csv,
            trait=trait,
            train_ids=inner_train_ids,
            val_ids=inner_val_ids,
            test_ids=outer_test_ids,
            outdir=output_root / "models" / "svr",
        ),
        trainer_backend.run_cnn(
            plink_prefix=plink_prefix,
            phenotype_csv=phenotype_csv,
            trait=trait,
            train_ids=inner_train_ids,
            val_ids=inner_val_ids,
            test_ids=outer_test_ids,
            outdir=output_root / "models" / "cnn",
        ),
        trainer_backend.run_tabpfn(
            plink_prefix=plink_prefix,
            phenotype_csv=phenotype_csv,
            trait=trait,
            train_ids=inner_train_ids,
            val_ids=inner_val_ids,
            test_ids=outer_test_ids,
            outdir=output_root / "models" / "tabpfn",
            gwas_alpha=gwas_alpha,
            meff_alpha=meff_alpha,
        ),
    ]

    prediction_rows: list[dict[str, object]] = []
    train_prediction_rows: list[dict[str, object]] = []
    val_prediction_rows: list[dict[str, object]] = []
    for result in branch_results:
        prediction_rows.extend(_rows_from_frame(result.prediction_frame))
        train_prediction_rows.extend(_rows_from_frame(result.train_prediction_frame))
        if result.val_prediction_frame is not None:
            val_prediction_rows.extend(_rows_from_frame(result.val_prediction_frame))

    branch_rows = _branch_rows(prediction_rows)
    train_branch_rows = _branch_rows(train_prediction_rows)
    val_branch_rows = _branch_rows(val_prediction_rows)
    write_csv(output_root / "branch_predictions.csv", branch_rows, ["sample_id", "trait", "fold", "method", "split", "y_true", "y_pred"])
    write_csv(output_root / "train_branch_predictions.csv", train_branch_rows, ["sample_id", "trait", "fold", "method", "split", "y_true", "y_pred"])
    if val_branch_rows:
        write_csv(output_root / "val_branch_predictions.csv", val_branch_rows, ["sample_id", "trait", "fold", "method", "split", "y_true", "y_pred"])

    target_meta_weights = predict_dataset_leaveout_weights(
        target_meta_features=_load_target_meta_features(target_meta_features_csv, trait),
        reference_records=_load_reference_records(output_root),
        target_dataset="rice529",
        branch_methods=BRANCH_METHODS,
    )
    weight_rows = [{"method": method, "weight": target_meta_weights[method]} for method in BRANCH_METHODS]
    write_csv(output_root / "metags4_predicted_weights.csv", weight_rows, ["method", "weight"])

    fused_rows = fuse_predictions(branch_rows, target_meta_weights)
    write_csv(output_root / "metags4_fused_predictions.csv", fused_rows, ["sample_id", "trait", "fold", "y_true", "y_pred"])

    y_true = [float(row["y_true"]) for row in fused_rows]
    y_pred = [float(row["y_pred"]) for row in fused_rows]
    metrics = [
        {"metric": "n_samples", "value": len(fused_rows)},
        {"metric": "pearson_r", "value": pearson_r(y_true, y_pred)},
        {"metric": "r2", "value": r2_score(y_true, y_pred)},
    ]
    write_csv(output_root / "metags4_metrics.csv", metrics, ["metric", "value"])

    _write_manifest(
        output_root,
        [
            {
                "trait": trait,
                "outer_train_size": len(inner_train_ids) + len(inner_val_ids),
                "inner_train_size": len(inner_train_ids),
                "inner_val_size": len(inner_val_ids),
                "outer_test_size": len(outer_test_ids),
                "trainer_backend": getattr(trainer_backend, "name", trainer_backend.__class__.__name__),
            }
        ],
    )

    return {
        "branch_predictions": branch_rows,
        "train_predictions": train_branch_rows,
        "val_predictions": val_branch_rows,
        "fused_predictions": fused_rows,
        "metrics": metrics,
        "weights": target_meta_weights,
    }


def _load_reference_records(output_root: Path):
    from metags4.core import load_reference_records

    project_root = Path(__file__).resolve().parents[1]
    return load_reference_records(
        project_root / "data/reference/reference_metafeatures.csv",
        project_root / "data/reference/reference_branch_weights.csv",
    )


def _load_target_meta_features(path: str | Path, trait: str):
    from metags4.core import load_target_meta_features

    return load_target_meta_features(path, trait)
