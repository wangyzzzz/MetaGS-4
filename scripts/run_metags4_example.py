from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from metags4.core import (
    BRANCH_METHODS,
    fuse_predictions,
    load_branch_predictions,
    load_reference_records,
    load_target_meta_features,
    pearson_r,
    predict_dataset_leaveout_weights,
    r2_score,
    write_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MetaGS-4 leave-one-dataset fusion on the example trait.")
    parser.add_argument("--reference-meta", default="data/reference/reference_metafeatures.csv")
    parser.add_argument("--reference-weights", default="data/reference/reference_branch_weights.csv")
    parser.add_argument("--target-meta", default="data/example/rice529_yield_metafeatures.csv")
    parser.add_argument("--branch-predictions", default="data/example/rice529_yield_branch_predictions.csv")
    parser.add_argument("--trait", default="Yield")
    parser.add_argument("--target-dataset", default="rice529")
    parser.add_argument("--outdir", default="results/example_yield")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    reference_records = load_reference_records(args.reference_meta, args.reference_weights)
    target_meta_features = load_target_meta_features(args.target_meta, args.trait)
    weights = predict_dataset_leaveout_weights(
        target_meta_features=target_meta_features,
        reference_records=reference_records,
        target_dataset=args.target_dataset,
        branch_methods=BRANCH_METHODS,
    )

    weight_rows = [{"method": method, "weight": weights[method]} for method in BRANCH_METHODS]
    write_csv(outdir / "metags4_predicted_weights.csv", weight_rows, ["method", "weight"])

    branch_predictions = load_branch_predictions(args.branch_predictions)
    fused = fuse_predictions(branch_predictions, weights)
    write_csv(outdir / "metags4_fused_predictions.csv", fused, ["sample_id", "trait", "fold", "y_true", "y_pred"])

    y_true = [float(row["y_true"]) for row in fused]
    y_pred = [float(row["y_pred"]) for row in fused]
    metrics = [
        {"metric": "n_samples", "value": len(fused)},
        {"metric": "pearson_r", "value": pearson_r(y_true, y_pred)},
        {"metric": "r2", "value": r2_score(y_true, y_pred)},
    ]
    write_csv(outdir / "metags4_metrics.csv", metrics, ["metric", "value"])

    print("Predicted MetaGS-4 weights:")
    for row in weight_rows:
        print(f"  {row['method']}: {row['weight']:.6f}")
    print(f"Wrote predictions and metrics to {outdir}")


if __name__ == "__main__":
    main()
