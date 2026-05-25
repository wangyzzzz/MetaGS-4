from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from metags4.pipeline import run_rice529_yield_from_plink
from metags4.trainers import build_trainer_backend


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run rice529-Yield MetaGS-4 from a PLINK prefix.")
    parser.add_argument("--plink-prefix", required=True, help="PLINK prefix, without .bed/.bim/.fam suffix")
    parser.add_argument("--phenotype", required=True, help="CSV with sample_id and Yield columns")
    parser.add_argument("--target-meta", default="data/example/rice529_yield_metafeatures.csv")
    parser.add_argument("--outdir", default="results/rice529_yield_from_plink")
    parser.add_argument("--trainer-backend", choices=["mock", "real"], default="mock")
    parser.add_argument("--four-fm-cli-root", default=None, help="Required for --trainer-backend real")
    parser.add_argument("--cnn-device", default="cuda:0")
    parser.add_argument("--tabpfn-device", default="cuda:0")
    parser.add_argument("--python-bin", default=None)
    parser.add_argument("--gwas-alpha", type=float, default=0.05)
    parser.add_argument("--meff-alpha", type=float, default=1.0, help="TabPFN GWAS cutoff alpha; 1.0 means 1/Meff")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    backend = build_trainer_backend(
        args.trainer_backend,
        outdir=outdir,
        four_fm_cli_root=args.four_fm_cli_root,
        tabpfn_gwas_alpha=args.meff_alpha,
        cnn_device=args.cnn_device,
        tabpfn_device=args.tabpfn_device,
        python_bin=args.python_bin,
    )
    result = run_rice529_yield_from_plink(
        plink_prefix=args.plink_prefix,
        phenotype_csv=args.phenotype,
        target_meta_features_csv=args.target_meta,
        outdir=outdir,
        trainer_backend=backend,
        gwas_alpha=args.gwas_alpha,
        meff_alpha=args.meff_alpha,
    )
    metrics = {row["metric"]: row["value"] for row in result["metrics"]}
    print("MetaGS-4 rice529-Yield run complete")
    print(f"  outdir: {outdir}")
    print(f"  backend: {args.trainer_backend}")
    print(f"  n_samples: {metrics['n_samples']}")
    print(f"  pearson_r: {float(metrics['pearson_r']):.6f}")
    print(f"  r2: {float(metrics['r2']):.6f}")


if __name__ == "__main__":
    main()
