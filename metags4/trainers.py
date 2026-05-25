from __future__ import annotations

import csv
from pathlib import Path
import subprocess
import sys

from metags4.pipeline import TrainResult
from metags4.predictions import PREDICTION_COLUMNS


BRANCH_TO_MODEL = {
    "BayesB__SNP_80": ("BayesB", "SNP_80"),
    "SVR__SNP_80": ("SVR", "SNP_80"),
    "1DCNN__GRM_All": ("1DCNN", "GRM_All"),
    "TabPFN__Merge_GWAS_95": ("TabPFN", "Merge_GWAS_95"),
}


def _read_trait_targets(phenotype_csv: str | Path, trait: str) -> dict[str, float]:
    with Path(phenotype_csv).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        targets: dict[str, float] = {}
        for row in reader:
            value = row.get(trait, "")
            if value in ("", "NA", "NaN", "nan", None):
                continue
            targets[str(row["sample_id"])] = float(value)
    return targets


def _prediction_rows(
    *,
    sample_ids: list[str],
    targets: dict[str, float],
    trait: str,
    method: str,
    split: str,
    scale: float,
    offset: float,
) -> list[dict[str, object]]:
    model, feature_branch = BRANCH_TO_MODEL[method]
    rows = []
    for index, sample_id in enumerate(sample_ids):
        y_true = float(targets[sample_id])
        rows.append(
            {
                "sample_id": sample_id,
                "y_true": y_true,
                "y_pred": (y_true * scale) + offset + (index * 0.01),
                "trait": trait,
                "fold": 0,
                "model": model,
                "feature_branch": feature_branch,
                "split": split,
            }
        )
    return rows


class MockTrainerBackend:
    """Deterministic lightweight backend used by tests and local demos."""

    name = "mock"

    def __init__(self, *, fold: int = 0):
        self.fold = fold
        self._params = {
            "BayesB__SNP_80": (0.88, 0.25),
            "SVR__SNP_80": (0.92, -0.10),
            "1DCNN__GRM_All": (0.96, 0.05),
            "TabPFN__Merge_GWAS_95": (1.02, -0.20),
        }

    def _run(
        self,
        *,
        method: str,
        plink_prefix: str | Path | None = None,
        phenotype_csv: str | Path,
        trait: str,
        train_ids: list[str],
        val_ids: list[str],
        test_ids: list[str],
        outdir: str | Path | None = None,
        **_: object,
    ) -> TrainResult:
        targets = _read_trait_targets(phenotype_csv, trait)
        scale, offset = self._params[method]
        return TrainResult(
            method=method,
            prediction_frame=_prediction_rows(
                sample_ids=test_ids,
                targets=targets,
                trait=trait,
                method=method,
                split="outer_test",
                scale=scale,
                offset=offset,
            ),
            train_prediction_frame=_prediction_rows(
                sample_ids=train_ids,
                targets=targets,
                trait=trait,
                method=method,
                split="inner_train",
                scale=scale,
                offset=offset,
            ),
            val_prediction_frame=_prediction_rows(
                sample_ids=val_ids,
                targets=targets,
                trait=trait,
                method=method,
                split="inner_val",
                scale=scale,
                offset=offset,
            ),
        )

    def run_bayes(self, **kwargs) -> TrainResult:
        return self._run(method="BayesB__SNP_80", **kwargs)

    def run_svr(self, **kwargs) -> TrainResult:
        return self._run(method="SVR__SNP_80", **kwargs)

    def run_cnn(self, **kwargs) -> TrainResult:
        return self._run(method="1DCNN__GRM_All", **kwargs)

    def run_tabpfn(self, **kwargs) -> TrainResult:
        kwargs.pop("gwas_alpha", None)
        kwargs.pop("meff_alpha", None)
        return self._run(method="TabPFN__Merge_GWAS_95", **kwargs)


def _read_prediction_csv(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(f"缺少模型预测文件: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [{column: row[column] for column in PREDICTION_COLUMNS if column in row} for row in rows]


class FourFmCliTrainerBackend:
    """Adapter around the existing four_fm_cli single-trait pipeline."""

    name = "real"

    def __init__(
        self,
        *,
        four_fm_cli_root: str | Path,
        run_root: str | Path,
        tabpfn_gwas_alpha: float = 1.0,
        cnn_device: str = "cuda:0",
        tabpfn_device: str = "cuda:0",
        python_bin: str | Path | None = None,
    ):
        self.four_fm_cli_root = Path(four_fm_cli_root)
        self.run_root = Path(run_root)
        self.tabpfn_gwas_alpha = float(tabpfn_gwas_alpha)
        self.cnn_device = cnn_device
        self.tabpfn_device = tabpfn_device
        self.python_bin = str(python_bin or sys.executable)
        self._has_run = False

    def _script_path(self) -> Path:
        script = self.four_fm_cli_root / "scripts" / "run_rice529_full.py"
        if not script.exists():
            raise FileNotFoundError(f"找不到 four_fm_cli rice529 脚本: {script}")
        return script

    def _run_once(self, *, plink_prefix: str | Path, trait: str) -> None:
        if self._has_run:
            return
        cmd = [
            self.python_bin,
            str(self._script_path()),
            "--dataset",
            "rice529",
            "--traits",
            trait,
            "--run-root",
            str(self.run_root),
            "--plink-prefix",
            str(plink_prefix),
            "--model-scope",
            "full",
            "--cnn-device",
            self.cnn_device,
            "--tabpfn-device",
            self.tabpfn_device,
            "--gwas-alpha",
            str(self.tabpfn_gwas_alpha),
        ]
        subprocess.run(cmd, check=True)
        self._has_run = True

    def _load_result(self, *, method: str, trait: str, fold: int = 0) -> TrainResult:
        prediction_root = self.run_root / "run_out"
        filename = f"{method}.csv"
        return TrainResult(
            method=method,
            prediction_frame=_read_prediction_csv(
                prediction_root / "predictions" / trait / f"fold_{fold}" / filename
            ),
            train_prediction_frame=_read_prediction_csv(
                prediction_root / "train_predictions" / trait / f"fold_{fold}" / filename
            ),
            val_prediction_frame=_read_prediction_csv(
                prediction_root / "val_predictions" / trait / f"fold_{fold}" / filename
            ),
        )

    def run_bayes(self, **kwargs) -> TrainResult:
        self._run_once(plink_prefix=kwargs["plink_prefix"], trait=kwargs["trait"])
        return self._load_result(method="BayesB__SNP_80", trait=kwargs["trait"])

    def run_svr(self, **kwargs) -> TrainResult:
        self._run_once(plink_prefix=kwargs["plink_prefix"], trait=kwargs["trait"])
        return self._load_result(method="SVR__SNP_80", trait=kwargs["trait"])

    def run_cnn(self, **kwargs) -> TrainResult:
        self._run_once(plink_prefix=kwargs["plink_prefix"], trait=kwargs["trait"])
        return self._load_result(method="1DCNN__GRM_All", trait=kwargs["trait"])

    def run_tabpfn(self, **kwargs) -> TrainResult:
        self._run_once(plink_prefix=kwargs["plink_prefix"], trait=kwargs["trait"])
        return self._load_result(method="TabPFN__Merge_GWAS_95", trait=kwargs["trait"])


def build_trainer_backend(
    name: str,
    *,
    outdir: str | Path,
    four_fm_cli_root: str | Path | None = None,
    tabpfn_gwas_alpha: float = 1.0,
    cnn_device: str = "cuda:0",
    tabpfn_device: str = "cuda:0",
    python_bin: str | Path | None = None,
):
    if name == "mock":
        return MockTrainerBackend()
    if name == "real":
        if four_fm_cli_root is None:
            raise ValueError("--four-fm-cli-root 是 real 后端必需参数")
        return FourFmCliTrainerBackend(
            four_fm_cli_root=four_fm_cli_root,
            run_root=Path(outdir) / "four_fm_cli_run",
            tabpfn_gwas_alpha=tabpfn_gwas_alpha,
            cnn_device=cnn_device,
            tabpfn_device=tabpfn_device,
            python_bin=python_bin,
        )
    raise ValueError(f"未知 trainer backend: {name}")
