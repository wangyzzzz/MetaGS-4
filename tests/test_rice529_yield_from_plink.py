import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_fake_plink_dataset(root):
    prefix = root / "rice529"
    prefix.with_suffix(".bed").write_bytes(b"fake-bed")
    prefix.with_suffix(".bim").write_text(
        "\n".join(
            [
                "1 snp1 0 1 A G",
                "1 snp2 0 2 A G",
                "1 snp3 0 3 A G",
                "1 snp4 0 4 A G",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    prefix.with_suffix(".fam").write_text(
        "\n".join(
            [
                "rice529_0001 rice529_0001 0 0 0 -9",
                "rice529_0002 rice529_0002 0 0 0 -9",
                "rice529_0003 rice529_0003 0 0 0 -9",
                "rice529_0004 rice529_0004 0 0 0 -9",
                "rice529_0005 rice529_0005 0 0 0 -9",
                "rice529_0006 rice529_0006 0 0 0 -9",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    phenotype = root / "rice529_yield.csv"
    phenotype.write_text(
        "\n".join(
            [
                "sample_id,Yield",
                "rice529_0001,10",
                "rice529_0002,12",
                "rice529_0003,14",
                "rice529_0004,16",
                "rice529_0005,18",
                "rice529_0006,20",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return prefix, phenotype


class Rice529YieldFromPlinkTest(unittest.TestCase):
    def test_mock_backend_runs_from_plink_prefix_to_fusion_outputs(self):
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            prefix, phenotype = write_fake_plink_dataset(tmp)
            outdir = tmp / "out"
            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/run_rice529_yield_from_plink.py",
                    "--plink-prefix",
                    str(prefix),
                    "--phenotype",
                    str(phenotype),
                    "--target-meta",
                    "data/example/rice529_yield_metafeatures.csv",
                    "--trainer-backend",
                    "mock",
                    "--outdir",
                    str(outdir),
                ],
                cwd=repo_root,
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertIn("MetaGS-4 rice529-Yield run complete", result.stdout)

            branch_predictions = read_csv(outdir / "branch_predictions.csv")
            self.assertEqual(len(branch_predictions), 4 * 2)
            self.assertEqual(
                sorted(set(row["method"] for row in branch_predictions)),
                [
                    "1DCNN__GRM_All",
                    "BayesB__SNP_80",
                    "SVR__SNP_80",
                    "TabPFN__Merge_GWAS_95",
                ],
            )
            self.assertEqual(sorted(set(row["split"] for row in branch_predictions)), ["outer_test"])

            train_branch_predictions = read_csv(outdir / "train_branch_predictions.csv")
            self.assertEqual(sorted(set(row["split"] for row in train_branch_predictions)), ["inner_train"])

            val_branch_predictions = read_csv(outdir / "val_branch_predictions.csv")
            self.assertEqual(sorted(set(row["split"] for row in val_branch_predictions)), ["inner_val"])

            weights = read_csv(outdir / "metags4_predicted_weights.csv")
            self.assertAlmostEqual(sum(float(row["weight"]) for row in weights), 1.0)

            fused = read_csv(outdir / "metags4_fused_predictions.csv")
            self.assertEqual(len(fused), 2)
            self.assertEqual(set(fused[0]), {"sample_id", "trait", "fold", "y_true", "y_pred"})

            metrics = {row["metric"]: float(row["value"]) for row in read_csv(outdir / "metags4_metrics.csv")}
            self.assertEqual(metrics["n_samples"], 2)
            self.assertTrue(-1.0 <= metrics["pearson_r"] <= 1.0)

            manifest = read_csv(outdir / "run_manifest.csv")
            self.assertEqual(manifest[0]["trait"], "Yield")
            self.assertEqual(manifest[0]["trainer_backend"], "mock")


if __name__ == "__main__":
    unittest.main()
