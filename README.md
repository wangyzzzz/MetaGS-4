# MetaGS-4

MetaGS-4 is a lightweight implementation of the leave-one-dataset shot0 fusion used in the MetaGS-4 delivery package.
It also ships a single-trait, PLINK-first entry point for `rice529-Yield`.

The four branches are:

- `BayesB__SNP_80`
- `SVR__SNP_80`
- `1DCNN__GRM_All`
- `TabPFN__Merge_GWAS_95`

For a target trait, MetaGS-4 predicts the four branch weights from trait-level meta-features, then linearly fuses the branch predictions. In the shot0 setting used here, all reference traits from the target dataset are excluded before predicting weights.

## Repository Contents

- `metags4/`: standard-library Python implementation of weight prediction, fusion, and simple metrics.
- `data/reference/reference_metafeatures.csv`: the 83-trait reference meta-feature table. This is the complete `center_features + train_behavior_features_trait_level` version used by the current shot0 logic.
- `data/reference/train_behavior_features_trait_level.csv`: the train-behavior feature component kept separately for auditability.
- `data/reference/reference_branch_weights.csv`: trait-level oracle labels for the four MetaGS-4 branches.
- `data/example/rice529_yield_metafeatures.csv`: rice529 `Yield` meta-features for the example target trait.
- `data/example/rice529_yield_branch_predictions.csv`: compact example branch predictions showing the expected input format.
- `data/example/rice529_yield_outer_test_summary.csv`: completed outer-test summary for the selected rice529 `Yield` trait.

The repository intentionally does not include the raw 83-trait prediction files. Only the reference meta-features and branch-weight labels are retained.

## Run The Example

```bash
python3 scripts/run_metags4_example.py
```

This writes:

- `results/example_yield/metags4_predicted_weights.csv`
- `results/example_yield/metags4_fused_predictions.csv`
- `results/example_yield/metags4_metrics.csv`

## Run `rice529-Yield` From PLINK

The new entry point starts from a PLINK prefix and a phenotype CSV:

```bash
python3 scripts/run_rice529_yield_from_plink.py \
  --plink-prefix /path/to/rice529 \
  --phenotype /path/to/rice529_yield.csv \
  --target-meta data/example/rice529_yield_metafeatures.csv \
  --trainer-backend mock
```

Use `--trainer-backend real` to delegate branch training to the existing `four_fm_cli` pipeline. In that mode, pass `--four-fm-cli-root /path/to/four_fm_cli`, plus optional `--cnn-device` and `--tabpfn-device`.

## Use Your Own Trait

Prepare two CSV files:

- A one-row target meta-feature file with the same columns as `data/reference/reference_metafeatures.csv`.
- A branch-prediction file with columns `sample_id,trait,fold,method,y_true,y_pred`.

Then run:

```bash
python3 scripts/run_metags4_example.py \
  --target-meta path/to/target_metafeatures.csv \
  --branch-predictions path/to/branch_predictions.csv \
  --trait YourTrait \
  --target-dataset YourDatasetName \
  --outdir results/your_trait
```

`--target-dataset` must match the dataset label you want to leave out from the reference panel. For the bundled rice529 example, the target dataset is `rice529`, which is not part of the 83-trait reference panel, so no 83-trait reference rows are removed by that name.

## Example Trait Choice

The bundled rice529 example uses `Yield`, because in the completed rice529 outer-test summary it had the largest MetaGS-4 shot0 relative improvement over the best of `GBLUP`, `BayesA`, `BayesB`, and `BayesLasso` among rice529 traits:

- MetaGS-4 shot0 Pearson: `0.5121807199`
- Best baseline Pearson: `0.4838691039`
- Relative improvement: about `5.85%`
