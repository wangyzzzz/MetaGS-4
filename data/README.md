# Data Notes

`reference/reference_metafeatures.csv` is the delivery meta-feature table for the 83-trait reference panel. It combines:

- `center_features.xlsx`
- `train_behavior_features_trait_level.csv`

`reference/reference_branch_weights.csv` contains the trait-level oracle labels used to train/predict MetaGS-4 branch weights. It has one row per `(trait, branch_method)`.

No raw 83-trait branch prediction files are included in this repository.

The rice529 `Yield` example is included only as a compact runnable demonstration of the MetaGS-4 prediction interface. The completed outer-test summary for this trait is stored in `example/rice529_yield_outer_test_summary.csv`.
