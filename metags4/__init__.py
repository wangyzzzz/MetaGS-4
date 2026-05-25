"""MetaGS-4 leave-one-dataset fusion utilities."""

from metags4.core import (
    BRANCH_METHODS,
    ReferenceRecord,
    fuse_predictions,
    load_reference_records,
    predict_dataset_leaveout_weights,
)
from metags4.pipeline import run_rice529_yield_from_plink
from metags4.trainers import build_trainer_backend

__all__ = [
    "BRANCH_METHODS",
    "ReferenceRecord",
    "fuse_predictions",
    "load_reference_records",
    "predict_dataset_leaveout_weights",
    "run_rice529_yield_from_plink",
    "build_trainer_backend",
]
