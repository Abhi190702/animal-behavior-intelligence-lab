"""Supervised workflow; importing this module does not import scikit-learn."""

from abil.ml.workflow import (
    FeatureCollection,
    MLConfig,
    evaluate_registered_model,
    extract_collection,
    generate_ml_demo,
    predict_collection,
    stage_uploaded_collection,
    train_collection,
)

__all__ = [
    "FeatureCollection",
    "MLConfig",
    "evaluate_registered_model",
    "extract_collection",
    "generate_ml_demo",
    "predict_collection",
    "stage_uploaded_collection",
    "train_collection",
]
