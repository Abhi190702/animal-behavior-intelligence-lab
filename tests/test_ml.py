"""Independent feature arithmetic and grouped supervised-workflow checks."""

import importlib.util
import json
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from abil.errors import InputValidationError
from abil.ml.workflow import (
    ANNOTATION_COLUMNS,
    FEATURE_NAMES,
    FeatureCollection,
    MLConfig,
    evaluate_features,
    evaluate_registered_model,
    extract_collection,
    extract_windows,
    feature_schema,
    generate_ml_demo,
    load_registered_model,
    predict_collection,
    stage_uploaded_collection,
    train_collection,
    validate_annotations,
)
from abil.schemas import AnalysisResult


def annotations(rows=None):
    rows = rows if rows is not None else [(0, 4, "rest")]
    return pd.DataFrame(
        [
            {"recording_id": "r", "animal_id": "a", "start_s": start, "end_s": end, "label": label}
            for start, end, label in rows
        ],
        columns=ANNOTATION_COLUMNS,
    )


def validate(a):
    return validate_annotations(
        a,
        recording_id="r",
        animal_id="a",
        start_s=0,
        end_s=4,
        vocabulary=["rest", "movement", "turn"],
    )


def result_fixture():
    samples = pd.DataFrame(
        {
            "recording_id": "r",
            "animal_id": "a",
            "frame": [0, 1, 2, 3],
            "time_s": [0.0, 1.0, 3.0, 4.0],
            "x_px": [0.0, 2.0, 8.0, 10.0],
            "y_px": 0.0,
        }
    )
    intervals = pd.DataFrame(
        {
            "start_frame": [0, 1, 2],
            "end_frame": [1, 2, 3],
            "start_time_s": [0.0, 1.0, 3.0],
            "end_time_s": [1.0, 3.0, 4.0],
            "dt_s": [1.0, 2.0, 1.0],
            "segment_id": 0,
            "valid": True,
            "observed_valid": True,
            "interpolated": False,
            "distance": [2.0, 6.0, 2.0],
            "speed": [2.0, 3.0, 2.0],
            "acceleration": [np.nan, 2 / 3, -2 / 3],
            "angular_velocity": [np.nan, 0.0, 0.0],
        }
    )
    return AnalysisResult(
        samples=samples,
        intervals=intervals,
        bouts=pd.DataFrame(),
        summary={},
        quality={},
        spatial={},
        states={},
        config={"calibration": {"cm_per_px": None}},
        warnings=[],
        units={"distance": "px", "speed": "px/s", "acceleration": "px/s²"},
        provenance={},
        metadata={"time_origin_s": 0},
        analysis_id="test",
    )


@pytest.mark.parametrize(
    "rows",
    [
        [(0, 3, "rest"), (2, 4, "turn")],
        [(0, 5, "rest")],
        [(-1, 1, "rest")],
        [(1, 1, "rest")],
        [(0, float("inf"), "rest")],
        [(0, 4, "grooming")],
        [("bad", 4, "rest")],
    ],
)
def test_invalid_annotations(rows):
    with pytest.raises(InputValidationError):
        validate(annotations(rows))


def test_same_label_overlap_is_union_and_half_open_labels_can_touch():
    merged = validate(annotations([(0, 1, "rest"), (0.5, 2, "rest"), (2, 4, "turn")]))
    assert len(merged) == 2
    assert merged.end_s.iloc[0] == 2
    assert merged.start_s.iloc[1] == 2


def test_annotation_wrong_recording_or_animal():
    a = annotations()
    a["animal_id"] = "different"
    with pytest.raises(InputValidationError, match="animal_id"):
        validate(a)


def test_irregular_interval_clipped_between_windows():
    result = result_fixture()
    features, excluded = extract_windows(result, annotations(), MLConfig())
    assert excluded.empty
    assert features.observed_path_length.tolist() == pytest.approx([5, 5])
    assert features.mean_speed.tolist() == pytest.approx([2.5, 2.5])
    assert features.speed_std.tolist() == pytest.approx([0.5, 0.5])
    assert features.segment_displacement.tolist() == pytest.approx([5, 5])
    assert features.segment_straightness.tolist() == pytest.approx([1, 1])
    assert features.observed_coverage.tolist() == pytest.approx([1, 1])
    assert features.annotation_coverage.tolist() == pytest.approx([1, 1])
    assert features.observed_path_length.sum() == pytest.approx(10)


def test_windows_do_not_join_missing_sections():
    result = result_fixture()
    result.intervals.loc[1, ["valid", "observed_valid"]] = False
    result.intervals.loc[1, ["distance", "speed"]] = np.nan
    result.intervals.loc[2, "segment_id"] = 1
    result.samples.loc[2:, "x_px"] = [100, 102]
    config = MLConfig.model_validate(
        {"windows": {"duration_s": 4, "minimum_observed_coverage": 0.5}}
    )
    features, _ = extract_windows(result, annotations(), config)
    assert features.observed_path_length.iloc[0] == pytest.approx(4)
    assert features.segment_displacement.iloc[0] == pytest.approx(4)
    assert features.segment_straightness.iloc[0] == pytest.approx(1)
    assert features.observed_coverage.iloc[0] == pytest.approx(0.5)


def test_windows_anchor_to_normalized_origin_not_source_timestamp_offset():
    result = result_fixture()
    result.metadata["time_origin_s"] = 10.5
    features, excluded = extract_windows(result, annotations(), MLConfig())
    assert excluded.empty
    assert features.start_s.tolist() == [0, 2]
    assert features.observed_path_length.tolist() == pytest.approx([5, 5])


def test_zero_support_is_unavailable_even_when_minimum_coverage_is_zero():
    result = result_fixture()
    result.intervals["observed_valid"] = False
    result.intervals["valid"] = False
    config = MLConfig.model_validate({"windows": {"minimum_observed_coverage": 0}})
    features, excluded = extract_windows(result, annotations(), config)
    assert features.empty
    assert excluded.reason.str.contains("no_directly_observed_support").all()


def test_unlabeled_low_coverage_and_final_incomplete_windows():
    result = result_fixture()
    config = MLConfig.model_validate({"windows": {"duration_s": 3}})
    features, excluded = extract_windows(result, annotations([]), config)
    assert features.empty
    assert "unlabeled" in excluded.reason.iloc[0]
    assert excluded.reason.iloc[1] == "incomplete_final_window"
    config = MLConfig()
    features, excluded = extract_windows(result, annotations([(0, 1, "rest")]), config)
    assert features.empty
    assert excluded.reason.str.contains("insufficient_annotation_coverage").all()


def test_dominance_uses_annotated_duration_and_coverage_full_window():
    result = result_fixture()
    config = MLConfig.model_validate({"windows": {"minimum_annotation_coverage": 0.5}})
    features, excluded = extract_windows(
        result, annotations([(0, 1, "rest"), (2, 4, "turn")]), config
    )
    assert excluded.empty
    assert features.annotation_coverage.tolist() == pytest.approx([0.5, 1])
    assert features.label_dominance.tolist() == pytest.approx([1, 1])


def test_labels_identifiers_and_annotation_coverage_are_not_predictors():
    schema = feature_schema({"distance": "px", "speed": "px/s"})
    forbidden = {
        "recording_id",
        "animal_id",
        "subject_id",
        "label",
        "start_s",
        "filename",
        "ground_truth",
        "annotation_coverage",
        "label_dominance",
    }
    assert set(schema["feature_names"]).isdisjoint(forbidden)
    assert list(schema["units"]) == FEATURE_NAMES


def test_ml_example_matches_bundled_config():
    bundled = files("abil").joinpath("defaults", "ml.yaml").read_text("utf-8")
    example = Path("configs/ml.yaml").read_text("utf-8")
    assert yaml.safe_load(bundled) == yaml.safe_load(example)
    MLConfig.model_validate(yaml.safe_load(bundled))


def test_staging_uploaded_collection_confinement_and_complete_set(tmp_path):
    manifest = {
        "recordings": [
            {
                "recording_id": "r",
                "tracking_path": "a.csv",
                "metadata_path": "meta.json",
                "annotations_path": "labels.csv",
            }
        ]
    }
    payload = json.dumps(manifest).encode()
    with pytest.raises(InputValidationError, match="missing"):
        stage_uploaded_collection(payload, {"a.csv": b"data"}, tmp_path)
    assert list(tmp_path.iterdir()) == []
    staged = stage_uploaded_collection(
        payload, {"a.csv": b"data", "meta.json": b"{}", "labels.csv": b"labels"}, tmp_path
    )
    saved = json.loads(staged.read_text())
    assert saved["recordings"][0]["tracking_path"] != "a.csv"
    assert (staged.parent / saved["recordings"][0]["tracking_path"]).read_bytes() == b"data"
    manifest["recordings"][0]["tracking_path"] = "../private.csv"
    with pytest.raises(InputValidationError, match="relative"):
        stage_uploaded_collection(
            json.dumps(manifest).encode(), {"../private.csv": b"bad"}, tmp_path
        )


@pytest.mark.parametrize(
    "model_id", ["model.joblib", "../model.joblib", "/tmp/model", "C:\\private.pkl", "unknown"]
)
def test_arbitrary_model_upload_or_path_rejected(model_id, tmp_path):
    with pytest.raises(InputValidationError, match="model ID"):
        load_registered_model(model_id, tmp_path)


def require_ml():
    if importlib.util.find_spec("sklearn") is None or importlib.util.find_spec("joblib") is None:
        pytest.skip("ML extra unavailable: install .[ml]")


def example_features(groups=3, missing_class=False):
    rows = []
    for group in range(groups):
        for index in range(9):
            row = dict.fromkeys(FEATURE_NAMES, 1.0)
            row.update(
                recording_id=f"r{group}",
                subject_id=f"s{group}",
                label=["rest", "movement", "turn"][index % 3],
            )
            row["mean_speed"] = float(index % 3)
            if missing_class:
                row["label"] = "rest" if group == 0 else "turn"
            rows.append(row)
    return FeatureCollection(pd.DataFrame(rows), pd.DataFrame(), {}, {}, {}, [], ["synthetic"])


@pytest.mark.ml
def test_grouped_folds_disjoint_and_fixed_confusion_axes():
    require_ml()
    evaluation = evaluate_features(example_features(), MLConfig(trees=5))
    assert evaluation["included_folds"] == 3
    for fold in evaluation["folds"]:
        assert set(fold["train_groups"]).isdisjoint(fold["test_groups"])
        assert np.array(fold["confusion_matrix"]).shape == (3, 3)
    assert np.array(evaluation["confusion_matrix"]).sum() == 27


@pytest.mark.ml
def test_one_group_refuses_independent_evaluation():
    require_ml()
    evaluation = evaluate_features(example_features(groups=1), MLConfig(trees=5))
    assert evaluation["status"] == "unavailable"
    assert evaluation["macro_f1_mean"] is None
    assert evaluation["folds"] == []


@pytest.mark.ml
def test_missing_classes_disclosed_without_random_split_fallback():
    require_ml()
    evaluation = evaluate_features(
        example_features(groups=2, missing_class=True), MLConfig(trees=5)
    )
    assert evaluation["included_folds"] == 0
    assert evaluation["excluded_folds"] == 1
    assert evaluation["folds"][0]["absent_training_classes"]
    assert evaluation["macro_f1_mean"] is None


@pytest.mark.ml
def test_fixed_vocabulary_keeps_absent_class_in_included_folds():
    require_ml()
    features = example_features()
    features.features = features.features.loc[features.features.label != "turn"]
    evaluation = evaluate_features(features, MLConfig(trees=5))
    assert evaluation["included_folds"] == 3
    for fold in evaluation["folds"]:
        assert fold["absent_training_classes"] == ["turn"]
        assert fold["absent_evaluation_classes"] == ["turn"]
        assert fold["per_class"]["turn"]["support"] == 0
        assert np.array(fold["confusion_matrix"]).shape == (3, 3)


@pytest.mark.ml
def test_subject_group_requires_stable_identifiers_and_no_labels_rejected():
    require_ml()
    features = example_features()
    features.features["subject_id"] = None
    with pytest.raises(InputValidationError, match="globally stable"):
        evaluate_features(features, MLConfig(), "subject_id")
    features.features = features.features.iloc[:0]
    with pytest.raises(InputValidationError, match="No labeled"):
        evaluate_features(features, MLConfig())


@pytest.mark.ml
def test_synthetic_public_feature_train_predict_and_registry(tmp_path, monkeypatch):
    require_ml()
    manifest = generate_ml_demo(tmp_path / "demo with spaces")
    config = MLConfig(trees=5)
    config_path = tmp_path / "ml.yaml"
    config_path.write_text(yaml.safe_dump(config.model_dump()), "utf-8")
    features = extract_collection(manifest, config_path, output=tmp_path / "features")
    assert len(features.recordings) == 6
    assert len(features.features) == 72
    assert features.annotation_sources == ["synthetic"]
    assert set(features.features.label) == {"rest", "movement", "turn"}
    registry = tmp_path / "registry"
    card = train_collection(manifest, config_path, output=tmp_path / "training", registry=registry)
    assert card["evaluation"]["included_folds"] == 5
    for fold in card["evaluation"]["folds"]:
        assert set(fold["train_groups"]).isdisjoint(fold["test_groups"])
    predictions = predict_collection(
        card["model_id"], manifest, config_path, registry=registry, output=tmp_path / "prediction"
    )
    assert len(predictions) == 72
    assert set(predictions.predicted_label).issubset(set(config.labels))
    model, stored_card = load_registered_model(card["model_id"], registry)
    assert evaluate_registered_model(card["model_id"], registry)["evaluation"] == card["evaluation"]
    assert (
        list(model.feature_names_in_)
        == stored_card["feature_schema"]["feature_names"]
        == FEATURE_NAMES
    )
    import abil.ml.workflow as workflow

    original_schema = workflow.feature_schema
    with monkeypatch.context() as patch:
        patch.setattr(
            workflow,
            "feature_schema",
            lambda units: {
                **original_schema(units),
                "feature_names": list(reversed(FEATURE_NAMES)),
            },
        )
        with pytest.raises(InputValidationError, match="feature order"):
            predict_collection(card["model_id"], manifest, config_path, registry=registry)
    changed = config.model_dump()
    changed["analysis"]["calibration"]["cm_per_px"] = 0.2
    changed["analysis"]["behavior"]["speed_unit"] = "cm/s"
    config_path.write_text(yaml.safe_dump(changed), "utf-8")
    with pytest.raises(InputValidationError, match="units"):
        predict_collection(card["model_id"], manifest, config_path, registry=registry)
    (registry / card["model_id"] / "model.joblib").write_bytes(b"tampered")
    with pytest.raises(InputValidationError, match="checksum"):
        load_registered_model(card["model_id"], registry)


def test_managed_collection_rejects_external_constituent(tmp_path):
    manifest = generate_ml_demo(tmp_path / "demo")
    outside = tmp_path / "outside.csv"
    outside.write_text("secret")
    data = json.loads(manifest.read_text())
    data["recordings"][0]["tracking_path"] = "../outside.csv"
    manifest.write_text(json.dumps(data))
    with pytest.raises(InputValidationError, match="inside this session"):
        extract_collection(manifest, managed_root=manifest.parent)
