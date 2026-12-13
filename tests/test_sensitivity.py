import numpy as np
import pandas as pd
import pytest

from abil.config import AnalysisConfig
from abil.demo import make_demo
from abil.errors import InputValidationError
from abil.experiments import run_sensitivity
from abil.schemas import RecordingMetadata, TrackingDataset


def test_exact_matched_support_and_no_accuracy_without_truth():
    frame = pd.DataFrame(
        {
            "recording_id": "r",
            "animal_id": "a",
            "keypoint": "center",
            "frame": range(5),
            "time_s": range(5),
            "x_px": [0, 1, 2, 3, 4],
            "y_px": 0,
            "confidence": [1, 1, 0.6, 1, 1],
        }
    )
    metadata = RecordingMetadata(source_type="synthetic")
    data = TrackingDataset(frame, metadata)
    truth = TrackingDataset(frame.drop(columns="confidence"), metadata)
    cfg = AnalysisConfig(timing={"max_interval_s": 10})
    exp = run_sensitivity(data, cfg, truth, thresholds=[0.5, 0.8], gaps=[None], windows=[0])
    assert exp.table.usable_time_s.tolist() == [4, 2]
    assert exp.table.matched_truth_path.tolist() == [4, 2]
    assert exp.table.path_error.tolist() == [0, 0]
    assert exp.table.shared_intersection_time_s.tolist() == [2, 2]
    assert exp.table.shared_intersection_path.tolist() == [2, 2]
    assert exp.table.coordinate_rmse_px.tolist() == [0, 0]
    assert (
        "coordinate_rmse_px"
        not in run_sensitivity(data, cfg, thresholds=[0.5], gaps=[None], windows=[0]).table
    )


def test_zero_truth_empty_intersection_and_cap():
    frame = pd.DataFrame(
        {
            "recording_id": "r",
            "animal_id": "a",
            "keypoint": "center",
            "frame": range(3),
            "time_s": range(3),
            "x_px": 0,
            "y_px": 0,
            "confidence": 0.7,
        }
    )
    data = TrackingDataset(frame, RecordingMetadata(source_type="synthetic"))
    exp = run_sensitivity(
        data, AnalysisConfig(), data, thresholds=[0.5, 0.8], gaps=[None], windows=[0]
    )
    assert exp.table.path_bias_percent.isna().all()
    assert exp.summary["shared_intersection_time_s"] == 0
    assert "empty" in exp.summary["shared_support_note"]
    with pytest.raises(InputValidationError):
        run_sensitivity(data, AnalysisConfig(), thresholds=range(40))


@pytest.mark.parametrize("seed", [42, 123, 456])
def test_fixed_seed_robustness_and_separate_truth(seed):
    data, truth = make_demo(seed)
    assert data.metadata.source_type == "synthetic"
    assert not data.samples.equals(truth.samples)
    assert data.samples.shape[0] == 5400
    a, _ = make_demo(seed)
    pd.testing.assert_frame_equal(a.samples, data.samples)
    cfg = AnalysisConfig(arena={"bounds": [0, 640, 0, 480]})
    exp = run_sensitivity(data, cfg, truth, thresholds=[0.8], gaps=[None, 0.2], windows=[0])
    assert np.isfinite(exp.table.coordinate_rmse_px).all()
    assert (exp.table.usable_time_s <= 1799 / 30 + 1e-10).all()
