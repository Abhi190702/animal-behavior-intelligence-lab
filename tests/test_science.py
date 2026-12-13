"""Independent known-answer fixtures, not expected values from implementation."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from abil.config import AnalysisConfig
from abil.errors import InputValidationError
from abil.pipeline import run_analysis
from abil.schemas import TrackingDataset


def dataset(t, x, y=0, frames=None, **columns):
    return TrackingDataset(
        pd.DataFrame(
            {
                "recording_id": "r",
                "animal_id": "a",
                "keypoint": "center",
                "frame": np.arange(len(t)) if frames is None else frames,
                "time_s": t,
                "x_px": x,
                "y_px": y,
                **columns,
            }
        )
    )


def config(**updates):
    return AnalysisConfig.model_validate({"timing": {"max_interval_s": 10}, **updates})


def test_straight_calibrated_irregular():
    d = dataset([0, 1, 2], [0, 3, 6], [0, 4, 8])
    r = run_analysis(d, config())
    assert r.intervals.distance.tolist() == [5, 5]
    assert r.intervals.speed.tolist() == [5, 5]
    assert r.summary["path_length"] == 10
    assert r.summary["usable_time_s"] == 2
    assert r.summary["segments"][0]["straightness"] == 1
    c = config(calibration={"cm_per_px": 0.2}, behavior={"speed_unit": "cm/s"})
    r = run_analysis(d, c)
    assert r.summary["path_length"] == 2
    assert r.intervals.speed.tolist() == [1, 1]
    r = run_analysis(dataset([0, 1, 3], [0, 2, 8]), config())
    assert r.intervals.speed.tolist() == [2, 3]
    assert r.summary["mean_speed"] == pytest.approx(8 / 3)
    assert r.intervals.acceleration.iloc[1] == pytest.approx(2 / 3)
    assert r.summary["median_speed"] == 3


def test_missing_interpolated_and_original_coverage():
    d = dataset([0, 1, 2, 3, 4], [0, 1, np.nan, 3, 4])
    r = run_analysis(d, config())
    assert r.summary["path_length"] == 2
    assert r.summary["usable_time_s"] == 2
    assert r.summary["unobserved_time_s"] == 2
    assert r.summary["mean_speed"] == 1
    assert r.intervals.acceleration.isna().all()
    assert r.states["durations_s"]["Unknown"] == 2
    r = run_analysis(d, config(interpolation={"enabled": True, "max_gap_s": 2}))
    assert r.quality["interpolated"] == 1
    assert r.summary["path_length"] == 4
    assert r.summary["usable_time_s"] == 4
    assert r.summary["observed_usable_time_s"] == 2


def test_stationary_circle_wrapped_angles():
    r = run_analysis(dataset(range(5), [1] * 5), config())
    assert r.summary["path_length"] == 0
    assert r.intervals.speed.eq(0).all()
    assert r.intervals.heading.isna().all()
    assert r.summary["segments"][0]["straightness"] is None
    r = run_analysis(dataset(range(5), [11, 10, 9, 10, 11], [10, 9, 10, 11, 10]), config())
    assert r.summary["path_length"] == pytest.approx(4 * np.sqrt(2))
    np.testing.assert_allclose(r.intervals.speed, np.sqrt(2))
    np.testing.assert_allclose(r.intervals.turn_angle.iloc[1:], np.pi / 2)
    np.testing.assert_allclose(r.intervals.angular_velocity.iloc[1:], np.pi / 2)
    assert r.summary["endpoint_displacement"] == 0
    theta = np.radians([179, -179])
    x = np.r_[0, np.cumsum(np.cos(theta))]
    y = np.r_[0, np.cumsum(-np.sin(theta))]
    r = run_analysis(dataset(range(3), x, y), config())
    assert r.intervals.turn_angle.iloc[1] == pytest.approx(np.radians(2))


def test_all_invalid_and_one_sample():
    r = run_analysis(dataset(range(3), [np.nan] * 3), config())
    assert r.summary["observation_span_s"] == 2
    assert r.summary["usable_time_s"] == 0
    assert r.summary["unobserved_time_s"] == 2
    assert r.summary["path_length"] is None
    assert r.summary["mean_speed"] is None
    assert r.states["durations_s"]["Unknown"] == 2
    r = run_analysis(dataset([0], [1]), config())
    assert len(r.intervals) == 0
    assert r.summary["observation_span_s"] == 0
    assert r.summary["mean_speed"] is None
    assert sum(r.states["durations_s"].values()) == 0


def zone_config():
    return config(
        arena={
            "bounds": [-1, 10, -1, 10],
            "custom_zones": [
                {"name": "A", "x_min": -1, "x_max": 1, "y_min": -1, "y_max": 10},
                {"name": "B", "x_min": 2, "x_max": 10, "y_min": -1, "y_max": 10},
            ],
        }
    )


def test_dwell_weighting_and_final_entry():
    r = run_analysis(dataset([0, 1, 4], [0, 3, 4]), zone_config())
    assert r.spatial["zones"]["A"]["duration_s"] == 1
    assert r.spatial["zones"]["B"]["duration_s"] == 3
    assert r.spatial["zones"]["A"]["fraction_usable"] == 0.25
    assert r.spatial["transitions"] == {"A->B": 1}
    r = run_analysis(dataset([0, 1], [0, 3]), zone_config())
    assert r.spatial["zones"]["B"]["duration_s"] == 0
    assert r.spatial["entries"]["B"] == 1


def test_spike_conservative_non_cascading():
    r = run_analysis(dataset(range(5), [0, 1, 100, 3, 4]), config(outliers={"max_speed": 5}))
    assert r.samples.rejected_outlier.tolist() == [False, False, True, False, False]
    assert r.summary["path_length"] == 2
    r = run_analysis(dataset(range(5), [0, 10, 20, 30, 40]), config(outliers={"max_speed": 5}))
    assert r.quality["rejected_outlier"] == 0
    assert r.summary["usable_time_s"] == 0


def test_time_interpolation_endpoints_and_hard_gaps():
    d = dataset([0, 0.2, 1, 2, 3], [np.nan, 2, np.nan, 20, np.nan])
    r = run_analysis(d, config(interpolation={"enabled": True, "max_gap_s": 2}))
    assert np.isnan(r.samples.x_px.iloc[0]) and np.isnan(r.samples.x_px.iloc[-1])
    assert r.samples.x_px.iloc[2] == pytest.approx(10)
    r = run_analysis(
        d, config(timing={"max_interval_s": 0.5}, interpolation={"enabled": True, "max_gap_s": 3})
    )
    assert r.quality["interpolated"] == 0
    r = run_analysis(dataset([0, 1, 2], [0, 1, 2], frames=[0, 1, 3]), config())
    assert r.summary["usable_time_s"] == 1


def test_missing_rows_and_declared_subsampling():
    d = dataset([0, 1, 3, 4], [0, 1, 3, 4], frames=[0, 1, 3, 4])
    d.metadata.fps = 1
    r = run_analysis(d, config())
    assert r.quality["absent_source_row"] == 1
    assert r.summary["usable_time_s"] == 2
    r = run_analysis(d, config(interpolation={"enabled": True, "max_gap_s": 2}))
    assert r.summary["usable_time_s"] == 4
    d = dataset([0, 1, 2], [0, 1, 2], frames=[0, 2, 4])
    r = run_analysis(d, config(timing={"expected_frame_step": 2, "max_interval_s": 10}))
    assert r.summary["usable_time_s"] == 2


def test_irregular_median_and_savgol():
    d = dataset([0, 0.1, 1, 2], [0, 10, 20, 30])
    r = run_analysis(d, config(smoothing={"method": "median", "window_s": 0.3}))
    np.testing.assert_allclose(r.samples.x_px, [5, 5, 20, 30])
    with pytest.raises(InputValidationError, match="uniform"):
        run_analysis(d, config(smoothing={"method": "savgol", "window_s": 1}))
    d = dataset(range(7), [0, 0, 0, np.nan, 100, 100, 100])
    r = run_analysis(d, config(smoothing={"method": "median", "window_s": 20}))
    assert r.samples.x_px.iloc[2] == 0
    assert r.samples.x_px.iloc[4] == 100
    assert r.intervals.acceleration.iloc[4] != r.intervals.acceleration.iloc[4]


def test_hysteresis_equality_turn_magnitude_and_abstention():
    d = dataset(range(5), [0, 2, 4.5, 7.5, 9.5])
    r = run_analysis(d, config())
    assert r.intervals.state.tolist() == ["Immobile", "Immobile", "Locomotion", "Immobile"]
    r = run_analysis(d, config(behavior={"minimum_bout_s": 3}))
    assert r.states["durations_s"]["Unknown"] == 4
    assert r.summary["unobserved_time_s"] == 0
    r = run_analysis(dataset(range(4), [0, 10, 10, 0], [0, 0, 10, 10]), config())
    assert r.intervals.angular_velocity.iloc[1] < 0
    assert r.intervals.state.iloc[1] == "Turning"


def test_confidence_and_spatial_boundaries_accounting():
    d = dataset(range(4), [0, 2.5, 7.5, 11], [0, 2.5, 7.5, 5], confidence=[0.8, np.nan, 0.79, 1])
    r = run_analysis(d, config(confidence={"threshold": 0.8}, arena={"bounds": [0, 10, 0, 10]}))
    assert r.samples.low_confidence.tolist() == [False, False, True, False]
    assert r.samples.zone.tolist() == ["periphery", "center", "unknown", "outside"]
    assert sum(z["duration_s"] for z in r.spatial["zones"].values()) == r.summary["usable_time_s"]
    assert sum(r.states["durations_s"].values()) == r.summary["observation_span_s"]
    assert (
        r.summary["usable_time_s"] + r.summary["unobserved_time_s"]
        == r.summary["observation_span_s"]
    )
    assert r.spatial["transitions"] == {"periphery->center": 1}


@pytest.mark.parametrize(
    "change",
    [
        {"calibration": {"cm_per_px": 0}},
        {"arena": {"bounds": [1, 0, 0, 1]}},
        {"unknown_threshold": 2},
        {"behavior": {"enter_immobility": 3, "exit_immobility": 2}},
        {"calibration": {"cm_per_px": 0.2}},
        {"timing": {"expected_frame_step": 0}},
        {"interpolation": {"max_gap_s": 0}},
        {"smoothing": {"window_s": -1}},
    ],
)
def test_invalid_config(change):
    with pytest.raises(ValidationError):
        config(**change)


@pytest.mark.parametrize(
    "t,frames",
    [
        ([0, 0], [0, 1]),
        ([1, 0], [0, 1]),
        ([0, np.inf], [0, 1]),
        ([0, 1], [0, 0]),
        ([0, 1], [0, 1.1]),
    ],
)
def test_invalid_timing(t, frames):
    with pytest.raises(InputValidationError):
        dataset(t, [0, 1], frames=frames)


def test_ambiguous_selection_timestamp_disagreement_nonfinite():
    a = dataset([0, 1], [0, np.inf])
    r = run_analysis(a, config())
    assert r.quality["missing_coordinates"] == 1
    b = a.samples.copy()
    b["recording_id"] = "b"
    with pytest.raises(InputValidationError, match="Select one recording"):
        run_analysis(TrackingDataset(pd.concat([a.samples, b])), config())
    b = a.samples.copy()
    b["animal_id"] = "b"
    with pytest.raises(InputValidationError, match="Select one animal"):
        run_analysis(TrackingDataset(pd.concat([a.samples, b])), config())
    b["time_s"] += 0.1
    with pytest.raises(InputValidationError, match="disagree"):
        TrackingDataset(pd.concat([a.samples, b]))


def test_pure_determinism_and_parameter_identity():
    d = dataset(range(5), range(5))
    before = d.samples.copy(deep=True)
    c = config()
    r1, r2 = run_analysis(d, c), run_analysis(d, c)
    pd.testing.assert_frame_equal(d.samples, before)
    pd.testing.assert_frame_equal(r1.intervals, r2.intervals)
    assert r1.analysis_id == r2.analysis_id
    assert c.selection.keypoint is None
    assert run_analysis(d, config(behavior={"enter_immobility": 1})).analysis_id != r1.analysis_id


def test_uniform_savgol_linear_signal_and_short_segments():
    d = dataset(np.arange(7) * 0.1, np.arange(7) * 2.0)
    r = run_analysis(d, config(smoothing={"method": "savgol", "window_s": 0.5}))
    np.testing.assert_allclose(r.samples.x_px, np.arange(7) * 2.0, atol=1e-12)
    assert r.config["smoothing"]["resolved_windows"] == [5]
    r = run_analysis(
        dataset([0, 0.1], [1, 2]), config(smoothing={"method": "savgol", "window_s": 0.5})
    )
    assert r.samples.x_px.tolist() == [1, 2]
    assert any("shorter" in warning for warning in r.warnings)


def test_required_confidence_and_explicit_outlier_reconstruction():
    d = dataset(range(3), [0, 1, 2])
    r = run_analysis(
        d,
        config(
            confidence={"missing_policy": "reject"},
            interpolation={"enabled": True, "max_gap_s": 10},
        ),
    )
    assert r.summary["usable_time_s"] == 0
    assert r.quality["missing_confidence"] == 3
    d = dataset(range(5), [0, 1, 100, 3, 4])
    r = run_analysis(
        d,
        config(
            outliers={"max_speed": 5},
            interpolation={"enabled": True, "max_gap_s": 2, "include_outliers": True},
        ),
    )
    assert r.samples.x_px.tolist() == [0, 1, 2, 3, 4]
    assert r.quality["rejected_outlier"] == r.quality["interpolated"] == 1
    assert r.summary["observed_usable_time_s"] == 2


def test_all_invalid_spatial_and_explicit_landmark_selection():
    r = run_analysis(dataset(range(3), [np.nan] * 3), config(arena={"bounds": [0, 10, 0, 10]}))
    assert all(zone["fraction_usable"] is None for zone in r.spatial["zones"].values())
    assert r.spatial["unknown_time_s"] == 2
    assert r.spatial["transitions"] == {}
    d = dataset(range(3), [0, 1, 2])
    d.samples["keypoint"] = "nose"
    with pytest.raises(InputValidationError, match="Select an analysis keypoint"):
        run_analysis(d, config())
    assert run_analysis(d, config(selection={"keypoint": "nose"})).summary["path_length"] == 2
