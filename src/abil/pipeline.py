"""Pure shared analysis pipeline with explicit sample and interval support."""

import hashlib
import json

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from abil import __version__
from abil.config import AnalysisConfig
from abil.errors import InputValidationError
from abil.schemas import AnalysisResult, TrackingDataset


def _select(dataset: TrackingDataset, config: AnalysisConfig) -> pd.DataFrame:
    table = dataset.samples.copy(deep=True)
    for field in ("recording_id", "animal_id", "keypoint"):
        selected = getattr(config.selection, field)
        choices = table[field].unique().tolist()
        if selected is None:
            if field == "keypoint":
                if "center" not in choices:
                    raise InputValidationError("Select an analysis keypoint; no 'center' exists")
                selected = "center"
            elif len(choices) == 1:
                selected = choices[0]
            else:
                raise InputValidationError(f"Select one {field} from {choices}")
        if selected not in choices:
            raise InputValidationError(f"Unknown {field}: {selected}")
        setattr(config.selection, field, selected)
        table = table.loc[table[field] == selected].copy()
    return table.reset_index(drop=True)


def _timeline(dataset, s, config, warnings):
    """Insert only recoverable source rows; never renumber a cropped sequence."""
    s["absent_source_row"] = False
    step = config.timing.expected_frame_step
    if len(s) < 2 or not config.timing.insert_missing_rows:
        return s
    if not ((s.frame - s.frame.iloc[0]) % step == 0).all():
        warnings.append("Unexpected frame alignment; unresolved jumps break support")
        return s
    count = (int(s.frame.iloc[-1]) - int(s.frame.iloc[0])) // step + 1
    if count > config.limits.max_rows:
        raise InputValidationError("Expanded timeline exceeds normalized row limit")
    if count == len(s):
        return s
    frames = np.arange(s.frame.iloc[0], s.frame.iloc[-1] + 1, step, dtype=int)
    original = s.set_index("frame")
    candidate = original.reindex(frames)
    recording = config.selection.recording_id
    known = dataset.samples.loc[dataset.samples.recording_id == recording].drop_duplicates("frame")
    time_map = known.set_index("frame").time_s
    times = time_map.reindex(frames)
    fps = dataset.metadata.fps
    if times.isna().any() and fps:
        predicted = s.time_s.iloc[0] + (frames - frames[0]) / fps
        supplied = times.notna().to_numpy()
        if np.allclose(times.to_numpy()[supplied], predicted[supplied], atol=1e-8, rtol=1e-7):
            times = pd.Series(predicted, index=frames)
    if times.isna().any() or (np.diff(times) <= 0).any():
        warnings.append(
            "Missing source rows could not be timed; frame jumps remain hard boundaries"
        )
        return s
    candidate["time_s"] = times
    candidate["absent_source_row"] = ~candidate.index.isin(original.index)
    for key in ("recording_id", "animal_id", "keypoint"):
        candidate[key] = getattr(config.selection, key)
    warnings.append(f"Inserted {count - len(s)} absent rows using verified source timing")
    return candidate.rename_axis("frame").reset_index()


def _segments(valid: np.ndarray, hard: np.ndarray) -> np.ndarray:
    result = np.full(len(valid), -1, dtype=int)
    segment = -1
    for i in range(len(valid)):
        if valid[i]:
            if i == 0 or not valid[i - 1] or hard[i - 1]:
                segment += 1
            result[i] = segment
    return result


def _preprocess(dataset, config, warnings):
    s = _timeline(dataset, _select(dataset, config), config, warnings)
    t = s.time_s.to_numpy(float)
    dt = np.diff(t)
    if config.timing.max_interval_s is None:
        config.timing.max_interval_s = float(3 * np.median(dt)) if len(dt) else 1.0
        warnings.append("max_interval_s resolved to 3 × median interval (1 s for a lone sample)")
    hard = (np.diff(s.frame) != config.timing.expected_frame_step) | (
        dt > config.timing.max_interval_s + 1e-12
    )
    raw = s[["x_px", "y_px"]].to_numpy(float)
    s["x_raw_px"], s["y_raw_px"] = raw[:, 0], raw[:, 1]
    s["missing_coordinates"] = ~np.isfinite(raw).all(axis=1)
    s["missing_confidence"] = s.confidence.isna()
    s["low_confidence"] = False
    if config.confidence.threshold is not None:
        s["low_confidence"] = s.confidence.notna() & (s.confidence < config.confidence.threshold)
    valid = ~(s.missing_coordinates | s.low_confidence).to_numpy()
    if config.confidence.missing_policy == "reject":
        valid &= ~s.missing_confidence.to_numpy()
    positions = raw.copy()
    positions[~valid] = np.nan
    rejected = np.zeros(len(s), dtype=bool)
    factor = config.calibration.cm_per_px or 1.0
    threshold = config.outliers.max_speed
    if threshold is not None and len(s) >= 3:
        speeds = np.linalg.norm(np.diff(positions, axis=0), axis=1) * factor / dt
        direct = np.linalg.norm(positions[2:] - positions[:-2], axis=1) * factor / (t[2:] - t[:-2])
        rejected[1:-1] = (
            valid[:-2]
            & valid[1:-1]
            & valid[2:]
            & ~hard[:-1]
            & ~hard[1:]
            & (speeds[:-1] > threshold)
            & (speeds[1:] > threshold)
            & (direct <= threshold)
        )
        valid[rejected] = False
        positions[rejected] = np.nan
    if threshold is not None:
        unresolved = np.linalg.norm(np.diff(positions, axis=0), axis=1) * factor / dt > threshold
        hard |= unresolved
        if unresolved.any():
            warnings.append(
                f"{int(unresolved.sum())} unresolved speed discontinuities split support"
            )
    s["rejected_outlier"] = rejected
    s["observed_valid"] = valid.copy()
    s["raw_segment_id"] = _segments(valid, hard)
    observed_intervals = valid[:-1] & valid[1:] & ~hard
    interpolated = np.zeros(len(s), dtype=bool)
    if config.interpolation.enabled:
        anchors = np.flatnonzero(valid)
        for left, right in zip(anchors[:-1], anchors[1:]):
            if right == left + 1 or t[right] - t[left] > config.interpolation.max_gap_s + 1e-12:
                continue
            if hard[left:right].any():
                continue
            if rejected[left + 1 : right].any() and not config.interpolation.include_outliers:
                continue
            # Missing-required confidence is deliberately ineligible for reconstruction.
            if (
                config.confidence.missing_policy == "reject"
                and s.missing_confidence.iloc[left + 1 : right].any()
            ):
                continue
            weight = (t[left + 1 : right] - t[left]) / (t[right] - t[left])
            positions[left + 1 : right] = positions[left] + weight[:, None] * (
                positions[right] - positions[left]
            )
            valid[left + 1 : right] = True
            interpolated[left + 1 : right] = True
    segment_ids = _segments(valid, hard)
    s["x_presmooth_px"], s["y_presmooth_px"] = positions[:, 0], positions[:, 1]
    smoothed = np.zeros(len(s), dtype=bool)
    config.smoothing.resolved_windows = []
    for segment in np.unique(segment_ids[segment_ids >= 0]):
        indexes = np.flatnonzero(segment_ids == segment)
        values, times = positions[indexes].copy(), t[indexes]
        if config.smoothing.method == "median":
            half = config.smoothing.window_s / 2
            lefts = np.searchsorted(times, times - half, side="left")
            rights = np.searchsorted(times, times + half, side="right")
            for j, (left, right) in enumerate(zip(lefts, rights)):
                positions[indexes[j]] = np.median(values[left:right], axis=0)
                smoothed[indexes[j]] = right - left > 1
        elif config.smoothing.method == "savgol":
            if len(indexes) < 2:
                warnings.append("Savitzky–Golay left a one-sample segment unchanged")
                continue
            spacing = np.diff(times)
            median = np.median(spacing)
            if not np.allclose(
                spacing, median, rtol=config.smoothing.regularity_tolerance, atol=1e-12
            ):
                raise InputValidationError(
                    "Savitzky–Golay requires uniform timing; use time-window median"
                )
            window = max(1, int(round(config.smoothing.window_s / median)))
            if window % 2 == 0:
                window += 1
            config.smoothing.resolved_windows.append(window)
            if window <= config.smoothing.polynomial_order:
                raise InputValidationError("Savitzky–Golay odd window must exceed polynomial order")
            if len(indexes) < window:
                warnings.append(
                    f"Savitzky–Golay segment {segment} shorter than window {window}; unchanged"
                )
                continue
            positions[indexes] = savgol_filter(
                values, window, config.smoothing.polynomial_order, axis=0
            )
            smoothed[indexes] = True
    s["x_px"], s["y_px"] = positions[:, 0], positions[:, 1]
    s["interpolated"], s["smoothed"] = interpolated, smoothed
    s["analysis_valid"], s["segment_id"] = valid, segment_ids
    flags = ["missing_coordinates", "absent_source_row", "low_confidence", "rejected_outlier"]
    if config.confidence.missing_policy == "reject":
        flags.append("missing_confidence")
    s["rejection_reasons"] = [
        ";".join(name for name in flags if bool(s[name].iloc[i])) for i in range(len(s))
    ]
    return s, hard, observed_intervals


def _kinematics(s, hard, observed, config, metadata):
    t, frames = s.time_s.to_numpy(), s.frame.to_numpy()
    dt = np.diff(t)
    positions = s[["x_px", "y_px"]].to_numpy() * (config.calibration.cm_per_px or 1.0)
    valid = s.analysis_valid.to_numpy()
    usable = valid[:-1] & valid[1:] & ~hard
    diff = np.diff(positions, axis=0)
    distance = np.linalg.norm(diff, axis=1)
    distance[~usable] = np.nan
    speed = distance / dt
    heading = np.arctan2(
        diff[:, 1] * (-1 if metadata.coordinate_origin == "top-left" else 1), diff[:, 0]
    )
    heading[~usable | (distance <= 0) | (speed <= config.behavior.heading_min_speed)] = np.nan
    mid = (t[:-1] + t[1:]) / 2
    acceleration, turning, angular = (np.full(len(dt), np.nan) for _ in range(3))
    if len(dt) >= 2:
        adjacent = (
            usable[:-1]
            & usable[1:]
            & (s.segment_id.to_numpy()[:-2] == s.segment_id.to_numpy()[1:-1])
        )
        delta_t = np.diff(mid)
        acceleration[1:] = np.where(adjacent, np.diff(speed) / delta_t, np.nan)
        delta_angle = np.diff(heading)
        turning[1:] = np.where(
            adjacent, np.arctan2(np.sin(delta_angle), np.cos(delta_angle)), np.nan
        )
        angular[1:] = turning[1:] / delta_t
    intervals = pd.DataFrame(
        {
            "recording_id": config.selection.recording_id,
            "animal_id": config.selection.animal_id,
            "keypoint": config.selection.keypoint,
            "start_frame": frames[:-1],
            "end_frame": frames[1:],
            "start_time_s": t[:-1],
            "end_time_s": t[1:],
            "mid_time_s": mid,
            "dt_s": dt,
            "segment_id": np.where(usable, s.segment_id.to_numpy()[:-1], -1),
            "valid": usable,
            "observed_valid": observed,
            "interpolated": s.interpolated.to_numpy()[:-1] | s.interpolated.to_numpy()[1:],
            "distance": distance,
            "speed": speed,
            "acceleration": acceleration,
            "heading": heading,
            "turn_angle": turning,
            "angular_velocity": angular,
        }
    )
    usable_time = float(dt[usable].sum())
    path = float(distance[usable].sum()) if usable_time else None
    median_speed = None
    if usable_time:
        order = np.argsort(speed[usable], kind="stable")
        median_speed = float(
            speed[usable][order][np.searchsorted(np.cumsum(dt[usable][order]), usable_time / 2)]
        )
    segments = []
    for seg, group in s[s.analysis_valid].groupby("segment_id"):
        segment_path = float(intervals.loc[intervals.segment_id == seg, "distance"].sum())
        delta = (
            group[["x_px", "y_px"]].iloc[-1].to_numpy() - group[["x_px", "y_px"]].iloc[0].to_numpy()
        )
        net = float(np.linalg.norm(delta) * (config.calibration.cm_per_px or 1))
        segments.append(
            {
                "segment_id": int(seg),
                "path_length": segment_path,
                "net_displacement": net,
                "straightness": net / segment_path if segment_path else None,
            }
        )
    span = float(t[-1] - t[0])
    endpoint = (
        float(np.linalg.norm(positions[-1] - positions[0])) if valid[0] and valid[-1] else None
    )
    acc_valid = np.isfinite(acceleration)
    summary = {
        "observation_span_s": span,
        "usable_time_s": usable_time,
        "observed_usable_time_s": float(dt[observed].sum()),
        "unobserved_time_s": float(dt[~usable].sum()),
        "interpolated_time_s": float(dt[usable & intervals.interpolated.to_numpy()].sum()),
        "coverage_fraction": usable_time / span if span else None,
        "observed_coverage_fraction": float(dt[observed].sum()) / span if span else None,
        "path_length": path,
        "mean_speed": path / usable_time if usable_time else None,
        "median_speed": median_speed,
        "median_definition": "first speed reaching half cumulative usable duration",
        "max_speed": float(np.max(speed[usable])) if usable_time else None,
        "mean_absolute_acceleration": float(
            np.average(np.abs(acceleration[acc_valid]), weights=dt[acc_valid])
        )
        if acc_valid.any()
        else None,
        "acceleration_support_s": float(dt[acc_valid].sum()),
        "endpoint_displacement": endpoint,
        "segments": segments,
        "availability": "available"
        if usable_time
        else "No usable intervals; movement totals and rates unavailable",
    }
    return intervals, summary


def run_analysis(dataset: TrackingDataset, config: AnalysisConfig) -> AnalysisResult:
    """Analyze one trajectory without mutating input or writing files.

    Every [t_i,t_(i+1)) interval contributes to usable or unobserved time.
    Derivatives align backward between interval midpoints and never cross gaps.
    """
    from abil.analysis.spatial import analyze_spatial
    from abil.analysis.states import classify_states

    config = AnalysisConfig.model_validate(config.model_dump())
    if len(dataset.samples) > config.limits.max_rows:
        raise InputValidationError("Normalized row limit exceeded")
    warnings = list(dataset.warnings)
    s, hard, observed = _preprocess(dataset, config, warnings)
    intervals, summary = _kinematics(s, hard, observed, config, dataset.metadata)
    spatial = analyze_spatial(s, intervals, config)
    if not spatial["enabled"]:
        warnings.append(
            "Spatial analysis unavailable: supply an arena in original pixel coordinates"
        )
    states, bouts = classify_states(intervals, config.behavior)
    quality = {
        name: int(s[name].sum())
        for name in (
            "missing_coordinates",
            "absent_source_row",
            "low_confidence",
            "missing_confidence",
            "rejected_outlier",
            "interpolated",
            "smoothed",
            "analysis_valid",
            "observed_valid",
        )
    }
    quality["sample_count"] = len(s)
    quality["accepted_raw_samples"] = int(s.observed_valid.sum())
    quality["flag_note"] = "Flags overlap; percentages need not sum to 100%"
    distance_unit = "cm" if config.calibration.cm_per_px else "px"
    units = {
        "distance": distance_unit,
        "speed": distance_unit + "/s",
        "acceleration": distance_unit + "/s²",
        "angle": "rad",
        "angular_velocity": "rad/s",
        "time": "s",
        "coordinates": "px",
    }
    resolved = config.model_dump()
    fingerprint = dataset.fingerprint
    identity = hashlib.sha256(
        json.dumps(
            {"dataset": fingerprint, "config": resolved, "pipeline": __version__, "schema": "1.0"},
            sort_keys=True,
        ).encode()
    ).hexdigest()
    provenance = dict(
        dataset.provenance, dataset_fingerprint=fingerprint, pipeline_version=__version__
    )
    return AnalysisResult(
        s,
        intervals,
        bouts,
        summary,
        quality,
        spatial,
        states,
        resolved,
        list(dict.fromkeys(warnings)),
        units,
        provenance,
        dataset.metadata.model_dump(),
        identity,
    )
