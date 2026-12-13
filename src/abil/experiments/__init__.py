"""Bounded preprocessing sensitivity with matched observation support."""

import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from abil.config import AnalysisConfig
from abil.errors import InputValidationError
from abil.pipeline import run_analysis
from abil.schemas import TrackingDataset


@dataclass
class ExperimentResult:
    table: pd.DataFrame
    configs: list[dict]
    summary: dict


def _interval_key(frame):
    return pd.MultiIndex.from_frame(
        frame[["start_frame", "end_frame", "start_time_s", "end_time_s"]]
    )


def run_sensitivity(
    dataset: TrackingDataset,
    base_config: AnalysisConfig,
    truth: TrackingDataset | None = None,
    thresholds=(0.5, 0.8, 0.95),
    gaps=(None, 0.2),
    windows=(0.0, 0.1, 0.3),
    progress: Callable[[float], None] | None = None,
) -> ExperimentResult:
    """Compare finite configurations, always displaying coverage beside errors.

    Truth errors use exactly the candidate's usable interval keys. Across-run
    comparisons additionally use a shared intersection of usable interval keys.
    """
    grid = list(itertools.product(thresholds, gaps, windows))
    if not grid or len(grid) > base_config.limits.max_sensitivity_configs:
        raise InputValidationError(
            "Sensitivity requires 1–36 configurations within configured limit"
        )
    truth_result = None
    if truth is not None:
        if dataset.metadata.source_type != "synthetic" or truth.metadata.source_type != "synthetic":
            raise InputValidationError(
                "Truth accuracy is only enabled for explicitly synthetic fixtures"
            )
        tc = base_config.model_dump()
        tc["confidence"] = {"threshold": None, "missing_policy": "allow"}
        tc["outliers"]["max_speed"] = None
        tc["interpolation"]["enabled"] = False
        tc["smoothing"]["method"] = "none"
        truth_result = run_analysis(truth, AnalysisConfig.model_validate(tc))
    results, rows = [], []
    truth_iv = None
    if truth_result:
        truth_iv = truth_result.intervals.set_index(_interval_key(truth_result.intervals))
    for number, (threshold, gap, window) in enumerate(grid):
        cfg = base_config.model_dump()
        cfg["confidence"]["threshold"] = threshold
        cfg["interpolation"]["enabled"] = gap is not None
        if gap is not None:
            cfg["interpolation"]["max_gap_s"] = gap
        cfg["smoothing"]["method"] = "median" if window > 0 else "none"
        if window > 0:
            cfg["smoothing"]["window_s"] = window
        result = run_analysis(dataset, AnalysisConfig.model_validate(cfg))
        results.append(result)
        row = {
            "analysis_id": result.analysis_id,
            "confidence_threshold": threshold,
            "interpolation_gap_s": gap,
            "median_window_s": window,
            **{
                k: result.quality[k]
                for k in (
                    "accepted_raw_samples",
                    "missing_coordinates",
                    "low_confidence",
                    "rejected_outlier",
                    "interpolated",
                )
            },
            **{
                k: result.summary[k]
                for k in (
                    "observed_usable_time_s",
                    "usable_time_s",
                    "coverage_fraction",
                    "path_length",
                    "mean_speed",
                    "median_speed",
                )
            },
            **{f"{k.lower()}_time_s": v for k, v in result.states["durations_s"].items()},
            "config_resolved": json.dumps(result.config, sort_keys=True),
        }
        if truth_result is not None:
            observed = result.samples.set_index("frame")
            target = truth_result.samples.set_index("frame").reindex(observed.index)
            valid = (
                observed.analysis_valid
                & target.analysis_valid.fillna(False)
                & np.isclose(observed.time_s, target.time_s, atol=1e-10)
            )
            errors = (
                observed.loc[valid, ["x_px", "y_px"]].to_numpy()
                - target.loc[valid, ["x_px", "y_px"]].to_numpy()
            )
            row["coordinate_rmse_px"] = (
                float(np.sqrt(np.mean(np.sum(errors**2, axis=1)))) if len(errors) else None
            )
            row["rmse_matched_samples"] = int(valid.sum())
            iv = result.intervals
            matched = truth_iv.reindex(_interval_key(iv))
            support = iv.valid.to_numpy() & matched.valid.fillna(False).to_numpy()
            observed_distance = (
                float(iv.distance.to_numpy()[support].sum()) if support.any() else None
            )
            truth_distance = (
                float(matched.distance.to_numpy()[support].sum()) if support.any() else None
            )
            absolute = observed_distance - truth_distance if support.any() else None
            row.update(
                {
                    "matched_usable_time_s": float(iv.dt_s.to_numpy()[support].sum()),
                    "matched_truth_path": truth_distance,
                    "matched_processed_path": observed_distance,
                    "path_error": absolute,
                    "path_bias_percent": 100 * absolute / truth_distance
                    if truth_distance
                    else None,
                    "full_record_truth_path": truth_result.summary["path_length"],
                }
            )
        rows.append(row)
        if progress:
            progress((number + 1) / len(grid))
    shared = None
    for result in results:
        keys = set(_interval_key(result.intervals[result.intervals.valid]).tolist())
        shared = keys if shared is None else shared & keys
    if truth_iv is not None:
        shared &= set(truth_iv.index[truth_iv.valid])
    shared_time = 0.0
    for row, result in zip(rows, results):
        mask = _interval_key(result.intervals).isin(shared)
        shared_time = float(result.intervals.dt_s.to_numpy()[mask].sum())
        row["shared_intersection_time_s"] = shared_time
        row["shared_intersection_path"] = (
            float(result.intervals.distance.to_numpy()[mask].sum()) if shared else None
        )
        if truth_iv is not None:
            matched = truth_iv.reindex(_interval_key(result.intervals)[mask])
            row["shared_intersection_truth_path"] = (
                float(matched.distance.sum()) if shared else None
            )
    summary = {
        "question": "How do filtering, interpolation and smoothing change movement and retained time?",
        "source_type": dataset.metadata.source_type,
        "configurations": len(grid),
        "truth_available": truth_result is not None,
        "shared_intersection_time_s": shared_time,
        "shared_support_note": "Nonempty matched intersection"
        if shared
        else "Shared usable intersection is empty; matched path comparisons unavailable",
        "interpretation": "Coverage accompanies every error. Lost observation time is not recovered movement. No configuration is selected as a validated optimum.",
        "seed": dataset.metadata.extra.get("seed"),
        "evaluation_seeds": [123, 456],
        "evaluation_note": "Seeds 123 and 456 are reserved for fixed software robustness evaluation, not parameter selection.",
        "units": results[0].units,
    }
    return ExperimentResult(pd.DataFrame(rows), [r.config for r in results], summary)


def export_sensitivity(result: ExperimentResult, output: str | Path) -> Path:
    """Export all configurations and a standalone, coverage-aware experiment chart."""
    import plotly.express as px

    from abil.reporting import json_text

    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise InputValidationError("Sensitivity output must be a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    result.table.to_csv(output / "sensitivity.csv", index=False)
    (output / "configs_resolved.json").write_text(json_text(result.configs), encoding="utf-8")
    (output / "summary.json").write_text(json_text(result.summary), encoding="utf-8")
    chart = px.scatter(
        result.table,
        x="usable_time_s",
        y="path_length",
        color="confidence_threshold",
        hover_data=["median_window_s", "interpolation_gap_s"],
        title=f"{result.summary['source_type'].upper()} · Processing sensitivity and coverage",
        labels={
            "usable_time_s": "Processed usable time (s)",
            "path_length": f"Path ({result.summary['units']['distance']})",
        },
    )
    chart.write_html(output / "sensitivity.html", include_plotlyjs=True, full_html=True)
    (output / "README.txt").write_text(
        result.summary["interpretation"] + "\n" + result.summary["shared_support_note"],
        encoding="utf-8",
    )
    return output
