"""Actual demo-to-report artifacts and independently checkable export invariants."""

import hashlib
import json
import re
import zipfile

import numpy as np
import pandas as pd
import pytest

from abil.config import AnalysisConfig, load_config
from abil.demo import generate_demo
from abil.errors import InputValidationError
from abil.io import load_tracking
from abil.pipeline import run_analysis
from abil.reporting import clean_json, export_result
from abil.reporting.serialization import spreadsheet_safe
from abil.schemas import RecordingMetadata, TrackingDataset
from abil.visualization.figures import _broken_lines, analysis_figures


def strict_json(path):
    def forbidden(value):
        raise AssertionError(f"Nonfinite JSON constant {value}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=forbidden)


def test_full_demo_public_path_and_reproducible_bundle(tmp_path):
    source = tmp_path / "synthetic inputs with spaces"
    generate_demo(source, seed=42)
    dataset = load_tracking(source / "tracking.csv", metadata=source / "metadata.json")
    config = load_config(preset="demo")
    result = run_analysis(dataset, config)
    repeated = run_analysis(dataset, config)
    assert result.analysis_id == repeated.analysis_id
    pd.testing.assert_frame_equal(result.intervals, repeated.intervals)
    first = export_result(result, tmp_path / "run one")
    second = export_result(repeated, tmp_path / "renamed run")
    summary = strict_json(first / "summary.json")
    assert summary["source_type"] == "synthetic"
    assert summary["units"]["distance"] == "px"
    assert summary["path_length"] == pytest.approx(result.summary["path_length"])
    assert summary["usable_time_s"] + summary["unobserved_time_s"] == pytest.approx(
        summary["observation_span_s"]
    )
    intervals = pd.read_csv(first / "interval_metrics.csv")
    assert intervals.loc[intervals.valid, "distance"].sum() == pytest.approx(summary["path_length"])
    # JSON arrays represent the in-memory tuple of arena bounds; compare the
    # typed configuration rather than expecting JSON to preserve Python tuples.
    assert AnalysisConfig.model_validate(
        strict_json(first / "config_resolved.json")
    ) == AnalysisConfig.model_validate(result.config)
    manifest = strict_json(first / "manifest.json")
    other = strict_json(second / "manifest.json")
    assert manifest["analysis_id"] == other["analysis_id"]
    assert not manifest["raw_videos_included"]
    for name, info in manifest["artifacts"].items():
        assert hashlib.sha256((first / name).read_bytes()).hexdigest() == info["sha256"]
        assert info["bytes"] > 0
    with zipfile.ZipFile(first / "bundle.zip") as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == set(manifest["artifacts"]) | {"manifest.json"}
        assert all(
            "/" not in name and "\\" not in name and not name.startswith(".")
            for name in archive.namelist()
        )
        assert all(item.file_size > 0 for item in archive.infolist())
    html = (first / "report.html").read_text(encoding="utf-8")
    assert "SYNTHETIC DEMO" in html
    assert "Plotly.newPlot" in html
    assert "plotly.js v" in html
    assert not re.search(r"<script[^>]+src=", html, re.I)
    assert html.count("plotly.js v") == 1
    altered = config.model_dump()
    altered["confidence"]["threshold"] = 0.95
    assert (
        run_analysis(dataset, AnalysisConfig.model_validate(altered)).analysis_id
        != result.analysis_id
    )
    with pytest.raises(InputValidationError, match="not empty"):
        export_result(result, first)


def test_strict_json_hostile_text_formula_safety_and_zero_support(tmp_path):
    table = pd.DataFrame(
        {
            "recording_id": ["=EVIL()"] * 3,
            "animal_id": ["animal_0"] * 3,
            "keypoint": ["center"] * 3,
            "frame": [0, 1, 2],
            "time_s": [0.0, 1.0, 2.0],
            "x_px": [np.nan] * 3,
            "y_px": [np.nan] * 3,
        }
    )
    hostile = '</script><script>alert("bad")</script><img src=x onerror=alert(1)>'
    data = TrackingDataset(table, RecordingMetadata(title=hostile, source_type="real"))
    result = run_analysis(data, AnalysisConfig())
    target = export_result(result, tmp_path / "zero")
    html = (target / "report.html").read_text(encoding="utf-8")
    assert hostile not in html
    assert "&lt;/script&gt;" in html
    summary = strict_json(target / "summary.json")
    assert summary["path_length"] is None
    assert summary["usable_time_s"] == 0
    assert summary["unobserved_time_s"] == 2
    assert summary["states"]["durations_s"]["Unknown"] == 2
    exported = pd.read_csv(target / "processed_samples.csv")
    assert exported.recording_id.iloc[0] == "'=EVIL()"
    safe = spreadsheet_safe(
        pd.DataFrame({"text": ["@cmd", " +cmd", "ordinary"], "x": [-2.0, 1.0, 0.0]})
    )
    assert safe.text.tolist() == ["'@cmd", "' +cmd", "ordinary"]
    assert safe.x.tolist() == [-2.0, 1.0, 0.0]
    assert clean_json({"a": float("nan"), "b": np.float64("inf")}) == {"a": None, "b": None}


def test_line_geometry_breaks_at_invalid_and_hard_boundaries():
    x, y = _broken_lines(
        [0, 1, 2, 3, 4], [0, 1, 2, 3, 4], [True, True, False, True, True], [0, 0, -1, 1, 2]
    )
    assert x == [0, 1, None, 3, None, 4, None]
    assert y == x


def test_many_tiny_segments_are_bounded_without_invented_connections():
    x, _ = _broken_lines(
        np.arange(20000), np.arange(20000), np.ones(20000, dtype=bool), np.arange(20000), limit=100
    )
    assert len(x) <= 150
    assert all(value is None for value in x[1::2])


def test_single_sample_report_and_figures(tmp_path):
    data = TrackingDataset(
        pd.DataFrame(
            {
                "recording_id": ["r"],
                "animal_id": ["a"],
                "keypoint": ["center"],
                "frame": [0],
                "time_s": [0.0],
                "x_px": [3.0],
                "y_px": [4.0],
            }
        )
    )
    result = run_analysis(data, AnalysisConfig())
    assert analysis_figures(result)
    output = export_result(result, tmp_path / "single")
    assert strict_json(output / "summary.json")["observation_span_s"] == 0


def test_export_refuses_overwrite_unrelated_files(tmp_path):
    output = tmp_path / "unrelated"
    output.mkdir()
    (output / "important.txt").write_text("preserve", encoding="utf-8")
    data = TrackingDataset(
        pd.DataFrame(
            {
                "recording_id": ["r"],
                "animal_id": ["a"],
                "keypoint": ["center"],
                "frame": [0],
                "time_s": [0.0],
                "x_px": [3.0],
                "y_px": [4.0],
            }
        )
    )
    result = run_analysis(data, AnalysisConfig())
    with pytest.raises(InputValidationError, match="restricted"):
        export_result(result, output, overwrite=True)
    assert (output / "important.txt").read_text() == "preserve"
