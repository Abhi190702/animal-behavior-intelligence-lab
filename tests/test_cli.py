"""Public CLI routing, failure semantics, and installed resource consistency."""

import json
from pathlib import Path

import pandas as pd
import pytest

from abil.cli import main
from abil.config import load_config
from abil.errors import InputValidationError
from abil.schemas import TrackingDataset


@pytest.mark.parametrize("preset", ["default", "demo"])
def test_bundled_defaults_match_complete_examples(preset):
    assert load_config(Path("configs") / f"{preset}.yaml") == load_config(preset=preset)


def test_cli_invalid_input_and_all_invalid_report(tmp_path, capsys):
    assert main(["validate", "--input", str(tmp_path / "missing.csv")]) == 2
    source = tmp_path / "all invalid with spaces.csv"
    source.write_text("frame,time_s,x_px,y_px\n0,0,,\n1,1,,\n2,2,,\n", encoding="utf-8")
    output = tmp_path / "valid quality report"
    assert main(["analyze", "--input", str(source), "--output", str(output)]) == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["path_length"] is None
    assert summary["usable_time_s"] == 0
    assert summary["states"]["durations_s"]["Unknown"] == 2
    assert main(["analyze", "--input", str(source), "--output", str(output)]) == 2


def test_disjoint_tracks_must_share_increasing_recording_time():
    samples = pd.DataFrame(
        {
            "recording_id": "r",
            "animal_id": ["a", "a", "b"],
            "keypoint": "center",
            "frame": [0, 2, 1],
            "time_s": [0, 2, 10],
            "x_px": 0,
            "y_px": 0,
        }
    )
    with pytest.raises(InputValidationError, match="Recording frame/time"):
        TrackingDataset(samples)


def test_cli_yaml_and_configured_import_limits(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("frame,time_s,x_px,y_px\n0,0,0,0\n1,1,1,1\n", encoding="utf-8")
    settings = tmp_path / "settings.yaml"
    settings.write_text("timing: [invalid", encoding="utf-8")
    assert main(["validate", "--input", str(source), "--config", str(settings)]) == 2
    settings.write_text("limits:\n  tracking_bytes: 1\n", encoding="utf-8")
    assert main(["validate", "--input", str(source), "--config", str(settings)]) == 2
    settings.write_text("{}", encoding="utf-8")
    assert (
        main(
            [
                "sensitivity",
                "--input",
                str(source),
                "--config",
                str(settings),
                "--gaps",
                "bad",
                "--output",
                str(tmp_path / "experiment"),
            ]
        )
        == 2
    )
