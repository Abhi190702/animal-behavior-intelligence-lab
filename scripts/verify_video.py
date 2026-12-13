"""Create a small explicit synthetic video and a real pipeline export for CLI verification."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from abil.config import AnalysisConfig
from abil.errors import InputValidationError, OptionalDependencyError
from abil.pipeline import run_analysis
from abil.reporting import export_result
from abil.schemas import RecordingMetadata, TrackingDataset


def create_example(output: Path) -> None:
    try:
        import cv2
    except ImportError as exc:
        raise OptionalDependencyError("Install the video extra") from exc
    if output.exists() and any(output.iterdir()):
        raise InputValidationError("Video verification requires a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    n, fps = 30, 10
    samples = pd.DataFrame(
        {
            "recording_id": "synthetic_video",
            "animal_id": "a",
            "keypoint": "center",
            "frame": np.arange(n),
            "time_s": np.arange(n) / fps,
            "x_px": 100 + np.arange(n) * 3,
            "y_px": 240.0,
            "confidence": 0.95,
        }
    )
    metadata = RecordingMetadata(
        source_type="synthetic",
        title="SYNTHETIC VIDEO CHECK",
        recording_id="synthetic_video",
        image_width=640,
        image_height=480,
        fps=fps,
        extra={"purpose": "codec and alignment software fixture"},
    )
    result = run_analysis(TrackingDataset(samples, metadata), AnalysisConfig())
    export_result(result, output / "analysis")
    writer = cv2.VideoWriter(
        str(output / "source.avi"), cv2.VideoWriter_fourcc(*"MJPG"), fps, (640, 480)
    )
    try:
        if not writer.isOpened():
            raise InputValidationError("MJPG codec unavailable for local video verification")
        for row in samples.itertuples():
            frame = np.full((480, 640, 3), 235, np.uint8)
            cv2.circle(frame, (int(row.x_px), int(row.y_px)), 14, (80, 130, 40), -1)
            cv2.putText(
                frame, "SYNTHETIC DEMO", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (20, 20, 20), 2
            )
            writer.write(frame)
    finally:
        writer.release()
    (output / "alignment.json").write_text(
        json.dumps({"correspondence_confirmed": True, "constant_rate_confirmed": True}),
        encoding="utf-8",
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    create_example(parser.parse_args().output)
