"""Video mappings are tested without codecs; the codec integration is optional."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from abil.errors import InputValidationError
from abil.io.video import (
    VideoAlignment,
    annotate_frame,
    export_overlay,
    inspect_video,
    load_overlay_analysis,
    map_frame,
    read_frame,
    transform_points,
    validate_alignment,
)


def samples_fixture(n=3, fps=10):
    return pd.DataFrame(
        {
            "frame": range(n),
            "time_s": np.arange(n) / fps,
            "x_px": np.arange(n) + 10.0,
            "y_px": 20.0,
            "analysis_valid": True,
            "interpolated": False,
            "segment_id": 0,
        }
    )


def confirmed(**kwargs):
    return VideoAlignment(correspondence_confirmed=True, constant_rate_confirmed=True, **kwargs)


def test_coordinate_and_frame_offset_mapping():
    a = confirmed(scale_x=0.5, scale_y=0.25, offset_x=100, offset_y=30, frame_offset=20)
    np.testing.assert_allclose(transform_points([[10, 5], [0, 0]], a), [[120, 50], [100, 30]])
    assert map_frame(7, a) == 27
    with pytest.raises(ValidationError):
        VideoAlignment(scale_x=0)


def test_alignment_checks_without_codec():
    samples = samples_fixture()
    info = {"width": 640, "height": 480, "reported_frame_count": 30, "nominal_fps": 10}
    assert validate_alignment(samples, info, confirmed())["source_fps"] == 10
    assert (
        validate_alignment(samples, info, confirmed(frame_offset=10, time_offset_s=1))["alignment"][
            "frame_offset"
        ]
        == 10
    )
    with pytest.raises(InputValidationError, match="same recording"):
        validate_alignment(samples, info, VideoAlignment())
    with pytest.raises(InputValidationError, match="constant-frame-rate"):
        validate_alignment(samples, info, VideoAlignment(correspondence_confirmed=True))
    with pytest.raises(InputValidationError, match="timestamps disagree"):
        validate_alignment(samples, info, confirmed(frame_offset=10))
    with pytest.raises(InputValidationError, match="outside the source video"):
        validate_alignment(samples, info, confirmed(frame_offset=30))
    with pytest.raises(InputValidationError, match="dimensions"):
        validate_alignment(samples, info, confirmed(), {"image_width": 1000, "image_height": 480})


def write_bundle(root, n=12, fps=10):
    root.mkdir()
    samples = samples_fixture(n, fps)
    samples.to_csv(root / "processed_samples.csv", index=False)
    pd.DataFrame(
        {
            "start_frame": range(n - 1),
            "end_frame": range(1, n),
            "valid": True,
            "speed": 10.0,
            "state": "Locomotion",
        }
    ).to_csv(root / "interval_metrics.csv", index=False)
    (root / "config_resolved.json").write_text("{}", encoding="utf-8")
    checksums = {
        name: {"sha256": hashlib.sha256((root / name).read_bytes()).hexdigest()}
        for name in ["processed_samples.csv", "interval_metrics.csv", "config_resolved.json"]
    }
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "analysis_id": "constructed-video-test",
                "artifacts": checksums,
                "metadata": {"source_type": "synthetic", "image_width": 64, "image_height": 48},
                "units": {"speed": "px/s"},
            }
        ),
        encoding="utf-8",
    )


def test_overlay_bundle_checksums_reject_tampering(tmp_path):
    bundle = tmp_path / "bundle"
    write_bundle(bundle)
    samples, _, _ = load_overlay_analysis(bundle)
    assert len(samples) == 12
    (bundle / "processed_samples.csv").write_text("tampered", encoding="utf-8")
    with pytest.raises(InputValidationError, match="checksum"):
        load_overlay_analysis(bundle)


@pytest.mark.video
def test_actual_video_inspection_frame_overlay_roundtrip(tmp_path):
    cv2 = pytest.importorskip("cv2", reason="Optional OpenCV video extra is unavailable")
    source = tmp_path / "source.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    if not writer.isOpened():
        writer.release()
        pytest.skip("Local OpenCV MJPG codec unavailable")
    try:
        for i in range(12):
            image = np.zeros((48, 64, 3), dtype=np.uint8)
            cv2.circle(image, (10 + i, 20), 3, (50, 100, 200), -1)
            writer.write(image)
    finally:
        writer.release()
    info = inspect_video(source)
    assert (info["width"], info["height"], info["reported_frame_count"]) == (64, 48, 12)
    assert info["constant_frame_rate_verified"] is False
    rgb = read_frame(source, 2)
    assert rgb.shape == (48, 64, 3)
    bundle = tmp_path / "bundle"
    write_bundle(bundle)
    sample, interval, _ = load_overlay_analysis(bundle)
    marked = annotate_frame(rgb, sample, interval, 2, confirmed(), synthetic=True)
    assert np.any(marked != rgb)
    output = tmp_path / "annotated.avi"
    result = export_overlay(source, bundle, output, confirmed(), codec="MJPG")
    assert result["frames_written"] == result["frames_redecoded"] == 12
    assert output.stat().st_size > 0
    assert output.with_suffix(".avi.json").is_file()
    assert result["source_type"] == "synthetic"
    with pytest.raises(InputValidationError, match="already exists"):
        export_overlay(source, bundle, output, confirmed(), codec="MJPG")
    with pytest.raises(InputValidationError, match="outside reported"):
        read_frame(source, 12)
    # Exercise CLI progress wiring as well as the service, even for short videos.
    from abil.cli import main

    alignment_path = tmp_path / "alignment.json"
    alignment_path.write_text(confirmed().model_dump_json(), encoding="utf-8")
    cli_output = tmp_path / "cli annotated.avi"
    assert (
        main(
            [
                "overlay",
                "--video",
                str(source),
                "--analysis",
                str(bundle),
                "--alignment",
                str(alignment_path),
                "--output",
                str(cli_output),
                "--codec",
                "MJPG",
            ]
        )
        == 0
    )
    assert json.loads(cli_output.with_suffix(".avi.json").read_text())["frames_redecoded"] == 12
