"""Local video inspection and explicit, verified prediction overlays.

OpenCV is optional. Nominal FPS alone never establishes constant frame timing.
"""

import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from pydantic import Field

from abil.config import Limits, StrictModel
from abil.errors import InputValidationError, OptionalDependencyError


def _file_checksum(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class VideoAlignment(StrictModel):
    """User-confirmed mapping: source frame = tracking frame + frame_offset."""

    correspondence_confirmed: bool = False
    constant_rate_confirmed: bool = False
    frame_offset: int = 0
    time_offset_s: float = 0.0
    scale_x: float = Field(default=1.0, gt=0)
    scale_y: float = Field(default=1.0, gt=0)
    offset_x: float = Field(default=0.0, ge=0)
    offset_y: float = Field(default=0.0, ge=0)


def _cv2():
    try:
        import cv2
    except ImportError as exc:
        raise OptionalDependencyError('Video requires: python -m pip install ".[video]"') from exc
    return cv2


def _selected_video(path, limits: Limits) -> Path:
    selected = Path(path)
    if selected.suffix.lower() not in {".mp4", ".avi", ".mov"}:
        raise InputValidationError(
            "Video input must be MP4, AVI, or MOV with a local supported decoder"
        )
    if not selected.is_file() or selected.stat().st_size == 0:
        raise InputValidationError("Selected video is missing or empty")
    if selected.stat().st_size > limits.video_bytes:
        raise InputValidationError(f"Video exceeds {limits.video_bytes} byte limit")
    return selected


def _positive(value, integer=False):
    if not np.isfinite(value) or value <= 0:
        return None
    return int(round(value)) if integer else float(value)


def inspect_video(path, limits: Limits | None = None) -> dict:
    """Decode one frame and report defensive metadata, without assuming CFR."""
    cv2 = _cv2()
    selected = _selected_video(path, limits or Limits())
    cap = cv2.VideoCapture(str(selected))
    try:
        if not cap.isOpened():
            raise InputValidationError("Local decoder could not open the selected video")
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            raise InputValidationError("Video opened but the first frame could not be decoded")
        height, width = frame.shape[:2]
        fps = _positive(cap.get(cv2.CAP_PROP_FPS))
        count = _positive(cap.get(cv2.CAP_PROP_FRAME_COUNT), integer=True)
        code = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00") or None
        return {
            "filename": selected.name,
            "width": width,
            "height": height,
            "reported_frame_count": count,
            "nominal_fps": fps,
            "estimated_playback_duration_s": count / fps if count and fps else None,
            "codec": codec,
            "first_frame_decoded": True,
            "constant_frame_rate_verified": False,
            "timing_note": "Playback duration is frame-count / nominal-FPS estimate; decoder metadata does not prove constant frame timing.",
        }
    finally:
        cap.release()


def read_frame(path, frame_index: int, limits: Limits | None = None) -> np.ndarray:
    """Decode one selected source frame into RGB for the UI."""
    cv2 = _cv2()
    selected = _selected_video(path, limits or Limits())
    if (
        isinstance(frame_index, bool)
        or not isinstance(frame_index, (int, np.integer))
        or frame_index < 0
    ):
        raise InputValidationError("Frame index must be a nonnegative integer")
    cap = cv2.VideoCapture(str(selected))
    try:
        if not cap.isOpened():
            raise InputValidationError("Local decoder could not open the selected video")
        count = _positive(cap.get(cv2.CAP_PROP_FRAME_COUNT), integer=True)
        if count is not None and frame_index >= count:
            raise InputValidationError(f"Frame index is outside reported count {count}")
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index)):
            raise InputValidationError("Decoder does not support requested frame seeking")
        ok, frame = cap.read()
        if not ok or frame is None:
            raise InputValidationError(f"Could not decode source frame {frame_index}")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def transform_points(points, alignment: VideoAlignment) -> np.ndarray:
    """Invert declared resize then apply original-image crop offsets."""
    a = VideoAlignment.model_validate(alignment)
    xy = np.asarray(points, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise InputValidationError("Coordinates must be an N by 2 array")
    return xy / np.array([a.scale_x, a.scale_y]) + np.array([a.offset_x, a.offset_y])


def map_frame(tracking_frame: int, alignment: VideoAlignment) -> int:
    """Return original-video frame index without changing analysis support."""
    if int(tracking_frame) != tracking_frame:
        raise InputValidationError("Tracking frame must be integral")
    return int(tracking_frame) + alignment.frame_offset


def validate_alignment(
    samples: pd.DataFrame, video_info: dict, alignment: VideoAlignment, metadata=None
) -> dict:
    """Check source-frame bounds, timing, and declared coordinate space."""
    a = VideoAlignment.model_validate(alignment)
    if not a.correspondence_confirmed:
        raise InputValidationError(
            "Explicitly confirm that tracking and video describe the same recording"
        )
    if not a.constant_rate_confirmed:
        raise InputValidationError(
            "Confirm a known constant-frame-rate source or explicit constant-frame-time policy; nominal FPS is insufficient"
        )
    required = {"frame", "time_s", "x_px", "y_px", "analysis_valid"}
    if samples.empty or not required <= set(samples):
        raise InputValidationError(f"Overlay samples require {sorted(required)}")
    if samples.frame.duplicated().any():
        raise InputValidationError("Overlay requires one selected analysis trajectory")
    fps, count = video_info.get("nominal_fps"), video_info.get("reported_frame_count")
    if not fps or not count:
        raise InputValidationError("Verified overlay needs available positive FPS and frame count")
    frames = samples.frame.to_numpy(dtype=float) + a.frame_offset
    if (
        not np.isfinite(frames).all()
        or (frames % 1 != 0).any()
        or (frames < 0).any()
        or (frames >= count).any()
    ):
        raise InputValidationError("Tracking-to-video frame mapping falls outside the source video")
    times = samples.time_s.to_numpy(dtype=float) + a.time_offset_s
    tolerance = max(1e-6, 0.01 / fps)
    if not np.isfinite(times).all() or not np.allclose(times, frames / fps, rtol=0, atol=tolerance):
        raise InputValidationError(
            "Tracking timestamps disagree with declared constant frame timing; check frame_offset and time_offset_s"
        )
    width, height = video_info["width"], video_info["height"]
    if a.offset_x >= width or a.offset_y >= height:
        raise InputValidationError("Crop offset lies outside the original video")
    if metadata is not None:
        meta = metadata.model_dump() if hasattr(metadata, "model_dump") else metadata
        source_width, source_height = meta.get("image_width"), meta.get("image_height")
        if source_width and source_height:
            if (
                source_width / a.scale_x + a.offset_x > width + 1e-6
                or source_height / a.scale_y + a.offset_y > height + 1e-6
            ):
                raise InputValidationError(
                    "Declared coordinate dimensions and resize/crop mapping exceed the original video"
                )
    valid = samples.analysis_valid.astype(bool).to_numpy()
    mapped = transform_points(samples.loc[valid, ["x_px", "y_px"]].to_numpy(), a)
    if not np.isfinite(mapped).all():
        raise InputValidationError("Valid overlay samples contain nonfinite coordinates")
    if len(mapped) and (
        (mapped[:, 0] < 0).any()
        or (mapped[:, 0] >= width).any()
        or (mapped[:, 1] < 0).any()
        or (mapped[:, 1] >= height).any()
    ):
        raise InputValidationError(
            "Valid mapped landmarks lie outside the source image; review coordinates and transform"
        )
    return {
        "alignment": a.model_dump(),
        "timestamp_tolerance_s": tolerance,
        "source_width": width,
        "source_height": height,
        "source_fps": fps,
    }


def annotate_frame(
    frame_rgb: np.ndarray,
    samples: pd.DataFrame,
    intervals: pd.DataFrame,
    frame_index: int,
    alignment: VideoAlignment,
    *,
    synthetic: bool = False,
    speed_unit: str = "px/s",
    trail_length: int = 30,
) -> np.ndarray:
    """Draw the selected prediction point and segmented trail on a copy of RGB frame."""
    cv2 = _cv2()
    a = VideoAlignment.model_validate(alignment)
    if not a.correspondence_confirmed or not a.constant_rate_confirmed:
        raise InputValidationError(
            "Confirm video correspondence and constant frame timing before annotation"
        )
    if not 0 <= trail_length <= 5000:
        raise InputValidationError("Trail length must be between 0 and 5000 samples")
    output = np.asarray(frame_rgb).copy()
    target = frame_index - a.frame_offset
    row = samples.loc[samples.frame == target]
    label = "speed N/A | state Unknown"
    if not row.empty:
        point = row.iloc[0]
        # Trails stop at invalid positions and segment changes. Final endpoint has no new interval.
        history = samples.loc[samples.frame <= target].tail(trail_length + 1)
        previous = None
        for _, item in history.iterrows():
            if not bool(item.analysis_valid):
                previous = None
                continue
            xy = transform_points([[item.x_px, item.y_px]], a)[0]
            pixel = tuple(np.rint(xy).astype(int))
            if previous is not None and item.get("segment_id") == previous[1]:
                cv2.line(output, previous[0], pixel, (32, 160, 200), 2)
            previous = (pixel, item.get("segment_id"))
        if bool(point.analysis_valid):
            xy = tuple(np.rint(transform_points([[point.x_px, point.y_px]], a)[0]).astype(int))
            color = (230, 145, 30) if bool(point.get("interpolated", False)) else (20, 170, 90)
            cv2.circle(output, xy, 6, color, 2 if bool(point.get("interpolated", False)) else -1)
        if "start_frame" in intervals:
            interval = intervals.loc[intervals.start_frame == target]
            if not interval.empty and bool(interval.iloc[0].get("valid", False)):
                item = interval.iloc[0]
                speed = item.get("speed")
                speed_text = (
                    f"{speed:.2f} {speed_unit}" if pd.notna(speed) and np.isfinite(speed) else "N/A"
                )
                label = f"speed {speed_text} | state {item.get('state', 'Unknown')}"
        label = f"t={float(point.time_s):.3f}s | {label}"
    cv2.putText(
        output,
        f"frame {frame_index} | {label}",
        (8, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        2,
    )
    if synthetic:
        cv2.putText(
            output,
            "SYNTHETIC DEMO",
            (8, output.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 215, 0),
            2,
        )
    return output


def _safe_artifact(root: Path, name: str) -> Path:
    path = root / name
    if path.is_symlink() or path.resolve().parent != root.resolve() or not path.is_file():
        raise InputValidationError(f"Missing or unsafe analysis artifact {name}")
    return path


def load_overlay_analysis(analysis_dir) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load completed analysis tables and verify their recorded checksums."""
    root = Path(analysis_dir)
    manifest = json.loads(_safe_artifact(root, "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("analysis_id"):
        raise InputValidationError(
            "Overlay requires a completed analysis manifest with analysis_id"
        )
    checksums = manifest.get("artifacts", manifest.get("output_checksums", {}))
    for name in ("processed_samples.csv", "interval_metrics.csv", "config_resolved.json"):
        file = _safe_artifact(root, name)
        entry = checksums.get(name)
        expected = entry.get("sha256") if isinstance(entry, dict) else entry
        if not expected or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise InputValidationError(f"Analysis artifact checksum missing or mismatched: {name}")
    samples = pd.read_csv(root / "processed_samples.csv")
    intervals = pd.read_csv(root / "interval_metrics.csv")
    return samples, intervals, manifest


def export_overlay(
    video_path,
    analysis_dir,
    output_path,
    alignment: VideoAlignment,
    *,
    codec: str = "mp4v",
    progress: Callable[[int, int], None] | None = None,
    limits: Limits | None = None,
) -> dict:
    """Stream an overlay at original dimensions/FPS and reopen every written frame."""
    cv2 = _cv2()
    limits = limits or Limits()
    info = inspect_video(video_path, limits)
    samples, intervals, manifest = load_overlay_analysis(analysis_dir)
    metadata = manifest.get("metadata", manifest.get("provenance", {}).get("metadata", {}))
    relationship = validate_alignment(samples, info, alignment, metadata)
    output = Path(output_path)
    if output.suffix.lower() not in {".mp4", ".avi", ".mov"} or len(codec) != 4:
        raise InputValidationError("Overlay output needs MP4/AVI/MOV and a four-character codec")
    sidecar = output.with_suffix(output.suffix + ".json")
    if output.exists() or sidecar.exists():
        raise InputValidationError("Overlay output already exists; choose a new output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*codec),
        info["nominal_fps"],
        (info["width"], info["height"]),
    )
    count = 0
    success = False
    try:
        if not cap.isOpened() or not writer.isOpened():
            raise InputValidationError(f"Video reader/writer unavailable for codec {codec}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            marked = annotate_frame(
                rgb,
                samples,
                intervals,
                count,
                alignment,
                synthetic=metadata.get("source_type") == "synthetic",
                speed_unit=manifest.get("units", {}).get("speed", "px/s"),
            )
            writer.write(cv2.cvtColor(marked, cv2.COLOR_RGB2BGR))
            count += 1
            if progress and (count % 30 == 0 or count == info["reported_frame_count"]):
                progress(count, info["reported_frame_count"])
        if count != info["reported_frame_count"]:
            raise InputValidationError(
                f"Source decode stopped at {count}, expected {info['reported_frame_count']}; no successful overlay produced"
            )
        writer.release()
        cap.release()
        verify = cv2.VideoCapture(str(output))
        decoded = 0
        try:
            if not verify.isOpened():
                raise InputValidationError("Written overlay cannot be reopened")
            while True:
                ok, frame = verify.read()
                if not ok:
                    break
                if frame.shape[:2] != (info["height"], info["width"]):
                    raise InputValidationError("Written overlay dimensions changed")
                decoded += 1
        finally:
            verify.release()
        if decoded != count or count == 0 or output.stat().st_size == 0:
            raise InputValidationError("Written overlay failed decoded frame-count verification")
        record = {
            "analysis_id": manifest["analysis_id"],
            "codec": codec,
            "frames_written": count,
            "frames_redecoded": decoded,
            "width": info["width"],
            "height": info["height"],
            "fps": info["nominal_fps"],
            "relationship": relationship,
            "source_type": metadata.get("source_type", "unspecified"),
            "video_sha256": _file_checksum(video_path),
            "output_sha256": _file_checksum(output),
            "browser_playback": "not verified; local decoder verification only",
        }
        sidecar.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
        success = True
        return record
    finally:
        writer.release()
        cap.release()
        if not success:
            # These files were exclusively created by this operation, never pre-existing outputs.
            output.unlink(missing_ok=True)
            sidecar.unlink(missing_ok=True)
