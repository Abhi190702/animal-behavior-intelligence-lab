"""Vectorized tracking validation and shared result contracts."""

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import Field

from abil.config import StrictModel
from abil.errors import InputValidationError

KEY = ["recording_id", "animal_id", "keypoint"]
REQUIRED = KEY + ["frame", "time_s", "x_px", "y_px"]


class RecordingMetadata(StrictModel):
    schema_version: str = "1.0"
    source_type: Literal["synthetic", "real", "unspecified"] = "unspecified"
    title: str = "Untitled tracking dataset"
    recording_id: str = "recording_0"
    subject_id: str | None = None
    original_filenames: list[str] = Field(default_factory=list)
    source_url: str | None = None
    citation: str = "unknown"
    license: str = "unknown"
    coordinate_origin: Literal["top-left", "bottom-left"] = "top-left"
    image_width: int | None = Field(default=None, gt=0)
    image_height: int | None = Field(default=None, gt=0)
    frame_origin: int = Field(default=0, ge=0, le=1)
    frame_offset: int = 0
    time_origin_s: float = 0.0
    timestamp_source: str = "supplied timestamps"
    fps: float | None = Field(default=None, gt=0)
    coordinate_transform: dict[str, Any] = Field(default_factory=dict)
    confidence_meaning: str = "native score; not a calibrated correctness probability"
    extra: dict[str, Any] = Field(default_factory=dict)


def validate_samples(samples: pd.DataFrame, max_rows: int = 2_000_000) -> pd.DataFrame:
    """Reject malformed tokens/order; preserve coordinate NaNs and auxiliary columns."""
    s = samples.copy(deep=True)
    if s.empty:
        raise InputValidationError("Tracking table is empty")
    if len(s) > max_rows:
        raise InputValidationError(f"Normalized row limit exceeded: {max_rows}")
    absent = set(REQUIRED) - set(s.columns)
    if absent:
        raise InputValidationError(f"Missing required columns: {sorted(absent)}")
    for col in KEY:
        if s[col].isna().any() or s[col].astype(str).str.strip().eq("").any():
            raise InputValidationError(f"{col} must contain nonempty identifiers")
        s[col] = s[col].astype(str)
    if "confidence" not in s:
        s["confidence"] = np.nan
    for col in ["frame", "time_s", "x_px", "y_px", "confidence"]:
        original = s[col]
        numeric = pd.to_numeric(original, errors="coerce")
        bad = numeric.isna() & original.notna() & original.astype(str).str.strip().ne("")
        if bad.any():
            raise InputValidationError(f"Malformed {col} at rows {s.index[bad].tolist()[:5]}")
        s[col] = numeric.astype(float)
    frames = s.frame.to_numpy()
    if not np.isfinite(frames).all() or (frames < 0).any() or (frames != np.floor(frames)).any():
        raise InputValidationError("frame must contain nonnegative integers")
    s["frame"] = s.frame.astype(np.int64)
    if not np.isfinite(s.time_s).all() or (s.time_s < 0).any():
        raise InputValidationError("time_s must be finite and nonnegative")
    if np.isinf(s.confidence).any():
        raise InputValidationError("confidence must be finite or missing")
    if s.duplicated(KEY + ["frame"]).any():
        raise InputValidationError("Duplicate recording/animal/keypoint/frame keys")
    if (s.groupby(["recording_id", "frame"]).time_s.nunique() > 1).any():
        raise InputValidationError("Landmarks/animals disagree on source frame timestamp")
    for _, recording in s.groupby("recording_id", sort=False):
        timeline = recording.drop_duplicates("frame").sort_values("frame")
        if (np.diff(timeline.time_s) <= 0).any():
            raise InputValidationError(
                "Recording frame/time relationship must increase across all tracks"
            )
    for _, group in s.groupby(KEY, sort=False):
        if (np.diff(group.frame) <= 0).any() or (np.diff(group.time_s) <= 0).any():
            raise InputValidationError("Frames and times must increase in source trajectory order")
    if "source_row" not in s:
        s["source_row"] = np.arange(len(s)) + 2
    return s.reset_index(drop=True)


@dataclass
class TrackingDataset:
    samples: pd.DataFrame
    metadata: RecordingMetadata = field(default_factory=RecordingMetadata)
    provenance: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self):
        if isinstance(self.metadata, dict):
            self.metadata = RecordingMetadata.model_validate(self.metadata)
        self.samples = validate_samples(self.samples)

    @property
    def fingerprint(self) -> str:
        h = hashlib.sha256(self.samples.to_csv(index=False, float_format="%.17g").encode())
        h.update(self.metadata.model_dump_json().encode())
        h.update(json.dumps(self.provenance, sort_keys=True, default=str).encode())
        return h.hexdigest()


@dataclass
class AnalysisResult:
    samples: pd.DataFrame
    intervals: pd.DataFrame
    bouts: pd.DataFrame
    summary: dict[str, Any]
    quality: dict[str, Any]
    spatial: dict[str, Any]
    states: dict[str, Any]
    config: dict[str, Any]
    warnings: list[str]
    units: dict[str, str]
    provenance: dict[str, Any]
    metadata: dict[str, Any]
    analysis_id: str
