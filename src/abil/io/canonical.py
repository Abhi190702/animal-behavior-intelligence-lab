"""Canonical UTF-8 CSV ingestion with explicit mapping and time provenance."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from abil.config import Limits
from abil.errors import InputValidationError
from abil.schemas import KEY, REQUIRED, RecordingMetadata, TrackingDataset, validate_samples


def source_bytes(source, limit: int) -> tuple[bytes, str]:
    """Read a user-selected source within a byte limit, never paths from metadata."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise InputValidationError(f"Input file does not exist: {path.name}")
        if path.stat().st_size > limit:
            raise InputValidationError(f"Input exceeds {limit} byte limit")
        return path.read_bytes(), path.name
    if isinstance(source, bytes):
        data, name = source, "uploaded.csv"
    elif hasattr(source, "getvalue"):
        data, name = source.getvalue(), Path(getattr(source, "name", "uploaded.csv")).name
    elif hasattr(source, "read"):
        data = source.read(limit + 1)
        name = Path(getattr(source, "name", "uploaded.csv")).name
    else:
        raise InputValidationError("Expected a selected local file or uploaded bytes")
    if not isinstance(data, bytes):
        data = data.encode("utf-8")
    if len(data) > limit:
        raise InputValidationError(f"Input exceeds {limit} byte limit")
    return data, name


def read_metadata(metadata=None) -> RecordingMetadata:
    """Parse metadata; descriptive URLs and video paths are never opened."""
    if metadata is None:
        return RecordingMetadata()
    if isinstance(metadata, RecordingMetadata):
        return metadata.model_copy(deep=True)
    if isinstance(metadata, dict):
        return RecordingMetadata.model_validate(metadata)
    content, _ = source_bytes(metadata, 2 * 1024**2)
    try:
        return RecordingMetadata.model_validate(json.loads(content.decode("utf-8-sig")))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise InputValidationError(f"Invalid recording metadata: {exc}") from exc


def csv_table(data: bytes, max_rows: int, **kwargs) -> pd.DataFrame:
    """Bound parsing and preserve malformed tokens for useful field-level errors."""
    try:
        table = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig", nrows=max_rows + 1, **kwargs)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise InputValidationError(f"Invalid UTF-8 CSV: {exc}") from exc
    if len(table) > max_rows:
        raise InputValidationError(f"Row limit exceeded: {max_rows}")
    if table.empty:
        raise InputValidationError("Tracking table is empty")
    return table


def mapped_table(table: pd.DataFrame, mapping=None) -> pd.DataFrame:
    """Mapping keys are canonical names; values are exact source column names."""
    mapping = mapping or {}
    allowed = set(REQUIRED + ["confidence"])
    if set(mapping) - allowed:
        raise InputValidationError(f"Unknown mapping targets: {sorted(set(mapping) - allowed)}")
    if len(set(mapping.values())) != len(mapping):
        raise InputValidationError("A source column cannot map to more than one canonical field")
    missing = set(mapping.values()) - set(table.columns)
    if missing:
        raise InputValidationError(f"Mapped source columns missing: {sorted(missing)}")
    result = table.rename(columns={source: target for target, source in mapping.items()})
    if result.columns.duplicated().any():
        raise InputValidationError("Mapping creates duplicate canonical columns")
    return result


def preview_tracking(path, mapping=None, limits: Limits | None = None) -> dict:
    """Inspect CSV before analysis, including coordinates that lack usable timing."""
    limits = limits or Limits()
    data, name = source_bytes(path, limits.tracking_bytes)
    table = mapped_table(csv_table(data, limits.max_rows), mapping)
    return {
        "filename": name,
        "row_count": len(table),
        "columns": list(table.columns),
        "recordings": table.recording_id.dropna().astype(str).unique().tolist()
        if "recording_id" in table
        else [],
        "animals": table.animal_id.dropna().astype(str).unique().tolist()
        if "animal_id" in table
        else [],
        "keypoints": table.keypoint.dropna().astype(str).unique().tolist()
        if "keypoint" in table
        else [],
        "time_source": "supplied timestamps" if "time_s" in table else "FPS required",
        "unmapped_fields": sorted(set(table.columns) - set(REQUIRED + ["confidence"])),
        "head": table.head(20),
    }


def normalize_table(
    table: pd.DataFrame,
    metadata: RecordingMetadata,
    *,
    fps=None,
    frame_origin=None,
    frame_offset=None,
    defaults=None,
    normalize_order=False,
    max_rows=2_000_000,
) -> tuple[pd.DataFrame, RecordingMetadata, dict, list[str]]:
    """Normalize explicit indexing only; never guess FPS or reorder bad timing."""
    table = table.copy(deep=True)
    meta = metadata.model_copy(deep=True)
    origin = meta.frame_origin if frame_origin is None else frame_origin
    offset = meta.frame_offset if frame_offset is None else frame_offset
    if isinstance(origin, bool) or origin not in (0, 1):
        raise InputValidationError("frame_origin must be explicitly 0 or 1")
    if not isinstance(offset, (int, np.integer)) or isinstance(offset, bool):
        raise InputValidationError("frame_offset must be an integer")
    selected_fps = meta.fps if fps is None else fps
    if selected_fps is not None and (not np.isfinite(selected_fps) or selected_fps <= 0):
        raise InputValidationError("FPS must be finite and positive")
    chosen_defaults = {
        "recording_id": meta.recording_id,
        "animal_id": "animal_0",
        "keypoint": "center",
    }
    if defaults:
        if set(defaults) - set(KEY):
            raise InputValidationError("Defaults can only define recording_id, animal_id, keypoint")
        chosen_defaults.update(defaults)
    applied = {}
    warnings = []
    for col, default in chosen_defaults.items():
        if col not in table:
            table[col] = default
            applied[col] = default
    if applied:
        warnings.append(
            f"User-configurable single-track identifier defaults applied: {applied}. Track labels are not biological identity."
        )
    if "frame" not in table:
        raise InputValidationError(
            "Missing frame column; map source video-frame indices explicitly"
        )
    if "source_row" not in table:
        table["source_row"] = np.arange(len(table)) + 2
    source_frame = pd.to_numeric(table.frame, errors="coerce")
    if (
        source_frame.isna().any()
        or not np.isfinite(source_frame).all()
        or (source_frame % 1 != 0).any()
    ):
        bad = table.index[
            source_frame.isna() | ~np.isfinite(source_frame) | (source_frame % 1 != 0)
        ]
        raise InputValidationError(f"Malformed or nonintegral frame at rows {bad.tolist()[:5]}")
    table["source_frame"] = source_frame
    table["frame"] = source_frame - origin + offset
    if "time_s" not in table or table.time_s.isna().all():
        if selected_fps is None:
            raise InputValidationError(
                "No valid timestamps: supply a finite positive FPS and explicit frame offset. Coordinate preview remains available."
            )
        table["time_s"] = table.frame / selected_fps - meta.time_origin_s
        meta.timestamp_source = "normalized source frame / supplied FPS minus time_origin_s"
    else:
        if meta.time_origin_s:
            original_time = pd.to_numeric(table.time_s, errors="coerce")
            if original_time.isna().any():
                raise InputValidationError("Malformed time_s; cannot apply time-origin mapping")
            table["source_time_s"] = original_time
            table["time_s"] = original_time - meta.time_origin_s
        meta.timestamp_source = (
            "supplied timestamps"
            if not meta.time_origin_s
            else "supplied timestamps minus time_origin_s"
        )
    meta.frame_origin, meta.frame_offset, meta.fps = origin, offset, selected_fps
    if normalize_order:
        table = table.sort_values(KEY + ["frame"], kind="stable").reset_index(drop=True)
        warnings.append(
            "Explicit source-row normalization by trajectory and frame was applied; source_row retained."
        )
    table = validate_samples(table, max_rows=max_rows)
    provenance = {
        "frame_origin": origin,
        "frame_offset": offset,
        "time_origin_s": meta.time_origin_s,
        "fps": selected_fps,
        "timestamp_source": meta.timestamp_source,
        "row_order_normalized": normalize_order,
        "identifier_defaults": applied,
    }
    return table, meta, provenance, warnings


def read_tracking(
    path,
    metadata=None,
    mapping=None,
    fps=None,
    frame_origin=None,
    frame_offset=None,
    defaults=None,
    normalize_order=False,
    limits: Limits | None = None,
) -> TrackingDataset:
    """Import canonical or explicitly mapped CSV; preserve all auxiliary columns."""
    limits = limits or Limits()
    content, name = source_bytes(path, limits.tracking_bytes)
    table = mapped_table(csv_table(content, limits.max_rows), mapping)
    meta = read_metadata(metadata)
    if not meta.original_filenames:
        meta.original_filenames = [name]
    table, meta, provenance, warnings = normalize_table(
        table,
        meta,
        fps=fps,
        frame_origin=frame_origin,
        frame_offset=frame_offset,
        defaults=defaults,
        normalize_order=normalize_order,
        max_rows=limits.max_rows,
    )
    provenance.update(
        {
            "adapter": "canonical",
            "input_sha256": hashlib.sha256(content).hexdigest(),
            "column_mapping": mapping or {},
            "unmapped_fields": sorted(
                set(table.columns)
                - set(REQUIRED + ["confidence", "source_row", "source_frame", "source_time_s"])
            ),
        }
    )
    return TrackingDataset(table, meta, provenance, warnings)
