"""Narrow DeepLabCut single-animal prediction CSV adapter."""

import csv
import hashlib
import io
from itertools import islice

import numpy as np
import pandas as pd

from abil.config import Limits
from abil.errors import InputValidationError, UnsupportedFormatError
from abil.io.canonical import csv_table, normalize_table, read_metadata, source_bytes
from abil.schemas import TrackingDataset


def read_dlc(
    path,
    metadata=None,
    *,
    scorer: str | None = None,
    fps=None,
    frame_origin=None,
    frame_offset=None,
    defaults=None,
    normalize_order=False,
    limits: Limits | None = None,
) -> TrackingDataset:
    """Read scorer/bodyparts/coords headers with numeric source video frames."""
    limits = limits or Limits()
    data, name = source_bytes(path, limits.tracking_bytes)
    try:
        header = list(islice(csv.reader(io.StringIO(data.decode("utf-8-sig"))), 3))
    except (UnicodeDecodeError, csv.Error) as exc:
        raise UnsupportedFormatError(f"Invalid DLC CSV: {exc}") from exc
    if len(header) != 3 or [row[0].strip() for row in header if row] != [
        "scorer",
        "bodyparts",
        "coords",
    ]:
        raise UnsupportedFormatError(
            "DLC requires three headers scorer/bodyparts/coords; multi-animal and training-label tables are unsupported"
        )
    table = csv_table(data, limits.max_rows, header=[0, 1, 2], index_col=0)
    scorers = list(dict.fromkeys(table.columns.get_level_values(0)))
    if scorer is None:
        if len(scorers) != 1:
            raise InputValidationError(f"Select a DLC scorer explicitly from {scorers}")
        scorer = scorers[0]
    if scorer not in scorers:
        raise InputValidationError(f"Scorer {scorer!r} not present; available {scorers}")
    source_frame = pd.to_numeric(pd.Series(table.index), errors="coerce")
    if (
        source_frame.isna().any()
        or not np.isfinite(source_frame).all()
        or (source_frame % 1 != 0).any()
    ):
        raise UnsupportedFormatError(
            "DLC adapter requires numeric video-frame indices; image-label training tables are not video predictions"
        )
    selected = table[scorer]
    parts = list(dict.fromkeys(selected.columns.get_level_values(0)))
    if len(parts) * len(table) > limits.max_rows:
        raise InputValidationError("DLC expanded landmark row limit exceeded")
    rows = []
    for part in parts:
        coords = selected[part]
        if set(coords.columns) - {"x", "y", "likelihood"} or not {"x", "y"} <= set(coords.columns):
            raise UnsupportedFormatError(f"Unsupported DLC coordinate fields for {part!r}")
        rows.append(
            pd.DataFrame(
                {
                    "keypoint": part,
                    "frame": source_frame.to_numpy(),
                    "x_px": coords.x.to_numpy(),
                    "y_px": coords.y.to_numpy(),
                    "confidence": coords.likelihood.to_numpy()
                    if "likelihood" in coords
                    else np.nan,
                    "source_row": np.arange(len(table)) + 4,
                }
            )
        )
    normalized, meta, provenance, warnings = normalize_table(
        pd.concat(rows, ignore_index=True),
        read_metadata(metadata),
        fps=fps,
        frame_origin=frame_origin,
        frame_offset=frame_offset,
        defaults=defaults,
        normalize_order=normalize_order,
        max_rows=limits.max_rows,
    )
    scored = normalized.confidence.dropna()
    if ((scored < 0) | (scored > 1)).any():
        raise InputValidationError("DLC likelihood must be missing or in [0,1]")
    if not meta.original_filenames:
        meta.original_filenames = [name]
    meta.confidence_meaning = (
        "DLC per-point likelihood in [0,1]; not a calibrated correctness probability"
    )
    provenance.update(
        {
            "adapter": "dlc-csv",
            "scorer": scorer,
            "available_scorers": scorers,
            "input_sha256": hashlib.sha256(data).hexdigest(),
            "fixture_contract": "single-animal three-level video prediction CSV",
        }
    )
    return TrackingDataset(normalized, meta, provenance, warnings)
