"""Strict JSON and spreadsheet-safe text serialization."""

import json
import math
import os
from datetime import date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd


def clean_json(value: Any) -> Any:
    """Convert numerical missingness to JSON null without permitting NaN tokens."""
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "model_dump"):
        return clean_json(value.model_dump())
    return value


def json_text(value: Any) -> str:
    """Return readable, deterministic-key strict JSON."""
    return json.dumps(clean_json(value), indent=2, sort_keys=True, allow_nan=False)


def write_json(path: str | Path, value: Any) -> None:
    """Atomically replace one JSON file using a same-directory temporary file."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json_text(value) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def spreadsheet_safe(table: pd.DataFrame) -> pd.DataFrame:
    """Prefix dangerous text cells; genuine numeric negatives stay numeric."""
    table = table.copy()
    for column in table.select_dtypes(include=["object", "string"]).columns:
        table[column] = table[column].map(
            lambda x: (
                "'" + x if isinstance(x, str) and x.lstrip().startswith(("=", "+", "-", "@")) else x
            )
        )
    return table
