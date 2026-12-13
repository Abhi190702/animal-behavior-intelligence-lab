"""Time-clipped features, grouped evaluation, and trusted local model storage.

Features are computed from the shared pipeline's intervals. Annotation labels and
identifiers are audit columns, never predictors. Pickled estimators are executable
artifacts: only this application's locally registered models may be loaded.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import re
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Mapping

import numpy as np
import pandas as pd
import yaml
from pydantic import Field, model_validator

from abil import __version__
from abil.config import AnalysisConfig, StrictModel
from abil.errors import InputValidationError, OptionalDependencyError
from abil.schemas import AnalysisResult, RecordingMetadata

FEATURE_NAMES = [
    "mean_speed",
    "speed_std",
    "max_speed",
    "mean_abs_acceleration",
    "max_abs_acceleration",
    "mean_abs_angular_velocity",
    "max_abs_angular_velocity",
    "observed_path_length",
    "segment_displacement",
    "segment_straightness",
    "observed_coverage",
    "processed_coverage",
    "interpolated_fraction",
]
ANNOTATION_COLUMNS = ["recording_id", "animal_id", "start_s", "end_s", "label"]


class WindowConfig(StrictModel):
    duration_s: float = Field(default=2.0, gt=0)
    minimum_observed_coverage: float = Field(default=0.8, ge=0, le=1)
    minimum_annotation_coverage: float = Field(default=0.8, ge=0, le=1)
    minimum_label_dominance: float = Field(default=0.8, ge=0, le=1)


class MLConfig(StrictModel):
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    windows: WindowConfig = Field(default_factory=WindowConfig)
    labels: list[str] = Field(default_factory=lambda: ["rest", "movement", "turn"])
    seed: int = 42
    trees: int = Field(default=80, ge=1, le=300)
    workers: int = Field(default=1, ge=1, le=4)

    @model_validator(mode="after")
    def vocabulary(self):
        if len(self.labels) < 2 or len(set(self.labels)) != len(self.labels):
            raise ValueError("Provide at least two distinct vocabulary labels")
        if any(not label.strip() for label in self.labels):
            raise ValueError("Labels must be nonempty")
        if self.workers > self.analysis.limits.ml_workers:
            raise ValueError("ML workers exceed the configured analysis resource limit")
        return self


class RecordingEntry(StrictModel):
    recording_id: str
    tracking_path: str
    metadata_path: str
    annotations_path: str | None = None
    subject_id: str | None = None


class CollectionManifest(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    recordings: list[RecordingEntry] = Field(min_length=1, max_length=100)
    annotation_source_type: Literal["human", "synthetic", "heuristic", "unspecified"] = (
        "unspecified"
    )
    description: str = ""
    label_vocabulary: list[str] | None = None

    @model_validator(mode="after")
    def identifiers(self):
        ids = [r.recording_id for r in self.recordings]
        if len(set(ids)) != len(ids) or any(not r.strip() for r in ids):
            raise ValueError("Collection recording IDs must be unique and nonempty")
        return self


@dataclass
class FeatureCollection:
    features: pd.DataFrame
    excluded: pd.DataFrame
    schema: dict[str, Any]
    config: dict[str, Any]
    input_hashes: dict[str, str]
    recordings: list[dict[str, Any]]
    annotation_sources: list[str]


def load_ml_config(config_path: str | Path | None = None) -> MLConfig:
    """Use documented defaults when no YAML was selected."""
    content = (
        files("abil").joinpath("defaults", "ml.yaml").read_text("utf-8")
        if config_path is None
        else Path(config_path).read_text("utf-8")
    )
    try:
        value = yaml.safe_load(content) or {}
    except yaml.YAMLError as exc:
        raise InputValidationError(f"Invalid ML YAML: {exc}") from exc
    return MLConfig.model_validate(value)


def _json_clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_clean(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def _write_json(path: Path, value: Any) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(_json_clean(value), indent=2, allow_nan=False), "utf-8")
    temp.replace(path)


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_file(base: Path, name: str, managed_root: Path | None) -> Path:
    path = (base / name).resolve()
    if managed_root is not None and not path.is_relative_to(managed_root.resolve()):
        raise InputValidationError("Uploaded collection paths must remain inside this session")
    if not path.is_file():
        raise InputValidationError(f"Collection constituent is missing: {Path(name).name}")
    return path


def _safe_uploaded_name(name: str) -> str:
    normalized = name.replace("\\", "/")
    p = PurePosixPath(normalized)
    if not normalized or p.is_absolute() or ":" in normalized or ".." in p.parts:
        raise InputValidationError("Uploaded collection names must be safe relative paths")
    return str(p)


def stage_uploaded_collection(
    manifest_bytes: bytes, constituents: Mapping[str, bytes], workspace: str | Path
) -> Path:
    """Save a complete upload using generated internal names, never manifest paths.

    Only supplied bytes are read. The generated directory belongs to this call;
    failures remove it without touching any other browser session's resources.
    """
    if len(manifest_bytes) > 1024**2:
        raise InputValidationError("Collection manifest exceeds 1 MiB")
    manifest = CollectionManifest.model_validate_json(manifest_bytes)
    root = Path(workspace).resolve()
    root.mkdir(parents=True, exist_ok=True)
    owned = root / f"collection-{uuid.uuid4().hex}"
    owned.mkdir()
    try:
        provided = {_safe_uploaded_name(k): v for k, v in constituents.items()}
        if len(provided) != len(constituents):
            raise InputValidationError("Duplicate normalized uploaded filenames")
        saved: dict[str, str] = {}
        payload = manifest.model_dump()
        for entry in payload["recordings"]:
            for key in ("tracking_path", "metadata_path", "annotations_path"):
                if entry[key] is None:
                    continue
                name = _safe_uploaded_name(entry[key])
                if name not in provided:
                    raise InputValidationError(f"Upload all constituent files: missing {name}")
                data = provided[name]
                if len(data) > 100 * 1024**2:
                    raise InputValidationError("Collection constituent exceeds 100 MiB")
                if name not in saved:
                    suffix = ".json" if key == "metadata_path" else ".csv"
                    saved[name] = f"{uuid.uuid4().hex}{suffix}"
                    (owned / saved[name]).write_bytes(data)
                entry[key] = saved[name]
        path = owned / "collection.json"
        _write_json(path, payload)
        return path
    except Exception:
        shutil.rmtree(owned)
        raise


def validate_annotations(
    annotations: pd.DataFrame,
    *,
    recording_id: str,
    animal_id: str,
    start_s: float,
    end_s: float,
    vocabulary: list[str],
    subject_id: str | None = None,
) -> pd.DataFrame:
    """Validate and union same-label overlaps without double-counting duration."""
    missing = set(ANNOTATION_COLUMNS) - set(annotations)
    if missing:
        raise InputValidationError(f"Annotations missing columns: {sorted(missing)}")
    a = annotations.copy()
    if a.empty:
        return a
    for column, expected in [("recording_id", recording_id), ("animal_id", animal_id)]:
        if a[column].isna().any() or not a[column].astype(str).eq(expected).all():
            raise InputValidationError(f"Annotations contain an unexpected {column}")
    if a.label.isna().any() or not a.label.isin(vocabulary).all():
        raise InputValidationError("Annotation label is outside the declared vocabulary")
    for col in ("start_s", "end_s"):
        a[col] = pd.to_numeric(a[col], errors="coerce")
        if not np.isfinite(a[col]).all():
            raise InputValidationError(f"Annotation {col} must be finite")
    if (a.start_s < start_s - 1e-9).any() or (a.end_s > end_s + 1e-9).any():
        raise InputValidationError("Annotation lies outside the observed recording span")
    if (a.start_s >= a.end_s).any():
        raise InputValidationError("Annotation intervals must have start_s < end_s")
    if "subject_id" in a and subject_id is not None:
        known = a.subject_id.dropna().astype(str)
        if not known.eq(subject_id).all():
            raise InputValidationError("Annotation subject_id conflicts with collection")
    merged: list[dict[str, Any]] = []
    for row in a.sort_values(["start_s", "end_s"]).to_dict("records"):
        if merged and row["start_s"] < merged[-1]["end_s"]:
            if row["label"] != merged[-1]["label"]:
                raise InputValidationError("Contradictory overlapping annotations")
            merged[-1]["end_s"] = max(merged[-1]["end_s"], row["end_s"])
        else:
            merged.append(row)
    return pd.DataFrame(merged)


def feature_schema(units: dict[str, str]) -> dict[str, Any]:
    length, speed = units["distance"], units["speed"]
    acceleration = units.get("acceleration", f"{length}/s²")
    unit_map = dict.fromkeys(FEATURE_NAMES, "fraction")
    for name in ("mean_speed", "speed_std", "max_speed"):
        unit_map[name] = speed
    for name in ("mean_abs_acceleration", "max_abs_acceleration"):
        unit_map[name] = acceleration
    for name in ("mean_abs_angular_velocity", "max_abs_angular_velocity"):
        unit_map[name] = "rad/s"
    for name in ("observed_path_length", "segment_displacement"):
        unit_map[name] = length
    descriptions = {
        "mean_speed": "Clipped-duration weighted mean on directly observed usable intervals",
        "speed_std": "Clipped-duration weighted population speed standard deviation",
        "max_speed": "Maximum directly observed interval speed intersecting the window",
        "mean_abs_acceleration": "Weighted mean absolute tangential acceleration where defined",
        "max_abs_acceleration": "Maximum absolute tangential acceleration where defined",
        "mean_abs_angular_velocity": "Weighted mean angular velocity magnitude where defined",
        "max_abs_angular_velocity": "Maximum angular velocity magnitude where defined",
        "observed_path_length": "Interval displacement prorated by clipped overlap duration",
        "segment_displacement": "Sum of chord displacements of separate observed continuous pieces",
        "segment_straightness": "Sum of piece chord lengths divided by observed path, unavailable at zero path",
        "observed_coverage": "Directly observed usable duration / full window duration",
        "processed_coverage": "Processed usable duration / full window duration",
        "interpolated_fraction": "Usable duration involving interpolation / full window duration",
    }
    return {
        "schema_version": "1.0",
        "feature_names": list(FEATURE_NAMES),
        "units": unit_map,
        "descriptions": descriptions,
        "interval_approximation": "Constant speed and linear displacement within each interval",
        "missing_values": "Unavailable derivatives and straightness remain missing until training-fold imputation",
    }


def _weighted(values: np.ndarray, weights: np.ndarray) -> float:
    valid = np.isfinite(values) & (weights > 0)
    return float(np.average(values[valid], weights=weights[valid])) if valid.any() else np.nan


def extract_windows(
    result: AnalysisResult,
    annotations: pd.DataFrame,
    config: MLConfig,
    *,
    subject_id: str | None = None,
    require_labels: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clip each interval to nonoverlapping time windows; never bridge gaps."""
    s, iv = result.samples, result.intervals
    rid, animal = str(s.recording_id.iloc[0]), str(s.animal_id.iloc[0])
    # Importers have already subtracted metadata.time_origin_s. Window origin is
    # zero in the normalized timeline; subtracting/adding that offset again is wrong.
    origin = 0.0
    first, last = float(s.time_s.iloc[0]), float(s.time_s.iloc[-1])
    width = config.windows.duration_s
    begin = origin + math.ceil((first - origin) / width - 1e-10) * width
    starts = np.arange(begin, last - width + 1e-9, width)
    accepted: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    by_frame = s.set_index("frame")
    scale = result.config.get("calibration", {}).get("cm_per_px") or 1.0
    for start in starts:
        end = start + width
        overlap = np.maximum(
            0,
            np.minimum(iv.end_time_s.to_numpy(), end)
            - np.maximum(iv.start_time_s.to_numpy(), start),
        )
        valid = iv.valid.to_numpy(dtype=bool)
        observed = iv.observed_valid.to_numpy(dtype=bool)
        weights = overlap * observed
        observed_coverage = float(weights.sum() / width)
        processed_coverage = float((overlap * valid).sum() / width)
        interpolated_fraction = float((overlap * valid * iv.interpolated.to_numpy()).sum() / width)
        label_durations = dict.fromkeys(config.labels, 0.0)
        for row in annotations.itertuples():
            label_durations[row.label] += max(0, min(end, row.end_s) - max(start, row.start_s))
        annotated = sum(label_durations.values())
        label = max(label_durations, key=label_durations.get) if annotated else None
        dominance = label_durations[label] / annotated if annotated else 0.0
        audit = {
            "recording_id": rid,
            "animal_id": animal,
            "subject_id": subject_id,
            "start_s": float(start),
            "end_s": float(end),
            "label": label,
            "annotation_coverage": annotated / width,
            "label_dominance": dominance,
            "observed_coverage": observed_coverage,
            "processed_coverage": processed_coverage,
            "interpolated_fraction": interpolated_fraction,
        }
        reasons = []
        if weights.sum() <= 0:
            reasons.append("no_directly_observed_support")
        if observed_coverage + 1e-10 < config.windows.minimum_observed_coverage:
            reasons.append("insufficient_directly_observed_support")
        if require_labels:
            if annotated / width + 1e-10 < config.windows.minimum_annotation_coverage:
                reasons.append("insufficient_annotation_coverage")
            if dominance + 1e-10 < config.windows.minimum_label_dominance:
                reasons.append("insufficient_label_dominance")
            if not annotated:
                reasons.append("unlabeled")
        if reasons:
            excluded.append({**audit, "reason": ";".join(reasons)})
            continue
        speed = iv.speed.to_numpy(dtype=float)
        mean = _weighted(speed, weights)
        path = float(
            np.nansum(
                iv.distance.to_numpy(dtype=float)
                * np.divide(
                    weights, iv.dt_s.to_numpy(), out=np.zeros(len(iv)), where=iv.dt_s.to_numpy() > 0
                )
            )
        )
        displacement, piece = 0.0, np.zeros(2)
        previous_idx, previous_segment = -2, None
        for idx in np.flatnonzero(weights > 0):
            row = iv.iloc[idx]
            if idx != previous_idx + 1 or row.segment_id != previous_segment:
                displacement += float(np.linalg.norm(piece))
                piece = np.zeros(2)
            p0 = by_frame.loc[row.start_frame, ["x_px", "y_px"]].to_numpy(dtype=float)
            p1 = by_frame.loc[row.end_frame, ["x_px", "y_px"]].to_numpy(dtype=float)
            piece += (p1 - p0) * scale * (weights[idx] / row.dt_s)
            previous_idx, previous_segment = idx, row.segment_id
        displacement += float(np.linalg.norm(piece))
        values = {
            **audit,
            "mean_speed": mean,
            "speed_std": math.sqrt(_weighted((speed - mean) ** 2, weights)),
            "max_speed": float(np.max(speed[weights > 0])) if (weights > 0).any() else np.nan,
            "observed_path_length": path,
            "segment_displacement": displacement,
            "segment_straightness": displacement / path if path > 0 else np.nan,
        }
        for source, suffix in [
            ("acceleration", "acceleration"),
            ("angular_velocity", "angular_velocity"),
        ]:
            magnitude = np.abs(iv[source].to_numpy(dtype=float))
            eligible = (weights > 0) & np.isfinite(magnitude)
            values[f"mean_abs_{suffix}"] = _weighted(magnitude, weights)
            values[f"max_abs_{suffix}"] = (
                float(magnitude[eligible].max()) if eligible.any() else np.nan
            )
        accepted.append(values)
    if last > begin + len(starts) * width + 1e-9:
        excluded.append(
            {
                "recording_id": rid,
                "animal_id": animal,
                "subject_id": subject_id,
                "start_s": float(begin + len(starts) * width),
                "end_s": last,
                "reason": "incomplete_final_window",
            }
        )
    audit_names = [
        "recording_id",
        "animal_id",
        "subject_id",
        "start_s",
        "end_s",
        "label",
        "annotation_coverage",
        "label_dominance",
    ]
    return pd.DataFrame(accepted, columns=audit_names + FEATURE_NAMES), pd.DataFrame(
        excluded,
        columns=audit_names
        + ["observed_coverage", "processed_coverage", "interpolated_fraction", "reason"],
    )


def extract_collection(
    collection: str | Path,
    config_path: str | Path | None = None,
    output: str | Path | None = None,
    require_labels: bool = True,
    managed_root: str | Path | None = None,
) -> FeatureCollection:
    """Read an explicitly selected collection and run each recording independently."""
    from abil.io.canonical import read_tracking
    from abil.pipeline import run_analysis

    config = load_ml_config(config_path)
    path = Path(collection).resolve()
    root = Path(managed_root).resolve() if managed_root is not None else None
    if root is not None and not path.is_relative_to(root):
        raise InputValidationError("Collection manifest is outside this session")
    if path.stat().st_size > 1024**2:
        raise InputValidationError("Collection manifest exceeds 1 MiB")
    manifest = CollectionManifest.model_validate_json(path.read_bytes())
    if manifest.label_vocabulary is not None and manifest.label_vocabulary != config.labels:
        raise InputValidationError("Collection vocabulary differs from ML configuration")
    frames, exclusions, recordings, schema = [], [], [], None
    hashes = {"collection": _hash(path)}
    for entry in manifest.recordings:
        tracking = _resolve_file(path.parent, entry.tracking_path, root)
        metadata = _resolve_file(path.parent, entry.metadata_path, root)
        if (
            max(tracking.stat().st_size, metadata.stat().st_size)
            > config.analysis.limits.tracking_bytes
        ):
            raise InputValidationError("Collection constituent exceeds tracking upload limit")
        dataset = read_tracking(tracking, metadata=metadata)
        if set(dataset.samples.recording_id) != {entry.recording_id}:
            raise InputValidationError("Collection recording_id conflicts with tracking table")
        if (
            dataset.metadata.subject_id is not None
            and entry.subject_id != dataset.metadata.subject_id
        ):
            raise InputValidationError("Collection subject_id conflicts with recording metadata")
        analysis = config.analysis.model_copy(deep=True)
        analysis.selection.recording_id = entry.recording_id
        result = run_analysis(dataset, analysis)
        annotations = pd.DataFrame(columns=ANNOTATION_COLUMNS)
        if entry.annotations_path is not None:
            annotation_path = _resolve_file(path.parent, entry.annotations_path, root)
            if annotation_path.stat().st_size > config.analysis.limits.tracking_bytes:
                raise InputValidationError("Annotations exceed tracking upload limit")
            annotations = pd.read_csv(annotation_path)
            hashes[f"{entry.recording_id}/annotations"] = _hash(annotation_path)
        elif require_labels:
            raise InputValidationError("Training requires an annotations_path for every recording")
        annotations = validate_annotations(
            annotations,
            recording_id=entry.recording_id,
            animal_id=str(result.samples.animal_id.iloc[0]),
            start_s=float(result.samples.time_s.iloc[0]),
            end_s=float(result.samples.time_s.iloc[-1]),
            vocabulary=config.labels,
            subject_id=entry.subject_id,
        )
        features, excluded = extract_windows(
            result, annotations, config, subject_id=entry.subject_id, require_labels=require_labels
        )
        current_schema = feature_schema(result.units)
        if schema is not None and schema != current_schema:
            raise InputValidationError(
                "Collections must use one compatible feature schema and units"
            )
        schema = current_schema
        frames.append(features)
        exclusions.append(excluded)
        hashes[f"{entry.recording_id}/tracking"] = _hash(tracking)
        hashes[f"{entry.recording_id}/metadata"] = _hash(metadata)
        recordings.append(
            {
                "recording_id": entry.recording_id,
                "subject_id": entry.subject_id,
                "analysis_id": result.analysis_id,
                "resolved_config": result.config,
                "included_windows": len(features),
                "excluded_windows": len(excluded),
                "source_type": dataset.metadata.source_type,
            }
        )
    result_collection = FeatureCollection(
        features=pd.concat(frames, ignore_index=True),
        excluded=pd.concat(exclusions, ignore_index=True),
        schema=schema,
        config=config.model_dump(),
        input_hashes=hashes,
        recordings=recordings,
        annotation_sources=[manifest.annotation_source_type],
    )
    if output is not None:
        target = _new_output(output)
        _export_features(result_collection, target)
    return result_collection


def _new_output(output: str | Path) -> Path:
    target = Path(output)
    if target.exists() and any(target.iterdir()):
        raise InputValidationError("ML output directory must be new or empty")
    target.mkdir(parents=True, exist_ok=True)
    return target


def _safe_csv(frame: pd.DataFrame, path: Path) -> None:
    data = frame.copy()
    for column in data.select_dtypes(include=["object", "string"]):
        data[column] = data[column].map(
            lambda value: (
                "'" + value
                if isinstance(value, str) and value.startswith(("=", "+", "-", "@"))
                else value
            )
        )
    data.to_csv(path, index=False)


def _export_features(collection: FeatureCollection, target: Path) -> None:
    _safe_csv(collection.features, target / "features.csv")
    _safe_csv(collection.excluded, target / "excluded_windows.csv")
    _write_json(target / "feature_schema.json", collection.schema)
    _write_json(
        target / "feature_manifest.json",
        {
            "schema_version": "1.0",
            "config": collection.config,
            "input_hashes": collection.input_hashes,
            "recordings": collection.recordings,
            "annotation_sources": collection.annotation_sources,
            "warning": "Synthetic or heuristic labels are not human-validated behavioral truth",
        },
    )


def _ml_imports():
    try:
        import joblib
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.metrics import classification_report, confusion_matrix, f1_score
        from sklearn.model_selection import GroupKFold, GroupShuffleSplit
        from sklearn.pipeline import Pipeline
    except ImportError as exc:
        raise OptionalDependencyError(
            "Install the ML extra: python -m pip install '.[ml]'"
        ) from exc
    return (
        joblib,
        RandomForestClassifier,
        SimpleImputer,
        classification_report,
        confusion_matrix,
        f1_score,
        GroupKFold,
        GroupShuffleSplit,
        Pipeline,
    )


def _new_estimator(config: MLConfig):
    _, forest, imputer, _, _, _, _, _, pipeline = _ml_imports()
    return pipeline(
        [
            ("imputer", imputer(strategy="median", keep_empty_features=True)),
            (
                "classifier",
                forest(
                    n_estimators=config.trees,
                    max_depth=10,
                    min_samples_leaf=2,
                    random_state=config.seed,
                    n_jobs=config.workers,
                ),
            ),
        ]
    )


def evaluate_features(
    collection: FeatureCollection, config: MLConfig, group_by: str = "recording_id"
) -> dict[str, Any]:
    """Fit imputation independently in each grouped fold; never split frames."""
    _, _, _, report, confusion, f1, group_kfold, group_holdout, _ = _ml_imports()
    frame = collection.features
    if group_by not in ("recording_id", "subject_id"):
        raise InputValidationError("group_by must be recording_id or subject_id")
    if frame.empty or frame.label.isna().all():
        raise InputValidationError("No labeled windows satisfy the configured requirements")
    if frame[group_by].isna().any() or frame[group_by].astype(str).str.strip().eq("").any():
        raise InputValidationError(
            "Subject evaluation requires a globally stable subject_id for every recording"
        )
    groups = frame[group_by].astype(str).to_numpy()
    x, y = frame[FEATURE_NAMES], frame.label.astype(str).to_numpy()
    count = len(set(groups))
    common = {
        "group_by": group_by,
        "independent_groups": count,
        "class_vocabulary": config.labels,
        "generalization_question": "new recording"
        if group_by == "recording_id"
        else "new biological subject",
        "zero_support_policy": "Precision/recall/F1 are zero for undefined classes; macro includes the fixed vocabulary",
        "annotation_sources": collection.annotation_sources,
    }
    if count == 1:
        return {
            **common,
            "status": "unavailable",
            "reason": "One independent group: training demonstration only",
            "folds": [],
            "included_folds": 0,
            "excluded_folds": 0,
            "macro_f1_mean": None,
            "macro_f1_std": None,
            "confusion_matrix": None,
        }
    splits = (
        group_holdout(n_splits=1, test_size=0.5, random_state=config.seed).split(x, y, groups)
        if count == 2
        else group_kfold(n_splits=min(5, count)).split(x, y, groups)
    )
    folds, scores = [], []
    total = np.zeros((len(config.labels), len(config.labels)), dtype=int)
    for number, (train, test) in enumerate(splits, 1):
        train_labels, test_labels = set(y[train]), set(y[test])
        fold = {
            "fold": number,
            "train_groups": sorted(set(groups[train])),
            "test_groups": sorted(set(groups[test])),
            "train_support": {label: int(np.sum(y[train] == label)) for label in config.labels},
            "test_support": {label: int(np.sum(y[test] == label)) for label in config.labels},
            "absent_training_classes": sorted(set(config.labels) - train_labels),
            "absent_evaluation_classes": sorted(set(config.labels) - test_labels),
        }
        if len(train_labels) < 2 or not test_labels.issubset(train_labels):
            fold.update(
                status="excluded",
                reason="Training fold lacks classes needed for meaningful held-out classification",
            )
        else:
            model = _new_estimator(config)
            model.fit(x.iloc[train], y[train])
            predictions = model.predict(x.iloc[test])
            counts = confusion(y[test], predictions, labels=config.labels)
            score = f1(y[test], predictions, labels=config.labels, average="macro", zero_division=0)
            fold.update(
                status="included",
                macro_f1=float(score),
                confusion_matrix=counts.tolist(),
                per_class=report(
                    y[test],
                    predictions,
                    labels=config.labels,
                    target_names=config.labels,
                    output_dict=True,
                    zero_division=0,
                ),
            )
            total += counts
            scores.append(float(score))
        folds.append(fold)
    return {
        **common,
        "status": "exploratory_holdout" if count == 2 else "grouped_cross_validation",
        "folds": folds,
        "included_folds": len(scores),
        "excluded_folds": len(folds) - len(scores),
        "macro_f1_mean": float(np.mean(scores)) if scores else None,
        "macro_f1_std": float(np.std(scores)) if scores else None,
        "confusion_matrix": total.tolist() if scores else None,
        "aggregation_denominator": "included folds only; every fold equally weighted",
        "caution": "Group count and synthetic performance do not establish real-animal validity",
    }


def registry_path(registry: str | Path | None = None) -> Path:
    """Shared local UI/CLI registry; keep it under the selected project workspace."""
    return (Path(registry) if registry is not None else Path.cwd() / ".abil" / "models").resolve()


def _compatibility(config: dict[str, Any]) -> dict[str, Any]:
    result = json.loads(json.dumps(config))
    result["analysis"]["selection"]["recording_id"] = None
    result["analysis"]["smoothing"]["resolved_windows"] = []
    return {"analysis": result["analysis"], "windows": result["windows"]}


def train_collection(
    collection: str | Path,
    config_path: str | Path | None = None,
    group_by: str = "recording_id",
    output: str | Path = "outputs/ml-run",
    registry: str | Path | None = None,
    managed_root: str | Path | None = None,
) -> dict[str, Any]:
    """Extract, evaluate, fit, and register a local baseline with a model card."""
    joblib, *_ = _ml_imports()
    config = load_ml_config(config_path)
    features = extract_collection(collection, config_path, managed_root=managed_root)
    evaluation = evaluate_features(features, config, group_by)
    if features.features.label.nunique() < 2:
        raise InputValidationError("Training requires at least two represented annotation classes")
    target = _new_output(output)
    model = _new_estimator(config)
    model.fit(features.features[FEATURE_NAMES], features.features.label)
    model_id = uuid.uuid4().hex
    registry_root = registry_path(registry)
    registry_root.mkdir(parents=True, exist_ok=True)
    owned = registry_root / model_id
    owned.mkdir()
    try:
        model_path = owned / "model.joblib"
        joblib.dump(model, model_path)
        card = {
            "schema_version": "1.0",
            "model_id": model_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "abil_version": __version__,
            "purpose": "Small supervised baseline; research software demonstration",
            "feature_schema": features.schema,
            "config": features.config,
            "compatibility": _compatibility(features.config),
            "annotation_sources": features.annotation_sources,
            "class_vocabulary": config.labels,
            "seed": config.seed,
            "input_hashes": features.input_hashes,
            "recordings": features.recordings,
            "evaluation": evaluation,
            "model_sha256": _hash(model_path),
            "dependencies": {
                name: importlib.metadata.version(name)
                for name in ("scikit-learn", "joblib", "numpy", "pandas")
            },
            "limitations": [
                "Labels may be synthetic or heuristic, not human validation",
                "Serialized models are trusted executable artifacts",
                "Generalization depends on independent groups and valid annotations",
            ],
        }
        _write_json(owned / "model_card.json", card)
        _write_json(
            owned / "registration.json",
            {
                "schema_version": "1.0",
                "model_id": model_id,
                "model_sha256": card["model_sha256"],
                "card_sha256": _hash(owned / "model_card.json"),
            },
        )
        _export_features(features, target)
        _write_json(target / "model_card.json", card)
        _write_json(target / "evaluation.json", evaluation)
        _write_json(
            target / "registry_reference.json",
            {"model_id": model_id, "registry": str(registry_root)},
        )
        return card
    except Exception:
        shutil.rmtree(owned)
        raise


def load_registered_model(model_id: str, registry: str | Path | None = None):
    """Resolve generated registry IDs and checksums before deserializing trusted code."""
    if not re.fullmatch(r"[a-f0-9]{32}", model_id):
        raise InputValidationError(
            "Select an application-generated model ID, never a model upload or path"
        )
    root = registry_path(registry)
    run = root / model_id
    for name in ("registration.json", "model_card.json", "model.joblib"):
        candidate = run / name
        if not candidate.is_file() or not candidate.resolve().is_relative_to(root):
            raise InputValidationError("Model is not a registered artifact in this local registry")
    registration = json.loads((run / "registration.json").read_text("utf-8"))
    card = json.loads((run / "model_card.json").read_text("utf-8"))
    if registration.get("model_id") != model_id or card.get("model_id") != model_id:
        raise InputValidationError("Registry membership does not match the selected model")
    if _hash(run / "model.joblib") != registration.get("model_sha256") or (
        _hash(run / "model_card.json") != registration.get("card_sha256")
    ):
        raise InputValidationError("Registered model/card checksum mismatch")
    joblib, *_ = _ml_imports()
    for name, version in card["dependencies"].items():
        if importlib.metadata.version(name) != version:
            raise InputValidationError(
                f"Model dependency version mismatch for {name}; retrain locally"
            )
    return joblib.load(run / "model.joblib"), card


def predict_collection(
    model_id: str,
    collection: str | Path,
    config_path: str | Path | None = None,
    registry: str | Path | None = None,
    output: str | Path | None = None,
    managed_root: str | Path | None = None,
) -> pd.DataFrame:
    """Predict only after units, exact feature order, and preprocessing match."""
    model, card = load_registered_model(model_id, registry)
    features = extract_collection(
        collection, config_path, require_labels=False, managed_root=managed_root
    )
    if features.schema != card["feature_schema"]:
        raise InputValidationError(
            "Prediction feature order, definitions, or units differ from model schema"
        )
    if _compatibility(features.config) != card["compatibility"]:
        raise InputValidationError(
            "Prediction preprocessing/window configuration differs from the trained model"
        )
    names = list(model.feature_names_in_)
    if names != features.schema["feature_names"]:
        raise InputValidationError("Stored estimator feature order differs from its model card")
    if features.features.empty:
        raise InputValidationError("No prediction windows satisfy observed support requirements")
    predictions = features.features[
        ["recording_id", "animal_id", "subject_id", "start_s", "end_s"]
    ].copy()
    predictions["predicted_label"] = model.predict(features.features[FEATURE_NAMES])
    predictions["model_id"] = model_id
    if output is not None:
        target = _new_output(output)
        _safe_csv(predictions, target / "predictions.csv")
        _safe_csv(features.excluded, target / "excluded_windows.csv")
        _write_json(
            target / "prediction_manifest.json",
            {
                "model_id": model_id,
                "feature_schema": features.schema,
                "config": features.config,
                "input_hashes": features.input_hashes,
                "warning": "Predicted labels are model outputs, not validated behavioral truth",
            },
        )
    return predictions


def evaluate_registered_model(model_id: str, registry: str | Path | None = None) -> dict[str, Any]:
    """Retrieve verified saved grouped evaluation; this does not create a new test set."""
    _, card = load_registered_model(model_id, registry)
    return {
        "model_id": model_id,
        "evaluation": card["evaluation"],
        "annotation_sources": card["annotation_sources"],
        "evidence": "Saved grouped evaluation from training; no new independent evaluation",
    }


def generate_ml_demo(output: str | Path, seed: int = 42) -> Path:
    """Generate six independent simulated recordings and separate regime annotations.

    No state heuristic is used to obtain labels. Motion-regime labels are generator
    instructions stored separately from the noisy tracking inputs.
    """
    target = _new_output(output)
    entries = []
    for index in range(6):
        rng = np.random.default_rng(seed + index * 1009)
        rid, subject = f"sim_recording_{index}", f"sim_subject_{index}"
        folder = target / rid
        folder.mkdir()
        fps, duration = 20, 24
        time = np.arange(duration * fps + 1) / fps
        positions = np.empty((len(time), 2))
        positions[0] = [200 + rng.uniform(-20, 20), 200 + rng.uniform(-20, 20)]
        phase = rng.uniform(0, 2 * np.pi)
        for i in range(1, len(time)):
            regime = int((time[i - 1] + 1e-10) // 4) % 3
            speed = 0.0 if regime == 0 else (8 + index * 0.5)
            if regime == 2:
                phase += (0.6 + index * 0.03) / fps
            positions[i] = positions[i - 1] + speed / fps * np.array([np.cos(phase), np.sin(phase)])
        noise = rng.normal(0, 0.025, positions.shape)
        samples = pd.DataFrame(
            {
                "recording_id": rid,
                "animal_id": "animal_0",
                "keypoint": "center",
                "frame": np.arange(len(time)),
                "time_s": time,
                "x_px": positions[:, 0] + noise[:, 0],
                "y_px": positions[:, 1] + noise[:, 1],
                "confidence": rng.uniform(0.92, 1.0, len(time)),
            }
        )
        samples.to_csv(folder / "tracking.csv", index=False)
        truth = samples.copy()
        truth[["x_px", "y_px"]] = positions
        truth["confidence"] = np.nan
        truth.to_csv(folder / "ground_truth.csv", index=False)
        annotations = pd.DataFrame(
            [
                {
                    "recording_id": rid,
                    "animal_id": "animal_0",
                    "start_s": start,
                    "end_s": start + 4,
                    "label": ["rest", "movement", "turn"][j % 3],
                    "subject_id": subject,
                    "annotator_id": "synthetic_generator",
                }
                for j, start in enumerate(range(0, duration, 4))
            ]
        )
        annotations.to_csv(folder / "annotations.csv", index=False)
        metadata = RecordingMetadata(
            source_type="synthetic",
            title=f"SYNTHETIC ML DEMO {index}",
            recording_id=rid,
            subject_id=subject,
            fps=fps,
            timestamp_source="synthetic regular sample times",
            image_width=640,
            image_height=480,
            license="MIT (generated demonstration data)",
            extra={
                "seed": seed + index * 1009,
                "annotation_source_type": "synthetic",
                "warning": "Software demonstration on simulated data; no real-animal validation",
            },
        )
        _write_json(folder / "metadata.json", metadata.model_dump())
        entries.append(
            {
                "recording_id": rid,
                "subject_id": subject,
                "tracking_path": f"{rid}/tracking.csv",
                "metadata_path": f"{rid}/metadata.json",
                "annotations_path": f"{rid}/annotations.csv",
            }
        )
    path = target / "collection.json"
    _write_json(
        path,
        {
            "schema_version": "1.0",
            "recordings": entries,
            "annotation_source_type": "synthetic",
            "label_vocabulary": ["rest", "movement", "turn"],
            "description": "SYNTHETIC software demonstration: independent seeds, generator regime labels",
        },
    )
    return path
