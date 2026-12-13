"""Typed scientific settings. Bundled defaults and examples use this schema."""

from importlib.resources import files
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from abil.errors import InputValidationError


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Selection(StrictModel):
    recording_id: str | None = None
    animal_id: str | None = None
    keypoint: str | None = None


class Timing(StrictModel):
    expected_frame_step: int = Field(default=1, ge=1)
    max_interval_s: float | None = Field(default=None, gt=0)
    insert_missing_rows: bool = True


class Confidence(StrictModel):
    threshold: float | None = None
    missing_policy: Literal["allow", "reject"] = "allow"


class Outliers(StrictModel):
    max_speed: float | None = Field(default=None, gt=0)
    unit: Literal["px/s", "cm/s"] = "px/s"


class Interpolation(StrictModel):
    enabled: bool = False
    max_gap_s: float = Field(default=0.2, gt=0)
    include_outliers: bool = False


class Smoothing(StrictModel):
    method: Literal["none", "median", "savgol"] = "none"
    window_s: float = Field(default=0.1, gt=0)
    polynomial_order: int = Field(default=2, ge=0)
    regularity_tolerance: float = Field(default=0.01, ge=0, lt=1)
    resolved_windows: list[int] = Field(default_factory=list)


class Calibration(StrictModel):
    cm_per_px: float | None = Field(default=None, gt=0)
    known_length_cm: float | None = Field(default=None, gt=0)
    measured_length_px: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def check_lengths(self):
        if (self.known_length_cm is None) != (self.measured_length_px is None):
            raise ValueError("Supply both calibration lengths")
        if self.known_length_cm is not None:
            ratio = self.known_length_cm / self.measured_length_px
            if self.cm_per_px is not None and abs(self.cm_per_px - ratio) > 1e-12:
                raise ValueError("Calibration factor conflicts with measured lengths")
            self.cm_per_px = ratio
        return self


class Rectangle(StrictModel):
    name: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    @model_validator(mode="after")
    def ordered(self):
        if self.x_min >= self.x_max or self.y_min >= self.y_max:
            raise ValueError("Rectangle bounds must be ordered")
        return self


class Arena(StrictModel):
    bounds: tuple[float, float, float, float] | None = None
    center_width_fraction: float = Field(default=0.5, gt=0, lt=1)
    center_height_fraction: float = Field(default=0.5, gt=0, lt=1)
    custom_zones: list[Rectangle] = Field(default_factory=list)
    bins: int = Field(default=25, ge=2, le=100)

    @model_validator(mode="after")
    def geometry(self):
        if self.bounds:
            x0, x1, y0, y1 = self.bounds
            if x0 >= x1 or y0 >= y1:
                raise ValueError("Arena bounds must be ordered [xmin,xmax,ymin,ymax]")
        elif self.custom_zones:
            raise ValueError("Custom zones require an arena")
        names = [z.name for z in self.custom_zones]
        reserved = {"outside", "unknown", "unassigned_inside", "center", "periphery"}
        if len(set(names)) != len(names) or any(not n or n in reserved for n in names):
            raise ValueError("Custom zone names must be unique and not reserved")
        for i, a in enumerate(self.custom_zones):
            if not (x0 <= a.x_min < a.x_max <= x1 and y0 <= a.y_min < a.y_max <= y1):
                raise ValueError("Custom zones must be inside the arena")
            for b in self.custom_zones[i + 1 :]:
                if max(a.x_min, b.x_min) <= min(a.x_max, b.x_max) and max(a.y_min, b.y_min) <= min(
                    a.y_max, b.y_max
                ):
                    raise ValueError("Closed custom rectangles must not overlap or touch")
        return self


class Behavior(StrictModel):
    enter_immobility: float = Field(default=2.0, ge=0)
    exit_immobility: float = Field(default=3.0, ge=0)
    hysteresis: bool = True
    speed_unit: Literal["px/s", "cm/s"] = "px/s"
    turning_threshold_rad_s: float = Field(default=1.0, ge=0)
    heading_min_speed: float = Field(default=0.0, ge=0)
    minimum_bout_s: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def thresholds(self):
        if self.hysteresis and self.enter_immobility >= self.exit_immobility:
            raise ValueError("Enter immobility must be below exit immobility")
        return self


class Limits(StrictModel):
    tracking_bytes: int = Field(default=100 * 1024**2, gt=0)
    video_bytes: int = Field(default=500 * 1024**2, gt=0)
    max_rows: int = Field(default=2_000_000, gt=0)
    max_sensitivity_configs: int = Field(default=36, ge=1, le=36)
    preview_frames: int = Field(default=5000, ge=1)
    ml_workers: int = Field(default=1, ge=1, le=4)


class AnalysisConfig(StrictModel):
    selection: Selection = Field(default_factory=Selection)
    timing: Timing = Field(default_factory=Timing)
    confidence: Confidence = Field(default_factory=Confidence)
    outliers: Outliers = Field(default_factory=Outliers)
    interpolation: Interpolation = Field(default_factory=Interpolation)
    smoothing: Smoothing = Field(default_factory=Smoothing)
    calibration: Calibration = Field(default_factory=Calibration)
    arena: Arena = Field(default_factory=Arena)
    behavior: Behavior = Field(default_factory=Behavior)
    limits: Limits = Field(default_factory=Limits)

    @model_validator(mode="after")
    def units(self):
        unit = "cm/s" if self.calibration.cm_per_px is not None else "px/s"
        if self.behavior.speed_unit != unit:
            raise ValueError(f"Behavior thresholds must explicitly use {unit}")
        if self.outliers.max_speed is not None and self.outliers.unit != unit:
            raise ValueError(f"Outlier threshold must explicitly use {unit}")
        return self


def load_config(path: str | Path | None = None, *, preset: str = "default") -> AnalysisConfig:
    """Load safe YAML from a selected path or installed package resource."""
    text = (
        Path(path).read_text(encoding="utf-8")
        if path
        else (files("abil").joinpath("defaults", f"{preset}.yaml").read_text(encoding="utf-8"))
    )
    try:
        value = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise InputValidationError(f"Invalid analysis YAML: {exc}") from exc
    return AnalysisConfig.model_validate(value)
