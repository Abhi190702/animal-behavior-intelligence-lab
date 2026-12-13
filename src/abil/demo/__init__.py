"""Seeded observations and separately retained synthetic truth; no inference."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from abil.config import load_config
from abil.errors import InputValidationError
from abil.schemas import RecordingMetadata, TrackingDataset


def make_demo(seed: int = 42) -> tuple[TrackingDataset, TrackingDataset]:
    """Create 1800 samples/landmark in a 640×480 arena with continuous rests/turns."""
    rng = np.random.default_rng(seed)
    t = np.arange(1800) / 30
    # Smooth quintic easing prevents jumps at rest/movement boundaries.
    control_times = np.array([0, 8, 12, 22, 26, 39, 43, 52, 60], float)
    control_phase = np.array([0, 1.1, 1.1, 3.5, 3.5, 6.3, 6.3, 8.3, 10.2])
    phase = np.empty_like(t)
    for left in range(len(control_times) - 1):
        mask = (t >= control_times[left]) & (t < control_times[left + 1])
        u = (t[mask] - control_times[left]) / (control_times[left + 1] - control_times[left])
        ease = 6 * u**5 - 15 * u**4 + 10 * u**3
        phase[mask] = control_phase[left] + ease * (control_phase[left + 1] - control_phase[left])
    center = np.column_stack((320 + 220 * np.cos(phase), 240 + 155 * np.sin(phase)))
    tangent = np.column_stack((-220 * np.sin(phase), 155 * np.cos(phase)))
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    tables = []
    for point, offset in (("center", 0), ("nose", 15), ("tail_base", -18)):
        positions = center + offset * tangent
        tables.append(
            pd.DataFrame(
                {
                    "recording_id": "demo_42" if seed == 42 else f"demo_{seed}",
                    "animal_id": "synthetic_animal_0",
                    "keypoint": point,
                    "frame": np.arange(1800),
                    "time_s": t,
                    "x_px": positions[:, 0],
                    "y_px": positions[:, 1],
                    "confidence": np.nan,
                }
            )
        )
    truth = pd.concat(tables, ignore_index=True)
    observations = truth.copy(deep=True)
    observations[["x_px", "y_px"]] += rng.normal(0, 0.65, (len(truth), 2))
    observations["confidence"] = rng.uniform(0.92, 0.995, len(truth))
    short = observations.frame.between(300, 302)
    long = observations.frame.between(900, 944)
    low = observations.frame.between(600, 605)
    observations.loc[short | long, ["x_px", "y_px", "confidence"]] = np.nan
    observations.loc[low, "confidence"] = 0.3
    spike = (observations.frame == 1200) & (observations.keypoint == "center")
    observations.loc[spike, ["x_px", "y_px"]] += [250, -230]
    metadata = RecordingMetadata(
        source_type="synthetic",
        title=f"SYNTHETIC DEMO · seed {seed}",
        recording_id=f"demo_{seed}",
        image_width=640,
        image_height=480,
        fps=30,
        timestamp_source="generator frame / 30",
        license="MIT (project-generated synthetic data)",
        citation="ABIL deterministic geometric simulator",
        extra={
            "seed": seed,
            "nominal_playback_s": 60,
            "observation_span_s": float(t[-1]),
            "arena_bounds": [0, 640, 0, 480],
            "landmarks": {
                "center": "trajectory analysis point",
                "nose": "15 px tangent offset",
                "tail_base": "-18 px tangent offset",
            },
            "corruption_events": [
                {"kind": "short_dropout", "frames": [300, 302]},
                {"kind": "long_dropout", "frames": [900, 944]},
                {"kind": "low_score", "frames": [600, 605]},
                {"kind": "isolated_spike", "frame": 1200, "keypoint": "center"},
            ],
            "noise_sd_px": 0.65,
            "truth_role": "separate evaluation only, never substituted for observations",
        },
    )
    return (
        TrackingDataset(
            observations, metadata, {"generator_seed": seed, "role": "corrupted observations"}
        ),
        TrackingDataset(
            truth,
            metadata.model_copy(deep=True),
            {"generator_seed": seed, "role": "clean ground truth"},
        ),
    )


def generate_demo(output: str | Path, seed: int = 42) -> Path:
    """Write a new explicit synthetic fixture directory, refusing existing files."""
    import yaml

    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise InputValidationError("Demo output must be a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    dataset, truth = make_demo(seed)
    dataset.samples.to_csv(output / "tracking.csv", index=False)
    truth.samples.to_csv(output / "ground_truth.csv", index=False)
    (output / "metadata.json").write_text(
        dataset.metadata.model_dump_json(indent=2), encoding="utf-8"
    )
    (output / "corruption_events.json").write_text(
        json.dumps(dataset.metadata.extra["corruption_events"], indent=2), encoding="utf-8"
    )
    (output / "demo.yaml").write_text(
        yaml.safe_dump(load_config(preset="demo").model_dump(), sort_keys=False), encoding="utf-8"
    )
    return output
