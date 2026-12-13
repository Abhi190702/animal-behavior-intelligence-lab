"""Execute the prespecified synthetic benchmark with verified resume checkpoints."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from abil.config import load_config
from abil.demo import generate_demo, make_demo
from abil.experiments import run_sensitivity

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["confidence_threshold", "interpolation_gap_s", "median_window_s"]
METRICS = [
    "coordinate_rmse_px",
    "path_bias_percent",
    "coverage_fraction",
    "observed_usable_time_s",
    "usable_time_s",
    "shared_bias_percent",
    "shared_intersection_time_s",
    "unknown_time_s",
]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bootstrap_mean(values, seed=20261213, resamples=2000):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("All prespecified replicate values must be finite")
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(resamples, len(values)))].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "n": len(values),
        "mean": float(values.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def aggregate(table):
    rows = []
    for key, group in table.groupby(KEYS, dropna=False, sort=True):
        if group.seed.duplicated().any():
            raise ValueError("Duplicate seed within setting")
        for metric in METRICS:
            rows.append(
                dict(zip(KEYS, key))
                | {"metric": metric}
                | bootstrap_mean(group.sort_values("seed")[metric])
            )
    return pd.DataFrame(rows)


def replicate(task):
    output, seed = task
    checkpoint = output / "replicates" / f"seed-{seed}.json"
    csv = output / "replicates" / f"seed-{seed}.csv"
    folder = output / "dataset" / f"seed-{seed}"
    if checkpoint.exists():
        entry = json.loads(checkpoint.read_text())
        for name, digest in entry["files"].items():
            if sha256(output / name) != digest:
                raise ValueError(f"Checkpoint checksum mismatch: {name}")
        table = pd.read_csv(csv)
    else:
        if not folder.exists():
            generate_demo(folder, seed)
        observations, truth = make_demo(seed)
        experiment = run_sensitivity(observations, load_config(preset="demo"), truth)
        table = experiment.table.copy()
        table.insert(0, "seed", seed)
        table["shared_bias_percent"] = 100 * (
            table.shared_intersection_path / table.shared_intersection_truth_path - 1
        )
        table.to_csv(csv, index=False)
        paths = [csv, *sorted(folder.iterdir())]
        entry = {
            "seed": seed,
            "observations": len(observations.samples),
            "truth_rows": len(truth.samples),
            "configurations": len(table),
            "files": {p.relative_to(output).as_posix(): sha256(p) for p in paths},
        }
        checkpoint.write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
    if len(table) != 18 or set(table.seed) != {seed}:
        raise ValueError("Incomplete replicate")
    return table


def run(output, count, workers=4):
    output.mkdir(parents=True, exist_ok=True)
    data = output / "dataset"
    results = output / "replicates"
    results.mkdir(exist_ok=True)
    sources = [
        ROOT / "research/PROTOCOL.md",
        *sorted((ROOT / "src/abil").rglob("*.py")),
        ROOT / "src/abil/defaults/demo.yaml",
        Path(__file__),
    ]
    protocol = {
        "version": 1,
        "seeds": list(range(10000, 10000 + count)),
        "thresholds": [0.5, 0.8, 0.95],
        "gaps": [None, 0.2],
        "windows": [0, 0.1, 0.3],
        "source_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in sources},
    }
    protocol_path = output / "execution_protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("Resume protocol/source mismatch: use a new output directory")
    else:
        protocol_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    started = time.monotonic()
    tables = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, table in enumerate(pool.map(replicate, [(output, s) for s in protocol["seeds"]])):
            tables.append(table)
            print(
                f"Completed {i + 1}/{count}; elapsed {time.monotonic() - started:.1f}s",
                flush=True,
            )
    combined = pd.concat(tables, ignore_index=True)
    combined.to_csv(output / "all_results.csv", index=False)
    aggregate(combined).to_csv(output / "aggregate_results.csv", index=False)
    subset = combined[(combined.confidence_threshold == 0.8) & combined.interpolation_gap_s.isna()]
    paired = {}
    for metric in ["coordinate_rmse_px", "path_bias_percent", "shared_bias_percent"]:
        pivot = subset.pivot(index="seed", columns="median_window_s", values=metric)
        paired[metric] = bootstrap_mean(pivot[0.1] - pivot[0.0])
    archive = output / "synthetic-dataset.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(data.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(data).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError("Dataset archive integrity failure")
    summary = {
        "status": "complete",
        "synthetic_only": True,
        "replicates": count,
        "observation_rows": count * 5400,
        "truth_rows": count * 5400,
        "center_samples": count * 1800,
        "configurations_executed": len(combined),
        "nominal_minutes": count,
        "observed_span_s_per_recording": 1799 / 30,
        "paired_median_0_1_minus_none": paired,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {
            p: importlib.metadata.version(p)
            for p in ["numpy", "pandas", "scipy", "pydantic", "animal-behavior-intelligence-lab"]
        },
        "dataset_zip_sha256": sha256(archive),
        "dataset_zip_bytes": archive.stat().st_size,
        "elapsed_this_invocation_s": time.monotonic() - started,
        "workers": workers,
    }
    (output / "study_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=100)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    if not 2 <= args.replicates <= 100:
        parser.error("replicates must be between 2 and 100; full protocol requires 100")
    run(args.output, args.replicates, args.workers)
