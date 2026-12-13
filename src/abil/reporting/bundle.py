"""Self-contained reports and integrity-checked, explicitly completed bundles."""

import hashlib
import html
import importlib.metadata
import os
import platform
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from plotly.offline import get_plotlyjs

from abil import __version__
from abil.errors import InputValidationError
from abil.reporting.serialization import json_text, spreadsheet_safe, write_json
from abil.schemas import AnalysisResult
from abil.visualization.figures import analysis_figures, quality_figures

REQUIRED_ARTIFACTS = (
    "report.html",
    "processed_samples.csv",
    "interval_metrics.csv",
    "behavior_bouts.csv",
    "summary.json",
    "config_resolved.json",
    "manifest.json",
)
METHODS = """Samples define half-open intervals [t[i], t[i+1]); no duration is added after the
final sample. A usable interval requires two valid endpoints in one continuous segment.
Processed usable support can include explicitly marked interpolation. Directly observed
support is reported separately. Path is the sum of sampled chords over usable support;
mean speed is path divided by usable duration. Median speed is duration-weighted.
Tangential acceleration and signed angular velocity use adjacent interval midpoints and
are aligned to the later interval. Image y is inverted for mathematical headings.
Zone dwell and distance attributed to starting zone use left-endpoint allocation.
Heuristic states are operational threshold rules, not behavioral diagnoses.
"""
LIMITATIONS = """Gaps hide travel and transitions. Interpolation reconstructs positions and smoothing
changes geometric path length. Finite sampling misses between-frame motion. Calibration
assumes a stationary top-down planar camera and uniform scale; it cannot correct perspective
or lens distortion. Native confidence is not a calibrated probability of correctness.
Heuristic states do not establish grooming, emotion, anxiety, or clinical conclusions.
This local research prototype does not run native pose-estimation inference.
"""


def _versions() -> dict[str, str]:
    versions = {
        "abil": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for package in (
        "numpy",
        "pandas",
        "scipy",
        "pydantic",
        "streamlit",
        "plotly",
        "PyYAML",
        "h5py",
        "opencv-python-headless",
        "scikit-learn",
        "joblib",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def _block(title: str, value: Any) -> str:
    return f"<section><h2>{html.escape(title)}</h2><pre>{html.escape(json_text(value))}</pre></section>"


def _figure_html(figure, identifier: str, caption: str) -> str:
    # A literal closing script tag in imported labels must never break the script element.
    data = figure.to_json().replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return (
        f'<figure><div id="{identifier}" class="chart"></div><figcaption>{html.escape(caption)}</figcaption></figure>'
        f'<script>const {identifier}={data};Plotly.newPlot("{identifier}",{identifier}.data,{identifier}.layout,{{responsive:true,displaylogo:false}});</script>'
    )


def render_report(result: AnalysisResult, *, timestamp: str | None = None, experiment=None) -> str:
    """Render one standalone HTML document with exactly one embedded Plotly bundle."""
    timestamp = timestamp or datetime.now(timezone.utc).isoformat()
    synthetic = result.metadata.get("source_type") == "synthetic"
    banner = (
        "SYNTHETIC DEMO — simulated observations, not a real-animal study"
        if synthetic
        else result.metadata.get("source_type", "unspecified").upper() + " DATA"
    )
    title = html.escape(str(result.metadata.get("title", "Tracking analysis")))
    figures = {**analysis_figures(result), **quality_figures(result)}
    captions = "SYNTHETIC DEMO. " if synthetic else ""
    chart_html = "".join(
        _figure_html(
            fig,
            f"figure_{index}",
            captions
            + name.replace("_", " ")
            + ". Metrics use full data; long displays are decimated while preserving gaps.",
        )
        for index, (name, fig) in enumerate(figures.items())
    )
    sections = "".join(
        [
            _block(
                "Numerical summary and units",
                {
                    "metrics": result.summary,
                    "units": result.units,
                    "unavailable_reason": "Unavailable values are null: insufficient usable support or undefined quantity.",
                },
            ),
            _block("Tracking quality (flags can overlap)", result.quality),
            _block("Spatial summaries", result.spatial),
            _block("Heuristic states", result.states),
            _block("Data provenance", {"metadata": result.metadata, "inputs": result.provenance}),
            _block("Resolved configuration", result.config),
            _block("Warnings", result.warnings),
        ]
    )
    if experiment is not None:
        sections += _block("Sensitivity study", experiment.summary)
        sections += (
            "<section><h2>Sensitivity configurations</h2>"
            + experiment.table.to_html(index=False, escape=True)
            + "</section>"
        )
    sections += _block(
        "Environment and export",
        {"analysis_id": result.analysis_id, "exported_at_utc": timestamp, "versions": _versions()},
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>ABIL — {title}</title>
<style>body{{font:16px/1.55 system-ui,sans-serif;color:#172b39;background:#f5f8fa;margin:0}}main{{max-width:1160px;margin:auto;padding:32px}}h1{{line-height:1.15}}h2{{font-size:1.25rem}}.banner{{background:#dff2ec;padding:12px;border-left:5px solid #008573}}section,figure{{background:white;padding:20px;margin:20px 0;border:1px solid #dce5e9;border-radius:8px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:.85rem}}table{{display:block;overflow:auto;border-collapse:collapse;font-size:.8rem}}th,td{{padding:6px;border:1px solid #dce5e9}}figcaption{{color:#536775;font-size:.85rem}}.chart{{width:100%}}code{{overflow-wrap:anywhere}}</style>
<script>{get_plotlyjs()}</script></head><body><main>
<p>Animal Behavior Intelligence Lab</p><h1>{title}</h1>
<p>Reproducible movement analysis from animal pose predictions.</p>
<p class="banner">{html.escape(banner)}</p><p>Analysis identity: <code>{html.escape(result.analysis_id)}</code></p>
<section><h2>Methods and interpretation</h2><p>{html.escape(captions + METHODS)}</p><p>Interpolation: {html.escape(json_text(result.config.get("interpolation", {})))}. Smoothing: {html.escape(json_text(result.config.get("smoothing", {})))}.</p></section>
{chart_html}{sections}<section><h2>Limitations</h2><p>{html.escape(LIMITATIONS)}</p></section>
</main></body></html>"""


def _checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_result(
    result: AnalysisResult, output: str | Path, experiment=None, overwrite: bool = False
) -> Path:
    """Write validated artifacts in a staging directory, then publish a completed run.

    Raw source uploads and private videos are deliberately excluded. Only ABIL-owned
    artifacts may be replaced, and only with an explicit overwrite request.
    """
    output = Path(output).absolute()
    if output.is_symlink() or any(p.is_symlink() for p in output.parents):
        raise InputValidationError("Export paths must not traverse symlinks")
    if output.exists() and any(output.iterdir()):
        if not overwrite:
            raise InputValidationError("Export directory is not empty; choose a new run directory")
        expected = set(REQUIRED_ARTIFACTS) | {
            "bundle.zip",
            "sensitivity_results.csv",
            "sensitivity_summary.json",
            "sensitivity_configs.json",
        }
        if not (output / "manifest.json").is_file() or any(
            p.name not in expected or not p.is_file() for p in output.iterdir()
        ):
            raise InputValidationError(
                "Overwrite is restricted to completed ABIL export directories"
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".abil-export-", dir=output.parent))
    timestamp = datetime.now(timezone.utc).isoformat()
    try:
        for filename, table in [
            ("processed_samples.csv", result.samples),
            ("interval_metrics.csv", result.intervals),
            ("behavior_bouts.csv", result.bouts),
        ]:
            spreadsheet_safe(table).to_csv(staging / filename, index=False)
        summary = {
            **result.summary,
            "units": result.units,
            "quality": result.quality,
            "spatial": result.spatial,
            "states": result.states,
            "warnings": result.warnings,
            "analysis_id": result.analysis_id,
            "source_type": result.metadata.get("source_type", "unspecified"),
            "availability": {
                key: "unavailable: insufficient support or undefined quantity"
                for key, value in result.summary.items()
                if value is None
            },
        }
        write_json(staging / "summary.json", summary)
        write_json(staging / "config_resolved.json", result.config)
        (staging / "report.html").write_text(
            render_report(result, timestamp=timestamp, experiment=experiment), encoding="utf-8"
        )
        if experiment is not None:
            spreadsheet_safe(experiment.table).to_csv(
                staging / "sensitivity_results.csv", index=False
            )
            write_json(staging / "sensitivity_summary.json", experiment.summary)
            write_json(staging / "sensitivity_configs.json", experiment.configs)
        artifacts = {
            p.name: {"sha256": _checksum(p), "bytes": p.stat().st_size}
            for p in sorted(staging.iterdir())
        }
        manifest = {
            "application": "Animal Behavior Intelligence Lab",
            "schema_version": "1.0",
            "complete": True,
            "analysis_id": result.analysis_id,
            "exported_at_utc": timestamp,
            "metadata": result.metadata,
            "inputs": result.provenance,
            "config": result.config,
            "units": result.units,
            "versions": _versions(),
            "artifacts": artifacts,
            "code_revision": result.provenance.get("code_revision"),
            "code_revision_note": "Available only when explicitly recorded for this project checkout",
            "checksum_scope": "All listed artifacts; manifest and containing ZIP excluded to avoid recursion",
            "raw_uploads_included": False,
            "raw_videos_included": False,
            "csv_text_policy": "Formula-like text prefixed with apostrophe; numeric columns unchanged",
        }
        write_json(staging / "manifest.json", manifest)
        if any(
            not (staging / f).is_file() or (staging / f).stat().st_size == 0
            for f in REQUIRED_ARTIFACTS
        ):
            raise RuntimeError("An export artifact is absent or empty")
        with zipfile.ZipFile(
            staging / "bundle.zip", "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            for path in sorted(staging.iterdir()):
                if path.name != "bundle.zip":
                    archive.write(path, arcname=path.name)
        with zipfile.ZipFile(staging / "bundle.zip") as archive:
            if archive.testzip() is not None:
                raise RuntimeError("Export ZIP failed integrity verification")
        if output.exists():
            # Only known owned file names can reach this branch; no recursive deletion.
            for path in sorted(staging.iterdir(), key=lambda p: p.name == "manifest.json"):
                os.replace(path, output / path.name)
        else:
            os.replace(staging, output)
        return output
    finally:
        if staging.exists():
            shutil.rmtree(staging)
