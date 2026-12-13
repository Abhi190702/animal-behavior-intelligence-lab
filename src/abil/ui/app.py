"""The five-page local workflow, backed exclusively by the shared pipeline."""

import hashlib
import importlib.util
import json
import logging
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import streamlit as st
import yaml
from pydantic import ValidationError

from abil.config import AnalysisConfig, load_config
from abil.errors import InputValidationError, OptionalDependencyError
from abil.reporting import export_result
from abil.reporting.bundle import LIMITATIONS, METHODS
from abil.ui.services import (
    prepare_collection_upload,
    request_identity,
    reset_workspace,
    save_upload,
    session_workspace,
)
from abil.visualization import analysis_figures, quality_figures

LOG = logging.getLogger(__name__)
PAGES = ["Data", "Quality", "Analysis", "Experiments", "Export", "Methodology & help"]
EXPECTED_ERRORS = (
    InputValidationError,
    OptionalDependencyError,
    ValidationError,
    ValueError,
    OSError,
)


def _number(value, suffix: str = "") -> str:
    return "N/A" if value is None or not np.isfinite(value) else f"{value:,.3f}{suffix}"


def _error(exc: Exception):
    st.error(str(exc))


def _set_dataset(dataset, truth, config: AnalysisConfig, import_signature: str | None = None):
    st.session_state.dataset = dataset
    st.session_state.truth = truth
    st.session_state.pending_config = config.model_dump()
    st.session_state.import_signature = import_signature
    st.session_state.import_dirty = False
    st.session_state.pop("experiment", None)
    st.session_state.pop("export_path", None)
    st.session_state.pop("video_alignment", None)
    # Selection widgets are instantiated only after this pending state is consumed.
    st.rerun()


def _apply_pending():
    if "pending_config" not in st.session_state:
        return
    base = st.session_state.pop("pending_config")
    st.session_state.config_base = base
    st.session_state.score_enabled = base["confidence"]["threshold"] is not None
    st.session_state.score_threshold = float(base["confidence"]["threshold"] or 0.0)
    st.session_state.missing_policy = base["confidence"]["missing_policy"]
    st.session_state.fill_gaps = base["interpolation"]["enabled"]
    st.session_state.gap_limit = float(base["interpolation"]["max_gap_s"])
    st.session_state.smoothing_method = base["smoothing"]["method"]
    st.session_state.smoothing_window = float(base["smoothing"]["window_s"])
    for key in ("recording_choice", "animal_choice", "point_choice", "advanced_yaml"):
        st.session_state.pop(key, None)


def _controls(dataset) -> AnalysisConfig | None:
    base = json.loads(json.dumps(st.session_state.config_base))
    with st.sidebar:
        st.subheader("Analysis settings")
        if dataset is not None:
            table = dataset.samples
            recordings = table.recording_id.unique().tolist()
            rec_default = base["selection"].get("recording_id")
            options = recordings if len(recordings) == 1 else [None] + recordings
            recording = st.selectbox(
                "Recording",
                options,
                index=options.index(rec_default) if rec_default in options else 0,
                key="recording_choice",
                format_func=lambda v: "Select recording" if v is None else v,
            )
            selected = table[table.recording_id == recording]
            animals = selected.animal_id.unique().tolist()
            animal_options = animals if len(animals) == 1 else [None] + animals
            animal_default = base["selection"].get("animal_id")
            animal = st.selectbox(
                "Animal / track",
                animal_options or [None],
                index=animal_options.index(animal_default)
                if animal_default in animal_options
                else 0,
                key="animal_choice",
                format_func=lambda v: "Select animal" if v is None else v,
            )
            points = selected[selected.animal_id == animal].keypoint.unique().tolist()
            point_default = base["selection"].get("keypoint") or (
                "center" if "center" in points else None
            )
            point_options = [None] + points
            point = st.selectbox(
                "Analysis point",
                point_options,
                index=point_options.index(point_default) if point_default in point_options else 0,
                key="point_choice",
                format_func=lambda v: "Select analysis point" if v is None else v,
            )
            base["selection"] = dict(recording_id=recording, animal_id=animal, keypoint=point)
        st.checkbox("Filter by native score", key="score_enabled")
        st.number_input(
            "Minimum accepted score",
            key="score_threshold",
            step=0.05,
            help="Accept score ≥ threshold. Scores are source-specific and are not calibrated probabilities.",
        )
        st.selectbox("Missing scores", ["allow", "reject"], key="missing_policy")
        st.checkbox("Interpolate short internal gaps", key="fill_gaps")
        st.number_input(
            "Bounding gap limit (s)",
            min_value=0.001,
            step=0.05,
            key="gap_limit",
            help="Elapsed time between valid bounding observations. Endpoints are never extrapolated.",
        )
        st.selectbox("Coordinate smoothing", ["none", "median", "savgol"], key="smoothing_method")
        st.number_input("Smoothing window (s)", min_value=0.001, step=0.05, key="smoothing_window")
        base["confidence"] = dict(
            threshold=st.session_state.score_threshold if st.session_state.score_enabled else None,
            missing_policy=st.session_state.missing_policy,
        )
        base["interpolation"].update(
            enabled=st.session_state.fill_gaps, max_gap_s=st.session_state.gap_limit
        )
        base["smoothing"].update(
            method=st.session_state.smoothing_method,
            window_s=st.session_state.smoothing_window,
            resolved_windows=[],
        )
        st.caption(
            "Advanced calibration, arena, outlier, timing and state settings are on Quality. Changing settings requires a new run."
        )
        try:
            return AnalysisConfig.model_validate(base)
        except ValidationError as exc:
            _error(exc)
            return None


def _status(dataset, config, stale):
    result = st.session_state.get("result")
    if dataset is None:
        st.info(
            "Load the synthetic demo or import tracking predictions to begin. A video can be inspected independently."
        )
        return
    origin = dataset.metadata.source_type
    if origin == "synthetic":
        st.info(
            "SYNTHETIC DEMO · simulated tracking observations. This is a software demonstration, not a real-animal study."
        )
    selection = config.selection.model_dump() if config else {}
    scale = config.calibration.cm_per_px if config else None
    stage = (
        "Settings changed — results stale"
        if stale and result
        else "Analysis complete"
        if result
        else "Ready to analyze"
    )
    st.caption(
        f"{dataset.metadata.title} · {origin.upper()} · Recording: {selection.get('recording_id') or 'select'} · Point: {selection.get('keypoint') or 'select'} · Calibration: {f'{scale:g} cm/px' if scale else 'pixels (uncalibrated)'} · {stage}"
    )
    if stale and result:
        st.warning(
            "The previous result is a saved snapshot. Current data or settings differ; run analysis again before downloading."
        )
    if result:
        span = result.summary["observation_span_s"]
        processed = result.summary["usable_time_s"]
        observed = result.summary["observed_usable_time_s"]
        st.caption(
            f"Displayed snapshot coverage: processed {_number(processed, ' s')}; directly observed {_number(observed, ' s')} / span {_number(span, ' s')}. "
            + (
                f"Processed coverage {100 * processed / span:.1f}%."
                if span > 0
                else "Coverage fraction N/A: zero observation span."
            )
        )


def _data_page(workspace: Path, config):
    st.header("Data")
    st.write(
        "Begin with a reproducible example, or import predictions from a recording you acquired independently."
    )
    if st.button("Load synthetic demo", type="primary", key="load_demo"):
        from abil.demo import make_demo

        dataset, truth = make_demo(seed=42)
        _set_dataset(dataset, truth, load_config(preset="demo"))
    with st.expander(
        "Import tracking predictions", expanded=st.session_state.get("dataset") is None
    ):
        format_name = st.selectbox(
            "Tracking format", ["canonical", "dlc-csv", "sleap-h5"], key="import_format"
        )
        upload = st.file_uploader(
            "Tracking file (100 MiB maximum)",
            type=["csv", "h5", "hdf5"],
            key="tracking_upload",
            max_upload_size=100,
        )
        metadata_upload = st.file_uploader(
            "Recording metadata JSON (optional)",
            type=["json"],
            key="metadata_upload",
            max_upload_size=2,
        )
        col1, col2 = st.columns(2)
        fps_text = col1.text_input(
            "FPS if timestamps are absent",
            value="",
            key="import_fps",
            help="Leave blank for supplied valid timestamps. Never guessed.",
        )
        title = col2.text_input("Dataset title", value="Imported tracking", key="import_title")
        source_type = st.selectbox(
            "Dataset origin", ["unspecified", "real", "synthetic"], key="import_origin"
        )
        with st.expander("Column mapping and source indexing"):
            mapping_text = st.text_area(
                "Column mapping JSON (canonical name → source name)",
                value="{}",
                key="import_mapping",
            )
            frame_origin = st.selectbox("Source frame origin", [0, 1], key="frame_origin")
            frame_offset = st.number_input(
                "Additive frame offset after origin normalization",
                value=0,
                step=1,
                key="frame_offset",
            )
            normalize_order = st.checkbox("Explicitly normalize row order", key="normalize_order")
            scorer = st.text_input("DLC scorer (required if multiple)", key="dlc_scorer")
            layout = st.selectbox(
                "SLEAP layout without dimension metadata",
                [None, "matlab", "standard"],
                key="sleap_layout",
                format_func=lambda v: "Use dimension metadata" if v is None else v,
            )
            identity = st.checkbox(
                "SLEAP track slots have verified stable temporal identity", key="sleap_identity"
            )
            st.caption(
                "Absent simple-CSV identifiers use recording_0, animal_0 and center. These are track labels, not evidence of biological identity."
            )
        content = upload.getvalue() if upload else None
        metadata_content = metadata_upload.getvalue() if metadata_upload else None
        signature = hashlib.sha256(
            (content or b"")
            + (metadata_content or b"")
            + json.dumps(
                [
                    format_name,
                    mapping_text,
                    fps_text,
                    title,
                    source_type,
                    frame_origin,
                    frame_offset,
                    normalize_order,
                    scorer,
                    layout,
                    identity,
                ]
            ).encode()
        ).hexdigest()
        if (
            upload
            and st.session_state.get("import_signature") is not None
            and signature != st.session_state.import_signature
        ):
            st.session_state.import_dirty = True
        if upload:
            try:
                if len(content) > (config.limits.tracking_bytes if config else 100 * 1024**2):
                    raise InputValidationError("Tracking upload exceeds 100 MiB limit")
                if format_name == "canonical":
                    from io import BytesIO

                    preview = pd.read_csv(BytesIO(content), nrows=8, encoding="utf-8-sig")
                    st.caption(
                        "Source preview · imported numbers and timeline are validated when you click Import."
                    )
                    st.dataframe(preview, hide_index=True)
            except EXPECTED_ERRORS as exc:
                _error(exc)
        if st.button("Import tracking", disabled=upload is None, key="import_tracking"):
            paths = []
            try:
                from abil.io import load_tracking

                limit = config.limits.tracking_bytes if config else 100 * 1024**2
                path = save_upload(workspace, content, upload.name, limit)
                paths.append(path)
                metadata = json.loads(metadata_content) if metadata_content else {}
                if not isinstance(metadata, dict):
                    raise InputValidationError("Recording metadata JSON must be an object")
                metadata["title"] = title
                if source_type != "unspecified" or "source_type" not in metadata:
                    metadata["source_type"] = source_type
                metadata["original_filenames"] = [upload.name]
                kwargs = dict(
                    metadata=metadata,
                    fps=float(fps_text) if fps_text.strip() else None,
                    frame_origin=frame_origin,
                    frame_offset=frame_offset,
                    limits=config.limits if config else None,
                )
                if format_name == "canonical":
                    kwargs.update(mapping=json.loads(mapping_text), normalize_order=normalize_order)
                elif format_name == "dlc-csv":
                    kwargs["scorer"] = scorer or None
                else:
                    kwargs.update(layout=layout, identity_confirmed=identity)
                dataset = load_tracking(path, format=format_name, **kwargs)
                dataset.metadata.original_filenames = [upload.name] + (
                    [metadata_upload.name] if metadata_upload else []
                )
                st.session_state.uploaded_tracking_bytes = content
                _set_dataset(dataset, None, load_config(), signature)
            except EXPECTED_ERRORS as exc:
                for path in paths:
                    path.unlink(missing_ok=True)
                _error(exc)
    dataset = st.session_state.get("dataset")
    if dataset is not None:
        st.subheader("Import summary")
        st.write(
            f"{len(dataset.samples):,} landmark rows · {dataset.samples.recording_id.nunique()} recording(s) · {dataset.samples.animal_id.nunique()} animal/track label(s)"
        )
        st.caption(
            f"Time source: {dataset.metadata.timestamp_source}. Landmark names: {', '.join(dataset.samples.keypoint.unique())}"
        )
        st.dataframe(dataset.samples.head(12), hide_index=True)
        for warning in dataset.warnings:
            st.warning(warning)
        with st.expander("Metadata and provenance"):
            st.json(dataset.metadata.model_dump())
            st.json(dataset.provenance)
    _video_panel(workspace, config)


def _quality_page(config):
    st.header("Quality and processing")
    st.write(
        "Quality flags can overlap. Reconstructed positions remain marked, and directly observed support stays separate from processed support."
    )
    if config is not None:
        with st.expander("Advanced analysis settings", expanded=False):
            st.caption(
                "Edit the complete typed configuration. Threshold units must match calibration. Applying replaces the current settings; it does not run analysis."
            )
            text = st.text_area(
                "Analysis configuration YAML",
                value=yaml.safe_dump(config.model_dump(), sort_keys=False),
                height=450,
                key="advanced_yaml",
            )
            if st.button("Apply advanced settings", key="apply_advanced"):
                try:
                    updated = AnalysisConfig.model_validate(yaml.safe_load(text))
                    st.session_state.pending_config = updated.model_dump()
                    st.rerun()
                except EXPECTED_ERRORS + (yaml.YAMLError,) as exc:
                    _error(exc)
    result = st.session_state.get("result")
    if result is None:
        st.info(
            "Run analysis to inspect missingness, confidence, preprocessing flags, and raw-versus-processed coordinates."
        )
        return
    st.dataframe(pd.DataFrame([result.quality]), hide_index=True)
    for figure in quality_figures(result).values():
        st.plotly_chart(figure, width="stretch")
    st.plotly_chart(
        analysis_figures(result, st.session_state.get("truth"))["trajectory"], width="stretch"
    )
    with st.expander("Processed sample audit"):
        st.dataframe(result.samples.head(500), hide_index=True)
        st.caption("Preview capped at 500 rows. Full samples are included in exports.")


def _analysis_page():
    st.header("Analysis")
    result = st.session_state.get("result")
    if result is None:
        st.info("Load data and select Run analysis to calculate results.")
        return
    unit = result.units["distance"]
    columns = st.columns(4)
    columns[0].metric(f"Processed path ({unit})", _number(result.summary.get("path_length")))
    columns[1].metric(
        f"Weighted mean speed ({result.units['speed']})", _number(result.summary.get("mean_speed"))
    )
    columns[2].metric("Processed usable time (s)", _number(result.summary["usable_time_s"]))
    columns[3].metric("Unobserved time (s)", _number(result.summary["unobserved_time_s"]))
    st.caption(
        "N/A means insufficient support or an undefined quantity. Path estimates cover usable intervals only; unobserved travel is unknown."
    )
    if len(result.samples) > 5000:
        st.caption(
            "Long figure lines are decimated for display, preserving segment breaks. Calculations and exported tables use all retained samples."
        )
    for warning in result.warnings:
        st.warning(warning)
    for figure in analysis_figures(result, st.session_state.get("truth")).values():
        st.plotly_chart(figure, width="stretch")
    if not result.spatial.get("enabled"):
        st.info(
            "Spatial analysis is unavailable: provide explicit arena bounds in Quality → Advanced analysis settings. Observed extrema are never assumed to be walls."
        )
    else:
        st.caption(
            "Dwell is assigned to each interval's starting zone. Heatmap weight is elapsed seconds; outside-arena time is not represented in in-arena bins."
        )
        st.json(
            {
                "zones": result.spatial.get("zones"),
                "entries": result.spatial.get("entries"),
                "transitions": result.spatial.get("transitions"),
            }
        )
    st.caption(
        "Heuristic states use speed hysteresis and the magnitude of angular velocity. They are not validated biological diagnoses. Unknown includes tracking gaps and minimum-bout abstention."
    )
    st.dataframe(result.bouts, hide_index=True)
    with st.expander("State transitions, summary and resolved settings"):
        st.json(result.states)
        st.json(result.summary)
        st.json(result.config)


def _parse_grid(text: str, allow_off=False):
    values = []
    for token in text.split(","):
        token = token.strip()
        if allow_off and token.lower() in {"off", "none"}:
            values.append(None)
        else:
            values.append(float(token))
    if not values or any(v is not None and not np.isfinite(v) for v in values):
        raise InputValidationError("Sensitivity grid must contain finite numbers")
    return tuple(values)


def _experiments_page(workspace, config):
    st.header("Experiments")
    st.subheader("Preprocessing sensitivity")
    st.write(
        "How do score filtering, interpolation, and smoothing change measured movement and retained time?"
    )
    thresholds = st.text_input("Score thresholds", value="0.5, 0.8, 0.95", key="sensitivity_scores")
    gaps = st.text_input(
        "Bounding gap limits in seconds (off disables interpolation)",
        value="off, 0.2",
        key="sensitivity_gaps",
    )
    windows = st.text_input(
        "Median windows in seconds (0 disables smoothing)",
        value="0, 0.1, 0.3",
        key="sensitivity_windows",
    )
    dataset = st.session_state.get("dataset")
    if st.button(
        "Run sensitivity study", key="run_sensitivity", disabled=dataset is None or config is None
    ):
        try:
            from abil.experiments import run_sensitivity

            progress = st.progress(0, text="Analyzing bounded configuration grid")

            def update(fraction):
                progress.progress(fraction, text=f"Configuration grid {fraction:.0%} complete")

            experiment = run_sensitivity(
                dataset,
                config,
                truth=st.session_state.get("truth"),
                thresholds=_parse_grid(thresholds),
                gaps=_parse_grid(gaps, allow_off=True),
                windows=_parse_grid(windows),
                progress=update,
            )
            st.session_state.experiment = experiment
            st.session_state.experiment_request = request_identity(dataset, config)
            st.session_state.pop("export_path", None)
            progress.empty()
        except EXPECTED_ERRORS as exc:
            _error(exc)
    experiment = st.session_state.get("experiment")
    if experiment is not None:
        if (
            config is None
            or dataset is None
            or st.session_state.experiment_request != request_identity(dataset, config)
        ):
            st.warning(
                "Sensitivity results are a previous snapshot; rerun to include them in a current report."
            )
        st.dataframe(experiment.table, hide_index=True)
        st.json(experiment.summary)
        table = experiment.table
        if "path_length" in table and "usable_time_s" in table:
            import plotly.express as px

            st.plotly_chart(
                px.scatter(
                    table,
                    x="usable_time_s",
                    y="path_length",
                    hover_data=list(table.columns),
                    title="SYNTHETIC DEMO · path versus retained time"
                    if dataset and dataset.metadata.source_type == "synthetic"
                    else "Path versus retained time",
                ),
                width="stretch",
            )
        st.caption(
            "Coverage and matched support must accompany error comparisons. Evaluation truth is not used to select a best configuration. Real recordings without independent truth have no accuracy metric."
        )
    st.divider()
    _ml_panel(workspace)


def _export_page(workspace, config, stale):
    st.header("Export")
    result = st.session_state.get("result")
    if result is None:
        st.info("Complete an analysis to prepare its report and reproducibility bundle.")
        return
    st.caption(f"Displayed analysis: {result.analysis_id}")
    st.json(
        {
            "origin": result.metadata.get("source_type"),
            "summary": result.summary,
            "units": result.units,
        }
    )
    st.write(
        "The bundle includes a standalone HTML report, processed samples, intervals, state bouts, strict JSON summaries, settings, and integrity checks. Raw source videos and uploads are excluded."
    )
    if st.button("Prepare report bundle", disabled=stale, key="prepare_export", type="primary"):
        try:
            with st.spinner("Preparing the displayed result's report"):
                experiment = st.session_state.get("experiment")
                if st.session_state.get("experiment_request") != st.session_state.get(
                    "result_request"
                ):
                    experiment = None
                target = workspace / f"export-{uuid4().hex}"
                st.session_state.export_path = export_result(result, target, experiment=experiment)
                st.session_state.export_analysis_id = result.analysis_id
            st.success("Report bundle prepared and validated.")
        except EXPECTED_ERRORS as exc:
            _error(exc)
    path = st.session_state.get("export_path")
    if path and st.session_state.get("export_analysis_id") == result.analysis_id:
        path = Path(path)
        for label, filename, mime in [
            ("Download complete bundle", "bundle.zip", "application/zip"),
            ("Download standalone HTML", "report.html", "text/html"),
            ("Download interval metrics", "interval_metrics.csv", "text/csv"),
        ]:
            st.download_button(
                label,
                (path / filename).read_bytes(),
                file_name=f"abil-{result.analysis_id[:12]}-{filename}",
                mime=mime,
                disabled=stale,
                key=f"download_{filename}",
            )
        with st.expander("Report preview"):
            import streamlit.components.v1 as components

            components.html(
                (path / "report.html").read_text(encoding="utf-8"), height=750, scrolling=True
            )
    with st.expander("Provenance and resolved configuration"):
        st.json(result.metadata)
        st.json(result.provenance)
        st.json(result.config)


def _video_panel(workspace, config):
    with st.expander("Local video inspection and overlays"):
        st.caption(
            "Import pose predictions separately. This application does not infer landmarks from a video or attach demo coordinates to a real recording."
        )
        if importlib.util.find_spec("cv2") is None:
            st.info('Video tools require: python -m pip install ".[video]"')
            return
        from abil.io.video import inspect_video, read_frame

        video = st.file_uploader(
            "Video (500 MiB maximum; decoder support required)",
            type=["mp4", "avi", "mov"],
            key="video_upload",
        )
        if st.button("Inspect video", key="inspect_video", disabled=video is None):
            path = None
            try:
                path = save_upload(
                    workspace,
                    video.getvalue(),
                    video.name,
                    config.limits.video_bytes if config else 500 * 1024**2,
                )
                info = inspect_video(path, limits=config.limits if config else None)
                st.session_state.video_path = path
                st.session_state.video_info = info
                st.session_state.video_name = video.name
                st.session_state.video_input_hash = hashlib.sha256(video.getvalue()).hexdigest()
                st.session_state.pop("video_alignment", None)
            except EXPECTED_ERRORS as exc:
                if path:
                    path.unlink(missing_ok=True)
                _error(exc)
        if "video_info" not in st.session_state:
            return
        video_pending = video is not None and hashlib.sha256(
            video.getvalue()
        ).hexdigest() != st.session_state.get("video_input_hash")
        if video_pending:
            st.warning(
                "The selected video changed. Inspect it before previewing or exporting an overlay. The previous video remains displayed below."
            )
        info = st.session_state.video_info
        st.json(info)
        count = info.get("frame_count") or info.get("reported_frame_count") or 1
        maximum = min(
            max(0, int(count) - 1), (config.limits.preview_frames if config else 5000) - 1
        )
        frame = st.slider(
            "Source video frame", min_value=0, max_value=max(1, maximum), value=0, key="video_frame"
        )
        st.caption(
            "Frame inspection is bounded by the configured preview-frame limit. Nominal FPS is not proof of constant-rate timing."
        )
        try:
            rgb = read_frame(
                st.session_state.video_path, frame, limits=config.limits if config else None
            )
            st.image(
                rgb,
                caption=f"{st.session_state.video_name} · source frame {frame}",
                width="stretch",
            )
        except EXPECTED_ERRORS as exc:
            _error(exc)
            return
        result = st.session_state.get("result")
        if result is None:
            st.info("Import tracking predictions and run analysis before configuring an overlay.")
            return
        if result.metadata.get("source_type") == "synthetic":
            st.info(
                "The active result is synthetic. Real uploaded video cannot be combined with demo coordinates. Use the CLI for an explicitly generated synthetic video and matching synthetic export."
            )
            return
        from abil.io.video import VideoAlignment, annotate_frame, export_overlay, validate_alignment

        correspondence = st.checkbox(
            "I verified that this video and tracking describe the same recording and frames",
            key="video_correspondence",
        )
        constant = st.checkbox("I verified constant-rate timing for this source", key="video_cfr")
        col1, col2 = st.columns(2)
        frame_offset = col1.number_input("Video frame offset", value=0, step=1, key="video_offset")
        time_offset = col2.number_input("Video time offset (s)", value=0.0, key="video_time_offset")
        col1, col2 = st.columns(2)
        sx = col1.number_input("Export resize scale x", min_value=0.0001, value=1.0, key="video_sx")
        sy = col2.number_input("Export resize scale y", min_value=0.0001, value=1.0, key="video_sy")
        col1, col2 = st.columns(2)
        ox = col1.number_input("Crop offset x in original pixels", value=0.0, key="video_ox")
        oy = col2.number_input("Crop offset y in original pixels", value=0.0, key="video_oy")
        alignment = VideoAlignment(
            correspondence_confirmed=correspondence,
            constant_rate_confirmed=constant,
            frame_offset=frame_offset,
            time_offset_s=time_offset,
            scale_x=sx,
            scale_y=sy,
            offset_x=ox,
            offset_y=oy,
        )
        dataset = st.session_state.get("dataset")
        stale = (
            config is None
            or st.session_state.get("result_request") != request_identity(dataset, config)
            or st.session_state.get("import_dirty", False)
            or video_pending
        )
        overlay_request = hashlib.sha256(
            (
                str(st.session_state.video_path) + result.analysis_id + alignment.model_dump_json()
            ).encode()
        ).hexdigest()
        if st.button(
            "Validate alignment and preview overlay", disabled=stale, key="preview_overlay"
        ):
            try:
                validate_alignment(result.samples, info, alignment, metadata=result.metadata)
                overlay = annotate_frame(
                    rgb,
                    result.samples,
                    result.intervals,
                    frame,
                    alignment,
                    synthetic=False,
                    speed_unit=result.units["speed"],
                )
                st.image(
                    overlay,
                    caption="Processed predictions · interpolated positions are distinguished",
                    width="stretch",
                )
                st.session_state.video_alignment = alignment
            except EXPECTED_ERRORS as exc:
                _error(exc)
        if st.button(
            "Export annotated video",
            disabled=stale or not correspondence or not constant,
            key="export_overlay",
        ):
            try:
                source = export_result(result, workspace / f"overlay-analysis-{uuid4().hex}")
                output = workspace / f"overlay-{uuid4().hex}.mp4"
                progress = st.progress(0, text="Encoding annotated video")
                export_overlay(
                    st.session_state.video_path,
                    source,
                    output,
                    alignment,
                    progress=lambda done, total: progress.progress(min(1.0, done / total)),
                )
                progress.empty()
                st.session_state.overlay_path = output
                st.session_state.overlay_request = overlay_request
                st.success(
                    "Annotated video reopened and verified. Browser playback depends on the codec."
                )
            except EXPECTED_ERRORS as exc:
                _error(exc)
        if st.session_state.get("overlay_path"):
            path = Path(st.session_state.overlay_path)
            st.download_button(
                "Download annotated video",
                path.read_bytes(),
                file_name="abil-overlay.mp4",
                mime="video/mp4",
                disabled=stale or st.session_state.get("overlay_request") != overlay_request,
            )


def _ml_panel(workspace: Path):
    st.subheader("Supervised learning")
    st.caption(
        "Train a modest baseline on externally supplied annotations with recording or subject groups. Synthetic evaluation is a software demonstration, not validation on real animals."
    )
    if importlib.util.find_spec("sklearn") is None:
        st.info('Enable this workflow with: python -m pip install ".[ml]"')
        return
    from abil.ml import extract_collection, generate_ml_demo, predict_collection, train_collection
    from abil.ml.workflow import registry_path

    if st.button("Generate synthetic labeled collection", key="ml_demo"):
        try:
            st.session_state.ml_collection = generate_ml_demo(
                workspace / f"ml-demo-{uuid4().hex}", seed=42
            )
            st.session_state.pop("ml_card", None)
        except EXPECTED_ERRORS as exc:
            _error(exc)
    with st.expander("Import an annotated collection"):
        manifest = st.file_uploader("Collection manifest JSON", type=["json"], key="ml_manifest")
        constituents = st.file_uploader(
            "All referenced tracking, metadata and annotation files",
            type=["csv", "json"],
            accept_multiple_files=True,
            key="ml_constituents",
        )
        if st.button("Prepare uploaded collection", disabled=manifest is None, key="ml_import"):
            try:
                names = [item.name for item in constituents]
                if len(names) != len(set(names)):
                    raise InputValidationError("Uploaded constituent names must be unique")
                st.session_state.ml_collection = prepare_collection_upload(
                    workspace,
                    manifest.getvalue(),
                    {item.name: item.getvalue() for item in constituents},
                )
                st.session_state.pop("ml_card", None)
            except EXPECTED_ERRORS as exc:
                _error(exc)
    collection = st.session_state.get("ml_collection")
    if collection is None:
        return
    manifest_data = json.loads(Path(collection).read_text(encoding="utf-8"))
    st.write("Included recordings")
    st.dataframe(pd.DataFrame(manifest_data["recordings"]), hide_index=True)
    from abil.ml.workflow import load_ml_config

    try:
        defaults = load_ml_config(None)
        default_text = yaml.safe_dump(
            defaults.model_dump() if hasattr(defaults, "model_dump") else defaults, sort_keys=False
        )
    except (ImportError, AttributeError, TypeError):
        default_text = "{}"
    config_text = st.text_area(
        "Supervised workflow configuration YAML", value=default_text, height=280, key="ml_config"
    )
    group_by = st.selectbox("Evaluation group", ["recording_id", "subject_id"], key="ml_group")
    st.caption(
        "Subject grouping requires globally stable biological subject IDs. Repeated animal_0 labels do not establish identity."
    )
    config_path = workspace / "ml-settings.yaml"

    def write_settings():
        config_path.write_text(config_text, encoding="utf-8")

    if st.button("Extract annotated features", key="ml_features"):
        try:
            write_settings()
            feature_set = extract_collection(
                collection,
                config_path=config_path,
                output=workspace / f"features-{uuid4().hex}",
                managed_root=workspace,
            )
            st.session_state.ml_features_table = feature_set.features
            st.session_state.ml_excluded = feature_set.excluded
            st.session_state.ml_schema = feature_set.schema
        except EXPECTED_ERRORS as exc:
            _error(exc)
    if st.session_state.get("ml_features_table") is not None:
        st.dataframe(st.session_state.ml_features_table, hide_index=True)
        with st.expander("Excluded windows and feature definitions"):
            st.dataframe(st.session_state.ml_excluded, hide_index=True)
            st.json(st.session_state.ml_schema)
    if st.button("Train and evaluate grouped baseline", key="ml_train"):
        try:
            write_settings()
            with st.spinner("Training on separated recording or subject groups"):
                st.session_state.ml_card = train_collection(
                    collection,
                    config_path=config_path,
                    group_by=group_by,
                    output=workspace / f"ml-run-{uuid4().hex}",
                    managed_root=workspace,
                )
            st.success("Model trained and registered locally. Evaluation evidence is shown below.")
        except EXPECTED_ERRORS as exc:
            _error(exc)
    card = st.session_state.get("ml_card")
    if card:
        st.json(card)
        st.download_button(
            "Download model card",
            json.dumps(card, indent=2, allow_nan=False),
            file_name="model_card.json",
            mime="application/json",
        )
    registry = registry_path()
    registered = (
        sorted(
            p.name for p in registry.iterdir() if p.is_dir() and (p / "registration.json").is_file()
        )
        if registry.exists()
        else []
    )
    if registered:
        selected = st.selectbox("Locally registered model", registered, key="ml_model")
        if st.button("Predict selected collection", key="ml_predict"):
            try:
                write_settings()
                predictions = predict_collection(
                    selected,
                    collection,
                    config_path=config_path,
                    output=workspace / f"prediction-{uuid4().hex}",
                    managed_root=workspace,
                )
                st.session_state.ml_predictions = predictions
            except EXPECTED_ERRORS as exc:
                _error(exc)
        if st.session_state.get("ml_predictions") is not None:
            st.dataframe(st.session_state.ml_predictions, hide_index=True)


def main():
    """Render one per-browser-session application with explicit expensive actions."""
    st.set_page_config(page_title="Animal Behavior Intelligence Lab", page_icon="🔬", layout="wide")
    st.title("Animal Behavior Intelligence Lab")
    st.write("Reproducible movement analysis from animal pose predictions.")
    if "workspace" not in st.session_state:
        st.session_state.workspace = session_workspace()
    if "config_base" not in st.session_state:
        st.session_state.pending_config = load_config().model_dump()
    _apply_pending()
    workspace = st.session_state.workspace
    with st.sidebar:
        st.caption("LOCAL RESEARCH WORKSPACE")
        page = st.radio("Workspace page", PAGES, key="page")
        if st.button("Reset this session", key="reset_session"):
            reset_workspace(workspace)
            st.session_state.clear()
            st.rerun()
    dataset = st.session_state.get("dataset")
    config = _controls(dataset)
    current_key = (
        request_identity(dataset, config) if dataset is not None and config is not None else None
    )
    stale = current_key != st.session_state.get("result_request") or st.session_state.get(
        "import_dirty", False
    )
    with st.sidebar:
        if st.button(
            "Run analysis",
            type="primary",
            disabled=dataset is None
            or config is None
            or st.session_state.get("import_dirty", False),
            key="run_analysis",
        ):
            try:
                from abil.pipeline import run_analysis

                with st.spinner("Analyzing selected tracking observations"):
                    result = run_analysis(dataset, config)
                st.session_state.result = result
                st.session_state.result_request = current_key
                st.session_state.pop("export_path", None)
                stale = False
            except EXPECTED_ERRORS as exc:
                _error(exc)
        if st.session_state.get("import_dirty"):
            st.caption("Import settings changed. Apply Import tracking on Data before running.")
    _status(dataset, config, stale)
    if page == "Data":
        _data_page(workspace, config)
    elif page == "Quality":
        _quality_page(config)
    elif page == "Analysis":
        _analysis_page()
    elif page == "Experiments":
        _experiments_page(workspace, config)
    elif page == "Export":
        _export_page(workspace, config, stale)
    else:
        st.header("Methodology and help")
        st.write(METHODS)
        st.write(LIMITATIONS)
        st.write(
            "Start on Data → Load synthetic demo → Run analysis. Inspect Quality and Analysis; change settings and rerun. On Export, prepare the bundle before downloading it."
        )
        st.caption(
            "Uploads stay in a session-owned local workspace. Reset clears only this session. Local model registry artifacts persist independently. No account, GPU or runtime internet connection is needed for the core workflow."
        )
