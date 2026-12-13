"""Gap-aware figures. Display decimation never changes analysis quantities."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from abil.schemas import AnalysisResult, TrackingDataset

COLORS = {
    "Immobile": "#3973A3",
    "Locomotion": "#008573",
    "Turning": "#B05A00",
    "Unknown": "#8A8F98",
}
MAX_DISPLAY_POINTS = 5000


def _title(result: AnalysisResult, title: str) -> str:
    return (
        "SYNTHETIC DEMO · " if result.metadata.get("source_type") == "synthetic" else ""
    ) + title


def _style(figure: go.Figure, result: AnalysisResult, title: str, height: int = 400):
    figure.update_layout(
        title=_title(result, title),
        template="plotly_white",
        height=height,
        margin=dict(l=55, r=25, t=65, b=55),
        legend=dict(orientation="h"),
        font=dict(family="Arial, sans-serif", color="#172B39"),
        hovermode="closest",
    )
    return figure


def _broken_lines(x, y, valid, segments, limit: int = MAX_DISPLAY_POINTS):
    """Keep separate finite runs and their endpoints while decimating long runs."""
    x, y, valid, segments = map(np.asarray, (x, y, valid, segments))
    valid = valid.astype(bool) & np.isfinite(x) & np.isfinite(y)
    if not len(x):
        return [], []
    starts = np.r_[True, (~valid[:-1]) | (segments[1:] != segments[:-1])]
    ends = np.r_[(~valid[1:]) | (segments[1:] != segments[:-1]), True]
    start_indices = np.flatnonzero(valid & starts)
    end_indices = np.flatnonzero(valid & ends)
    if len(start_indices) > max(1, limit // 2):
        # Dense alternation of gaps must not create an unbounded browser payload.
        # Omitted segments remain omitted; no new line joins their neighbors.
        selected = np.unique(np.linspace(0, len(start_indices) - 1, max(1, limit // 2), dtype=int))
        start_indices, end_indices = start_indices[selected], end_indices[selected]
    stride = max(1, int(np.ceil(valid.sum() / limit)))
    xs, ys = [], []
    for start, end in zip(start_indices, end_indices, strict=True):
        indices = np.unique(np.r_[np.arange(start, end + 1, stride), end])
        xs.extend(x[indices].tolist() + [None])
        ys.extend(y[indices].tolist() + [None])
    return xs, ys


def _curve(result: AnalysisResult, column: str):
    table = result.intervals
    if table.empty:
        return [], []
    return _broken_lines(table.mid_time_s, table[column], table.valid, table.segment_id)


def _timeline_rows(table, column: str):
    """Compress adjacent equal labels only for display; retain segment boundaries."""
    if table.empty:
        return table
    changed = table[column].ne(table[column].shift()) | table.segment_id.ne(
        table.segment_id.shift()
    )
    changed |= table.start_time_s.ne(table.end_time_s.shift())
    grouped = table.groupby(changed.cumsum(), sort=False)
    runs = grouped.first()
    runs["dt_s"] = grouped.dt_s.sum()
    if len(runs) > MAX_DISPLAY_POINTS:
        runs = runs.iloc[np.unique(np.linspace(0, len(runs) - 1, MAX_DISPLAY_POINTS, dtype=int))]
    return runs


def trajectory(result: AnalysisResult, truth: TrackingDataset | None = None) -> go.Figure:
    """Show image-coordinate positions; processed lines never cross segment gaps."""
    table = result.samples
    figure = go.Figure()
    raw_ok = np.isfinite(table.x_raw_px) & np.isfinite(table.y_raw_px)
    x, y = _broken_lines(table.x_raw_px, table.y_raw_px, raw_ok, table.raw_segment_id)
    figure.add_trace(
        go.Scatter(
            x=x, y=y, name="Raw observations", mode="lines", line=dict(color="#B8C1C8", width=1)
        )
    )
    x, y = _broken_lines(table.x_px, table.y_px, table.analysis_valid, table.segment_id)
    figure.add_trace(
        go.Scatter(x=x, y=y, name="Processed", mode="lines", line=dict(color="#008573", width=2))
    )
    rebuilt = table[table.interpolated & table.analysis_valid]
    figure.add_trace(
        go.Scatter(
            x=rebuilt.x_px,
            y=rebuilt.y_px,
            name="Interpolated",
            mode="markers",
            marker=dict(color="#B05A00", size=6, symbol="diamond"),
        )
    )
    if truth is not None:
        selected = result.config["selection"]
        clean = truth.samples
        for key in ("recording_id", "animal_id", "keypoint"):
            if selected.get(key) is not None:
                clean = clean[clean[key] == selected[key]]
        clean = clean.iloc[:: max(1, int(np.ceil(len(clean) / MAX_DISPLAY_POINTS)))]
        figure.add_trace(
            go.Scatter(
                x=clean.x_px,
                y=clean.y_px,
                name="Synthetic truth (reference only)",
                mode="lines",
                line=dict(color="#6B4C9A", dash="dot", width=2),
            )
        )
    arena = result.config.get("arena", {})
    bounds = arena.get("bounds")
    if bounds:
        x0, x1, y0, y1 = bounds
        figure.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, line=dict(color="#33495B"))
        zones = arena.get("custom_zones", [])
        if not zones:
            dx = (x1 - x0) * arena["center_width_fraction"] / 2
            dy = (y1 - y0) * arena["center_height_fraction"] / 2
            zones = [
                dict(
                    x_min=(x0 + x1) / 2 - dx,
                    x_max=(x0 + x1) / 2 + dx,
                    y_min=(y0 + y1) / 2 - dy,
                    y_max=(y0 + y1) / 2 + dy,
                )
            ]
        for zone in zones:
            figure.add_shape(
                type="rect",
                x0=zone["x_min"],
                x1=zone["x_max"],
                y0=zone["y_min"],
                y1=zone["y_max"],
                line=dict(color="#008573", dash="dot"),
            )
    figure.update_xaxes(title="x (px)", constrain="domain")
    figure.update_yaxes(
        title="y (px)",
        scaleanchor="x",
        scaleratio=1,
        autorange="reversed" if result.metadata.get("coordinate_origin") == "top-left" else True,
    )
    return _style(figure, result, "Trajectory in the source image", 470)


def _timeline(result: AnalysisResult, column: str, title: str) -> go.Figure:
    figure = go.Figure()
    table = _timeline_rows(result.intervals, column)
    labels = list(dict.fromkeys(table[column].tolist())) if len(table) else []
    for label in labels:
        intervals = table[table[column] == label]
        figure.add_trace(
            go.Bar(
                x=intervals.dt_s,
                base=intervals.start_time_s,
                y=[str(label)] * len(intervals),
                orientation="h",
                name=str(label),
                marker_color=COLORS.get(str(label), "#008573"),
                hovertemplate="%{base:.3f} s · duration %{x:.3f} s<extra>%{fullData.name}</extra>",
            )
        )
    figure.update_layout(barmode="overlay")
    figure.update_xaxes(title="Time (s)")
    return _style(figure, result, title, 280)


def analysis_figures(
    result: AnalysisResult, truth: TrackingDataset | None = None
) -> dict[str, go.Figure]:
    """Return reproducible figures; no metrics are recomputed from display samples."""
    figures = {"trajectory": trajectory(result, truth)}
    movement = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=(
            "Speed",
            "Tangential acceleration",
            "Angular velocity",
            "Heuristic movement state",
        ),
    )
    for row, column, unit in [
        (1, "speed", "speed"),
        (2, "acceleration", "acceleration"),
        (3, "angular_velocity", "angular_velocity"),
    ]:
        x, y = _curve(result, column)
        movement.add_trace(
            go.Scatter(
                x=x,
                y=y,
                name=column.replace("_", " "),
                mode="lines",
                line=dict(color="#008573"),
                connectgaps=False,
            ),
            row=row,
            col=1,
        )
        movement.update_yaxes(title_text=result.units.get(unit, unit), row=row, col=1)
    state_rows = _timeline_rows(result.intervals, "state")
    for label, color in COLORS.items():
        intervals = state_rows[state_rows.state == label]
        movement.add_trace(
            go.Bar(
                x=intervals.dt_s,
                base=intervals.start_time_s,
                y=[label] * len(intervals),
                orientation="h",
                name=label,
                marker_color=color,
            ),
            row=4,
            col=1,
        )
    movement.update_layout(barmode="overlay", hovermode="x unified")
    movement.update_xaxes(title_text="Time (s)", row=4, col=1)
    figures["movement"] = _style(
        movement, result, "Movement and heuristic states · shared time axis", 820
    )
    durations = result.states.get("durations_s", {})
    figures["state_durations"] = _style(
        go.Figure(
            go.Bar(
                x=list(durations),
                y=list(durations.values()),
                marker_color=[COLORS.get(k, "#008573") for k in durations],
            )
        ),
        result,
        "State durations, including Unknown",
    )
    figures["state_durations"].update_yaxes(title="Duration (s)")
    if result.spatial.get("enabled"):
        zones = result.spatial.get("zones", {})
        figures["zone_durations"] = _style(
            go.Figure(
                go.Bar(
                    x=list(zones),
                    y=[v["duration_s"] for v in zones.values()],
                    marker_color="#008573",
                )
            ),
            result,
            "Zone dwell · left-endpoint allocation",
        )
        figures["zone_durations"].update_yaxes(title="Duration (s)")
        figures["zone_timeline"] = _timeline(
            result, "zone", "Zone timeline · unknown tracking stays separate"
        )
        heatmap = result.spatial.get("heatmap", {})
        if heatmap:
            xe, ye = np.array(heatmap["x_edges"]), np.array(heatmap["y_edges"])
            z = np.asarray(heatmap["time_s"])
            figure = go.Figure(
                go.Heatmap(
                    x=(xe[:-1] + xe[1:]) / 2,
                    y=(ye[:-1] + ye[1:]) / 2,
                    z=z,
                    colorscale="Teal",
                    colorbar=dict(title="Dwell (s)"),
                )
            )
            figure.update_xaxes(title="x (px)", constrain="domain")
            figure.update_yaxes(
                title="y (px)",
                scaleanchor="x",
                scaleratio=1,
                autorange="reversed"
                if result.metadata.get("coordinate_origin") == "top-left"
                else True,
            )
            figures["occupancy"] = _style(
                figure, result, "Occupancy weighted by elapsed seconds", 470
            )
    return figures


def quality_figures(result: AnalysisResult) -> dict[str, go.Figure]:
    """Show confidence and overlapping quality flags without implying disjoint counts."""
    s = result.samples
    stride = max(1, int(np.ceil(len(s) / MAX_DISPLAY_POINTS)))
    d = s.iloc[::stride]
    score = go.Figure(
        go.Scatter(
            x=d.time_s,
            y=d.confidence,
            mode="markers",
            marker=dict(size=3, color="#3973A3"),
            name="Native confidence",
        )
    )
    score.update_xaxes(title="Time (s)")
    score.update_yaxes(title="Native score (not a probability)")
    flags = go.Figure()
    for flag in [
        "missing_coordinates",
        "absent_source_row",
        "missing_confidence",
        "low_confidence",
        "rejected_outlier",
        "interpolated",
        "smoothed",
    ]:
        selected = s[s[flag]]
        selected = selected.iloc[:: max(1, int(np.ceil(len(selected) / MAX_DISPLAY_POINTS)))]
        flags.add_trace(
            go.Scatter(
                x=selected.time_s,
                y=[flag.replace("_", " ")] * len(selected),
                mode="markers",
                marker=dict(size=4),
                name=flag.replace("_", " "),
            )
        )
    flags.update_xaxes(title="Time (s)")
    histogram = go.Figure(go.Histogram(x=s.confidence, nbinsx=40, marker_color="#3973A3"))
    histogram.update_xaxes(title="Native confidence score")
    histogram.update_yaxes(title="Sample count")
    return {
        "confidence": _style(score, result, "Source confidence over time"),
        "flags": _style(flags, result, "Quality flags may overlap"),
        "score_distribution": _style(histogram, result, "Confidence distribution"),
    }
