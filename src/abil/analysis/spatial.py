"""Rectangular zones and left-endpoint, duration-weighted occupancy."""

import numpy as np


def analyze_spatial(samples, intervals, config) -> dict:
    """Assign full usable interval duration/displacement to its starting zone."""
    arena = config.arena
    n = len(samples)
    labels = np.full(n, "unknown", dtype=object)
    if arena.bounds is None:
        samples["zone"] = labels
        intervals["zone"] = labels[:-1]
        return {"enabled": False, "reason": "Arena geometry not supplied"}
    x0, x1, y0, y1 = arena.bounds
    x, y = samples.x_px.to_numpy(), samples.y_px.to_numpy()
    valid = samples.analysis_valid.to_numpy()
    inside = valid & (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    labels[valid & ~inside] = "outside"
    if arena.custom_zones:
        labels[inside] = "unassigned_inside"
        names = [z.name for z in arena.custom_zones] + ["unassigned_inside", "outside"]
        for z in arena.custom_zones:
            labels[inside & (x >= z.x_min) & (x <= z.x_max) & (y >= z.y_min) & (y <= z.y_max)] = (
                z.name
            )
    else:
        labels[inside] = "periphery"
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        hx = (x1 - x0) * arena.center_width_fraction / 2
        hy = (y1 - y0) * arena.center_height_fraction / 2
        labels[inside & (x >= cx - hx) & (x <= cx + hx) & (y >= cy - hy) & (y <= cy + hy)] = (
            "center"
        )
        names = ["center", "periphery", "outside"]
    samples["zone"] = labels
    usable = intervals.valid.to_numpy()
    interval_labels = np.where(usable, labels[:-1], "unknown")
    intervals["zone"] = interval_labels
    dt = intervals.dt_s.to_numpy()
    duration = float(dt[usable].sum())
    zones = {}
    for name in names:
        mask = usable & (interval_labels == name)
        elapsed = float(dt[mask].sum())
        zones[name] = {
            "duration_s": elapsed,
            "fraction_usable": elapsed / duration if duration else None,
            "distance": float(intervals.distance.to_numpy()[mask].sum()) if duration else None,
        }
    transitions, entries = {}, {name: 0 for name in names}
    for start, end in zip(labels[:-1][usable], labels[1:][usable]):
        if start != end:
            key = f"{start}->{end}"
            transitions[key] = transitions.get(key, 0) + 1
            entries[end] += 1
    mask = usable & inside[:-1]
    heat, xe, ye = np.histogram2d(
        x[:-1][mask], y[:-1][mask], bins=arena.bins, range=[[x0, x1], [y0, y1]], weights=dt[mask]
    )
    return {
        "enabled": True,
        "zones": zones,
        "transitions": transitions,
        "entries": entries,
        "unknown_time_s": float(dt[~usable].sum()),
        "usable_time_s": duration,
        "allocation": "left endpoint dwell; distance attributed to starting zone",
        "heatmap": {
            "time_s": heat.T.tolist(),
            "x_edges": xe.tolist(),
            "y_edges": ye.tolist(),
            "denominator_s": duration,
            "normalization": "all usable time",
        },
    }
