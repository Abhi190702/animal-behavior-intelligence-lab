"""Operational movement states, hysteresis, and a single-pass bout policy."""

import numpy as np
import pandas as pd

STATES = ("Immobile", "Locomotion", "Turning", "Unknown")


def _bouts(intervals, labels, reasons):
    columns = [
        "state",
        "reason",
        "segment_id",
        "start_time_s",
        "end_time_s",
        "duration_s",
        "start_frame",
        "end_frame",
    ]
    rows = []
    left = 0
    for end in range(1, len(intervals) + 1):
        boundary = (
            end == len(intervals)
            or labels[end] != labels[left]
            or reasons[end] != reasons[left]
            or intervals.segment_id.iloc[end] != intervals.segment_id.iloc[left]
        )
        if boundary:
            group = intervals.iloc[left:end]
            rows.append(
                [
                    labels[left],
                    reasons[left],
                    int(group.segment_id.iloc[0]),
                    float(group.start_time_s.iloc[0]),
                    float(group.end_time_s.iloc[-1]),
                    float(group.dt_s.sum()),
                    int(group.start_frame.iloc[0]),
                    int(group.end_frame.iloc[-1]),
                ]
            )
            left = end
    return pd.DataFrame(rows, columns=columns)


def classify_states(intervals, behavior):
    labels = np.full(len(intervals), "Unknown", dtype=object)
    reasons = np.full(len(intervals), "unobserved_tracking", dtype=object)
    immobile, previous = False, None
    for i, row in enumerate(intervals.itertuples()):
        if not row.valid:
            previous = None
            continue
        if not behavior.hysteresis or row.segment_id != previous:
            immobile = row.speed <= behavior.enter_immobility
        elif immobile:
            immobile = row.speed < behavior.exit_immobility
        else:
            immobile = row.speed <= behavior.enter_immobility
        previous = row.segment_id
        if immobile:
            labels[i] = "Immobile"
        elif (
            np.isfinite(row.angular_velocity)
            and abs(row.angular_velocity) >= behavior.turning_threshold_rad_s
        ):
            labels[i] = "Turning"
        else:
            labels[i] = "Locomotion"
        reasons[i] = "heuristic_thresholds"
    provisional = _bouts(intervals, labels, reasons)
    for row in provisional.itertuples():
        if row.state != "Unknown" and row.duration_s < behavior.minimum_bout_s:
            mask = (intervals.start_time_s >= row.start_time_s) & (
                intervals.end_time_s <= row.end_time_s
            )
            labels[mask], reasons[mask] = "Unknown", "below_minimum_bout_duration"
    intervals["state"], intervals["state_reason"] = labels, reasons
    bouts = _bouts(intervals, labels, reasons)
    dt = intervals.dt_s.to_numpy()
    durations = {state: float(dt[labels == state].sum()) for state in STATES}
    span, classified = float(dt.sum()), float(dt[labels != "Unknown"].sum())
    transitions = {}
    for i in range(1, len(intervals)):
        if (
            intervals.segment_id.iloc[i] == intervals.segment_id.iloc[i - 1]
            and labels[i] != labels[i - 1]
            and "Unknown" not in (labels[i], labels[i - 1])
        ):
            key = f"{labels[i - 1]}->{labels[i]}"
            transitions[key] = transitions.get(key, 0) + 1
    return {
        "durations_s": durations,
        "elapsed_fractions": {k: v / span if span else None for k, v in durations.items()},
        "classified_fractions": {
            k: v / classified if classified and k != "Unknown" else None
            for k, v in durations.items()
        },
        "transitions": transitions,
        "policy": "heuristic; single-pass short-bout abstention",
    }, bouts
