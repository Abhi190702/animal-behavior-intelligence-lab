"""SLEAP Analysis HDF5 adapter with explicit per-dataset dimensions."""

import hashlib
import io
import json

import numpy as np
import pandas as pd

from abil.config import Limits
from abil.errors import InputValidationError, OptionalDependencyError, UnsupportedFormatError
from abil.io.canonical import normalize_table, read_metadata, source_bytes
from abil.schemas import TrackingDataset

_PRESETS = {
    "matlab": {
        "tracks": ["track", "xy", "node", "frame"],
        "point_scores": ["track", "node", "frame"],
        "instance_scores": ["track", "frame"],
        "tracking_scores": ["track", "frame"],
        "track_occupancy": ["frame", "track"],
    },
    "standard": {
        "tracks": ["frame", "track", "node", "xy"],
        "point_scores": ["frame", "track", "node"],
        "instance_scores": ["frame", "track"],
        "tracking_scores": ["frame", "track"],
        "track_occupancy": ["frame", "track"],
    },
}


def _string(value) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _dimensions(dataset, name: str, layout: str | None, wanted: list[str]) -> list[str]:
    if "dims" in dataset.attrs:
        value = dataset.attrs["dims"]
        try:
            dims = (
                json.loads(_string(value))
                if isinstance(value, (str, bytes))
                else [_string(v) for v in value]
            )
        except (ValueError, TypeError) as exc:
            raise UnsupportedFormatError(f"Invalid dimensions metadata on {name}") from exc
    elif layout in _PRESETS:
        dims = _PRESETS[layout][name]
    elif name == "track_occupancy":
        # Both documented presets use this order, independently of coordinates.
        dims = ["frame", "track"]
    else:
        raise UnsupportedFormatError(
            f"Ambiguous {name} axes: supply layout='matlab' or 'standard', or export per-dataset dims metadata"
        )
    if len(dims) != dataset.ndim or set(dims) != set(wanted) or len(set(dims)) != len(dims):
        raise UnsupportedFormatError(f"Unsupported {name} dimensions {dims}; expected {wanted}")
    return dims


def read_sleap(
    path,
    metadata=None,
    *,
    layout: str | None = None,
    identity_confirmed: bool = False,
    fps=None,
    timestamps=None,
    frame_origin=None,
    frame_offset=None,
    defaults=None,
    normalize_order=False,
    limits: Limits | None = None,
) -> TrackingDataset:
    """Import Analysis HDF5; caller confirms slots have stable temporal identity.

    Metadata-free layouts are never guessed from coincidentally equal axis lengths.
    No filenames embedded in the HDF5 are followed.
    """
    try:
        import h5py
    except ImportError as exc:
        raise OptionalDependencyError(
            'SLEAP HDF5 requires: python -m pip install ".[poseio]"'
        ) from exc
    if not identity_confirmed:
        raise InputValidationError(
            "Confirm stable temporal track identity before SLEAP analysis; arbitrary per-frame slots are not animal trajectories"
        )
    if layout not in (None, "matlab", "standard"):
        raise UnsupportedFormatError(
            "SLEAP layout must be matlab, standard, or per-dataset dims metadata"
        )
    limits = limits or Limits()
    data, name = source_bytes(path, limits.tracking_bytes)
    warnings = []
    try:
        handle = h5py.File(io.BytesIO(data), "r")
    except (OSError, ValueError) as exc:
        raise UnsupportedFormatError(f"Not a readable Analysis HDF5 file: {exc}") from exc
    with handle as h5:
        needed = ["tracks", "node_names", "track_names"]
        if any(key not in h5 for key in needed):
            raise UnsupportedFormatError(
                "Analysis HDF5 requires tracks, node_names, and track_names; .slp and arbitrary HDF5 are unsupported"
            )
        read_names = needed + [
            key
            for key in ("track_occupancy", "point_scores", "instance_scores", "tracking_scores")
            if key in h5
        ]
        for key in read_names:
            if not isinstance(h5.get(key, getlink=True), h5py.HardLink):
                raise UnsupportedFormatError("External or symbolic HDF5 links are not permitted")
            dataset = h5[key]
            if not isinstance(dataset, h5py.Dataset) or dataset.is_virtual or dataset.external:
                raise UnsupportedFormatError("Only local, nonvirtual HDF5 datasets are supported")
            if dataset.size > limits.max_rows * 2:
                raise InputValidationError(f"Expanded HDF5 dataset {key} exceeds allocation limit")
        file_format = _string(h5.attrs.get("format", "analysis"))
        if file_format != "analysis":
            raise UnsupportedFormatError(f"HDF5 format {file_format!r} is not Analysis HDF5")
        preset = _string(h5.attrs.get("preset", ""))
        chosen_layout = layout or (preset if preset in _PRESETS else None)
        axes = _dimensions(h5["tracks"], "tracks", chosen_layout, ["frame", "track", "node", "xy"])
        shape = dict(zip(axes, h5["tracks"].shape, strict=True))
        if shape["xy"] != 2 or any(shape[axis] <= 0 for axis in ("frame", "track", "node")):
            raise UnsupportedFormatError(
                "SLEAP coordinate shape must have two axes and nonempty frame/track/node dimensions"
            )
        nf, nt, nn = shape["frame"], shape["track"], shape["node"]
        if nf * nt * nn > limits.max_rows:
            raise InputValidationError("Expanded HDF5 landmark rows exceed the configured limit")
        nodes = [_string(v) for v in np.asarray(h5["node_names"]).ravel()]
        tracks = [_string(v) for v in np.asarray(h5["track_names"]).ravel()]
        if len(nodes) != nn or len(tracks) != nt:
            raise UnsupportedFormatError("SLEAP node/track names do not match coordinate axes")
        if (
            any(not n.strip() for n in nodes + tracks)
            or len(set(nodes)) != nn
            or len(set(tracks)) != nt
        ):
            raise UnsupportedFormatError("SLEAP node/track names must be nonempty and unique")
        resolved_axes = {"tracks": axes}

        def array(key, wanted):
            dims = _dimensions(h5[key], key, chosen_layout, wanted)
            expected = tuple(shape[dim] for dim in wanted)
            normalized_shape = tuple(h5[key].shape[dims.index(dim)] for dim in wanted)
            if normalized_shape != expected:
                raise UnsupportedFormatError(f"SLEAP {key} shape does not agree with tracks")
            resolved_axes[key] = dims
            try:
                result = np.asarray(h5[key], dtype=float).transpose(
                    [dims.index(dim) for dim in wanted]
                )
            except (ValueError, TypeError) as exc:
                raise UnsupportedFormatError(f"SLEAP {key} must be numeric") from exc
            return result

        xy = array("tracks", ["frame", "track", "node", "xy"])
        if "track_occupancy" in h5:
            occupancy_raw = array("track_occupancy", ["frame", "track"])
            if not np.isin(occupancy_raw, [0, 1]).all():
                raise InputValidationError("SLEAP track_occupancy must contain 0/1")
            occupancy = occupancy_raw.astype(bool)
        else:
            occupancy = np.isfinite(xy).all(axis=-1).any(axis=-1)
            warnings.append(
                "SLEAP occupancy absent: a track is present when at least one node has finite x/y; missing nodes remain missing"
            )
        raw_xy = xy.copy()
        xy[~occupancy] = np.nan
        scores = (
            array("point_scores", ["frame", "track", "node"])
            if "point_scores" in h5
            else np.full((nf, nt, nn), np.nan)
        )
        present_scores = scores[~np.isnan(scores)]
        if (
            not np.isfinite(present_scores).all()
            or ((present_scores < 0) | (present_scores > 1)).any()
        ):
            raise InputValidationError("SLEAP point_scores must be missing or in [0,1]")
        if "point_scores" not in h5:
            warnings.append("SLEAP per-point scores absent; confidence remains missing")
        table = pd.DataFrame(
            {
                "frame": np.repeat(np.arange(nf), nt * nn),
                "animal_id": np.tile(np.repeat(tracks, nn), nf),
                "keypoint": np.tile(nodes, nf * nt),
                "x_px": xy[..., 0].ravel(),
                "y_px": xy[..., 1].ravel(),
                "source_x_px": raw_xy[..., 0].ravel(),
                "source_y_px": raw_xy[..., 1].ravel(),
                "confidence": scores.ravel(),
                "track_occupied": np.repeat(occupancy.ravel(), nn),
            }
        )
        for key in ("instance_scores", "tracking_scores"):
            if key in h5:
                table[key] = np.repeat(array(key, ["frame", "track"]).ravel(), nn)
        if timestamps is not None:
            ts = np.asarray(timestamps, dtype=float)
            if ts.shape != (nf,):
                raise InputValidationError(
                    "SLEAP timestamp array must contain one time per source frame"
                )
            table["time_s"] = np.repeat(ts, nt * nn)
        meta = read_metadata(metadata)
        # Dense Analysis HDF5 arrays index frame zero; one-based source declaration is invalid.
        declared_origin = meta.frame_origin if frame_origin is None else frame_origin
        if declared_origin != 0:
            raise InputValidationError(
                "Analysis HDF5 dense arrays are zero-based; frame_origin must be 0"
            )
        table, meta, provenance, base_warnings = normalize_table(
            table,
            meta,
            fps=fps,
            frame_origin=0,
            frame_offset=frame_offset,
            defaults=defaults,
            normalize_order=normalize_order,
            max_rows=limits.max_rows,
        )
        if not meta.original_filenames:
            meta.original_filenames = [name]
        meta.coordinate_origin = "top-left"
        meta.confidence_meaning = (
            "SLEAP per-point score in [0,1]; not a calibrated correctness probability"
        )
        provenance.update(
            {
                "adapter": "sleap-h5",
                "input_sha256": hashlib.sha256(data).hexdigest(),
                "dimensions": resolved_axes,
                "layout_fallback": chosen_layout,
                "identity_confirmed": True,
                "occupancy_fallback": "track_occupancy" not in h5,
                "upstream_version": _string(h5.attrs.get("sleap_io_version", "unknown")),
            }
        )
    return TrackingDataset(table, meta, provenance, base_warnings + warnings)
