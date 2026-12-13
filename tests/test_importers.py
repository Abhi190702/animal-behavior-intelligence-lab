"""Constructed adapter fixtures; no claim of actual upstream export integration."""

import io
import json

import numpy as np
import pandas as pd
import pytest

from abil.config import Limits
from abil.errors import InputValidationError, UnsupportedFormatError
from abil.io import load_tracking, preview_tracking
from abil.io.dlc import read_dlc
from abil.io.sleap import read_sleap


def csv_bytes(**overrides):
    values = {"frame": [0, 1, 2], "time_s": [0, 1, 2], "x_px": [0, 3, 6], "y_px": [0, 4, 8]}
    values.update(overrides)
    return pd.DataFrame(values).to_csv(index=False).encode()


def test_canonical_missing_confidence_unknown_columns_and_bom():
    data = b"\xef\xbb\xbf" + csv_bytes(aux=["a", "b", "c"])
    ds = load_tracking(io.BytesIO(data))
    assert ds.samples.confidence.isna().all()
    assert ds.samples.aux.tolist() == ["a", "b", "c"]
    assert ds.provenance["unmapped_fields"] == ["aux"]
    assert ds.samples.source_row.tolist() == [2, 3, 4]
    assert ds.samples.keypoint.unique().tolist() == ["center"]
    assert "biological identity" in ds.warnings[0]


def test_explicit_mapping_and_fps_with_source_origin():
    source = b"index,horizontal,vertical\n1001,1,2\n1002,3,4\n"
    ds = load_tracking(
        source,
        mapping={"frame": "index", "x_px": "horizontal", "y_px": "vertical"},
        frame_origin=1,
        fps=10,
    )
    assert ds.samples.frame.tolist() == [1000, 1001]
    assert ds.samples.source_frame.tolist() == [1001, 1002]
    np.testing.assert_allclose(ds.samples.time_s, [100, 100.1])
    assert ds.provenance["frame_origin"] == 1


def test_preview_without_time_but_analysis_blocks():
    source = b"frame,x_px,y_px\n0,1,2\n1,3,4\n"
    preview = preview_tracking(source)
    assert preview["row_count"] == 2
    assert preview["time_source"] == "FPS required"
    with pytest.raises(InputValidationError, match="FPS"):
        load_tracking(source)


@pytest.mark.parametrize(
    "data,pattern",
    [
        (b"", "Invalid UTF-8 CSV"),
        (b"frame,time_s,x_px,y_px\n", "empty"),
        (b"frame,time_s,x_px\n0,0,1\n", "required"),
        (csv_bytes(x_px=[0, "banana", 1]), "Malformed x_px"),
        (csv_bytes(frame=[0, 1.2, 2]), "nonintegral frame"),
        (csv_bytes(frame=[0, 1, 1]), "Duplicate"),
        (csv_bytes(time_s=[0, 0, 2]), "increase"),
        (csv_bytes(time_s=[0, 2, 1]), "increase"),
        (csv_bytes(time_s=[0, float("inf"), 2]), "finite"),
        (csv_bytes(confidence=[0.8, float("inf"), 0.9]), "confidence"),
    ],
)
def test_bad_canonical_inputs(data, pattern):
    with pytest.raises(InputValidationError, match=pattern):
        load_tracking(data)


def test_explicit_row_normalization_and_ambiguous_time():
    data = csv_bytes(frame=[2, 0, 1], time_s=[2, 0, 1])
    with pytest.raises(InputValidationError, match="increase"):
        load_tracking(data)
    ds = load_tracking(data, normalize_order=True)
    assert ds.samples.source_row.tolist() == [3, 4, 2]
    assert ds.provenance["row_order_normalized"] is True
    with pytest.raises(InputValidationError, match="increase"):
        load_tracking(csv_bytes(time_s=[0, 2, 1]), normalize_order=True)


def test_landmark_timestamp_agreement_and_repeat_allowed():
    source = pd.DataFrame(
        {
            "frame": [0, 1, 0, 1],
            "time_s": [0, 1, 0, 1],
            "keypoint": ["a", "a", "b", "b"],
            "x_px": 0,
            "y_px": 1,
        }
    )
    assert len(load_tracking(source.to_csv(index=False).encode()).samples) == 4
    source.loc[3, "time_s"] = 2
    with pytest.raises(InputValidationError, match="disagree"):
        load_tracking(source.to_csv(index=False).encode())


@pytest.mark.parametrize("origin", [-1, 2, True])
def test_invalid_frame_origin(origin):
    with pytest.raises(InputValidationError, match="frame_origin"):
        load_tracking(csv_bytes(), frame_origin=origin)


def test_import_limits_mapping_and_time_origin():
    with pytest.raises(InputValidationError, match="byte limit"):
        load_tracking(csv_bytes(), limits=Limits(tracking_bytes=10))
    with pytest.raises(InputValidationError, match="Row limit"):
        load_tracking(csv_bytes(), limits=Limits(max_rows=2))
    with pytest.raises(InputValidationError, match="duplicate canonical"):
        load_tracking(csv_bytes(aux=[1, 2, 3]), mapping={"x_px": "aux"})
    ds = load_tracking(csv_bytes(time_s=[100, 101, 102]), metadata={"time_origin_s": 100})
    assert ds.samples.time_s.tolist() == [0, 1, 2]
    assert ds.samples.source_time_s.tolist() == [100, 101, 102]


def dlc_bytes(multiple=False, likelihood=True, indices=None):
    columns = [
        (scorer, part, coord)
        for scorer in (["model_a", "model_b"] if multiple else ["model_a"])
        for part in ["nose", "tail_base"]
        for coord in (["x", "y", "likelihood"] if likelihood else ["x", "y"])
    ]
    data = np.full((3, len(columns)), 0.8)
    table = pd.DataFrame(
        data,
        index=indices,
        columns=pd.MultiIndex.from_tuples(columns, names=["scorer", "bodyparts", "coords"]),
    )
    return table.to_csv().encode()


def test_dlc_three_headers_and_scores():
    ds = read_dlc(dlc_bytes(), fps=20)
    assert ds.samples.keypoint.unique().tolist() == ["nose", "tail_base"]
    assert ds.samples.confidence.eq(0.8).all()
    assert ds.provenance["scorer"] == "model_a"
    assert ds.samples.source_row.tolist() == [4, 5, 6, 4, 5, 6]


def test_dlc_scorer_missing_score_and_image_table():
    with pytest.raises(InputValidationError, match="scorer explicitly"):
        read_dlc(dlc_bytes(multiple=True), fps=10)
    assert (
        read_dlc(dlc_bytes(multiple=True), scorer="model_b", fps=10).provenance["scorer"]
        == "model_b"
    )
    assert read_dlc(dlc_bytes(likelihood=False), fps=10).samples.confidence.isna().all()
    with pytest.raises(UnsupportedFormatError, match="image-label"):
        read_dlc(dlc_bytes(indices=["labeled-data/a/img0.png", "img1.png", "img2.png"]), fps=10)
    with pytest.raises(InputValidationError, match="FPS"):
        read_dlc(dlc_bytes())


def h5_fixture(
    tmp_path, *, layout="standard", dims=True, occupancy=True, scores=True, ambiguous=False
):
    h5py = pytest.importorskip("h5py", reason="SLEAP optional h5py extra is unavailable")
    path = tmp_path / "fixture.analysis.h5"
    nf, nt, nn = (2, 2, 2) if ambiguous else (4, 2, 3)
    # Sentinel uses separate powers so every axis change is apparent.
    xy = np.empty((nf, nt, nn, 2))
    for f in range(nf):
        for t in range(nt):
            for n in range(nn):
                xy[f, t, n] = [1000 * f + 100 * t + 10 * n + 1, 1000 * f + 100 * t + 10 * n + 2]
    axes = {
        "standard": {
            "tracks": ["frame", "track", "node", "xy"],
            "point_scores": ["frame", "track", "node"],
            "instance_scores": ["frame", "track"],
        },
        "matlab": {
            "tracks": ["track", "xy", "node", "frame"],
            "point_scores": ["track", "node", "frame"],
            "instance_scores": ["track", "frame"],
        },
    }
    with h5py.File(path, "w") as h5:
        h5["node_names"] = [f"node_{i}".encode() for i in range(nn)]
        h5["track_names"] = [f"animal_{i}".encode() for i in range(nt)]
        arrays = {
            "tracks": xy if layout == "standard" else xy.transpose(1, 3, 2, 0),
            "instance_scores": np.full((nf, nt), 0.7)
            if layout == "standard"
            else np.full((nt, nf), 0.7),
        }
        if scores:
            arr = np.full((nf, nt, nn), 0.9)
            arrays["point_scores"] = arr if layout == "standard" else arr.transpose(1, 2, 0)
        for key, arr in arrays.items():
            h5[key] = arr
            if dims:
                h5[key].attrs["dims"] = json.dumps(axes[layout][key])
        if occupancy:
            occ = np.ones((nf, nt), dtype=np.uint8)
            occ[-1, -1] = 0
            h5["track_occupancy"] = occ
            if dims:
                h5["track_occupancy"].attrs["dims"] = json.dumps(["frame", "track"])
    return path, xy


@pytest.mark.poseio
@pytest.mark.parametrize("layout", ["standard", "matlab"])
def test_sleap_axes_sentinels_occupancy_scores(tmp_path, layout):
    path, xy = h5_fixture(tmp_path, layout=layout)
    ds = read_sleap(path, fps=10, identity_confirmed=True)
    row = ds.samples.query("frame == 2 and animal_id == 'animal_1' and keypoint == 'node_2'").iloc[
        0
    ]
    assert (row.x_px, row.y_px) == (2121, 2122)
    assert row.confidence == 0.9
    assert row.instance_scores == 0.7
    absent = ds.samples.query("frame == 3 and animal_id == 'animal_1'")
    assert absent.x_px.isna().all()
    assert absent.source_x_px.tolist() == xy[3, 1, :, 0].tolist()
    assert not absent.track_occupied.any()


@pytest.mark.poseio
def test_sleap_legacy_ambiguity_and_missing_scores(tmp_path):
    path, _ = h5_fixture(tmp_path, dims=False, scores=False, occupancy=False, ambiguous=True)
    with pytest.raises(UnsupportedFormatError, match="Ambiguous"):
        read_sleap(path, fps=10, identity_confirmed=True)
    ds = read_sleap(path, fps=10, identity_confirmed=True, layout="standard")
    assert ds.samples.confidence.isna().all()
    assert ds.samples.track_occupied.all()
    assert ds.provenance["occupancy_fallback"]
    with pytest.raises(InputValidationError, match="stable temporal"):
        read_sleap(path, fps=10, layout="standard")
    with pytest.raises(InputValidationError, match="zero-based"):
        read_sleap(path, fps=10, identity_confirmed=True, layout="standard", frame_origin=1)


@pytest.mark.poseio
def test_sleap_limits_timestamps_and_links(tmp_path):
    h5py = pytest.importorskip("h5py", reason="SLEAP optional h5py extra is unavailable")
    path, _ = h5_fixture(tmp_path)
    ds = read_sleap(path, timestamps=[0, 0.1, 0.3, 0.4], identity_confirmed=True)
    assert ds.samples.time_s.unique().tolist() == [0, 0.1, 0.3, 0.4]
    with pytest.raises(InputValidationError, match="limit"):
        read_sleap(path, fps=10, identity_confirmed=True, limits=Limits(max_rows=3))
    with h5py.File(path, "a") as h5:
        del h5["tracks"]
        h5["tracks"] = h5py.ExternalLink("secret.h5", "/data")
    with pytest.raises(UnsupportedFormatError, match="links"):
        read_sleap(path, fps=10, identity_confirmed=True)
