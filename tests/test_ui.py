"""Entry-point AppTest workflows; upload/download byte interactions tested as services.

AppTest 1.68 supports explicit reruns and session-state injection. Native browser
file picking and actual browser download are not asserted by these tests.
"""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from abil.errors import InputValidationError
from abil.ui.services import (
    prepare_collection_upload,
    reset_workspace,
    save_upload,
    session_workspace,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def app():
    at = AppTest.from_file(ROOT / "app.py", default_timeout=60).run()
    yield at
    try:
        path = at.session_state["workspace"]
    except KeyError:
        return
    if Path(path).exists():
        reset_workspace(path)


def assert_clean(app):
    assert not app.exception, [item.message for item in app.exception]


def test_demo_navigation_parameter_change_staleness_and_export(app):
    assert_clean(app)
    assert app.button(key="run_analysis").disabled
    app.button(key="load_demo").click().run()
    assert_clean(app)
    assert app.session_state["dataset"].metadata.source_type == "synthetic"
    app.button(key="run_analysis").click().run()
    assert_clean(app)
    original_id = app.session_state["result"].analysis_id
    for page in ["Quality", "Analysis", "Methodology & help", "Export"]:
        app.radio(key="page").set_value(page).run()
        assert_clean(app)
    app.button(key="prepare_export").click().run()
    assert_clean(app)
    output = Path(app.session_state["export_path"])
    assert (output / "bundle.zip").is_file()
    assert app.get("download_button")
    app.number_input(key="score_threshold").set_value(0.95).run()
    assert_clean(app)
    assert app.button(key="prepare_export").disabled
    assert any("stale" in caption.value.lower() for caption in app.caption)
    app.button(key="run_analysis").click().run()
    assert_clean(app)
    assert app.session_state["result"].analysis_id != original_id
    assert not app.button(key="prepare_export").disabled
    app.button(key="prepare_export").click().run()
    assert_clean(app)
    new_output = Path(app.session_state["export_path"])
    assert new_output != output
    exported = json.loads((new_output / "summary.json").read_text())
    assert exported["analysis_id"] == app.session_state["result"].analysis_id


def test_invalid_configuration_stays_visible_and_does_not_replace_result(app):
    app.button(key="load_demo").click().run()
    app.button(key="run_analysis").click().run()
    prior = app.session_state["result"].analysis_id
    app.radio(key="page").set_value("Quality").run()
    app.text_area(key="advanced_yaml").set_value("confidence:\n  misspelled_threshold: 0.8\n").run()
    app.button(key="apply_advanced").click().run()
    assert_clean(app)
    assert app.error
    assert "Extra inputs" in app.error[0].value
    assert app.session_state["result"].analysis_id == prior


def test_bounded_sensitivity_runs_only_on_action(app):
    app.button(key="load_demo").click().run()
    app.radio(key="page").set_value("Experiments").run()
    assert_clean(app)
    assert "experiment" not in app.session_state
    app.text_input(key="sensitivity_scores").set_value("0.5, 0.95").run()
    app.text_input(key="sensitivity_gaps").set_value("off").run()
    app.text_input(key="sensitivity_windows").set_value("0").run()
    app.button(key="run_sensitivity").click().run()
    assert_clean(app)
    assert len(app.session_state["experiment"].table) == 2


@pytest.mark.ml
def test_synthetic_supervised_ui_uses_public_training_workflow(app):
    pytest.importorskip("sklearn", reason="Optional supervised UI requires the ml extra")
    app.radio(key="page").set_value("Experiments").run()
    app.button(key="ml_demo").click().run()
    assert_clean(app)
    assert Path(app.session_state["ml_collection"]).is_file()
    app.button(key="ml_features").click().run()
    assert_clean(app)
    assert not app.session_state["ml_features_table"].empty
    app.button(key="ml_train").click().run()
    assert_clean(app)
    assert app.session_state["ml_card"]["model_id"]
    app.button(key="ml_predict").click().run()
    assert_clean(app)
    assert not app.session_state["ml_predictions"].empty


def test_session_storage_caps_and_cleanup(tmp_path):
    a = session_workspace(tmp_path / "sessions")
    b = session_workspace(tmp_path / "sessions")
    path = save_upload(a, b"x,y\n1,2\n", "../../private.csv", 100)
    assert path.parent == a
    assert path.name.startswith("upload-")
    with pytest.raises(InputValidationError, match="limit"):
        save_upload(a, b"12345", "tracking.csv", 4)
    reset_workspace(a)
    assert b.is_dir()
    reset_workspace(b)
    with pytest.raises(InputValidationError, match="unowned"):
        reset_workspace(tmp_path)


def test_uploaded_collection_never_reads_manifest_paths(tmp_path):
    workspace = session_workspace(tmp_path / "sessions")
    try:
        manifest = {
            "schema_version": "1.0",
            "recordings": [
                {
                    "recording_id": "r",
                    "tracking_path": "../private.csv",
                    "metadata_path": "m.json",
                    "annotations_path": "a.csv",
                }
            ],
        }
        with pytest.raises(InputValidationError, match="safe"):
            prepare_collection_upload(
                workspace, json.dumps(manifest).encode(), {"m.json": b"{}", "a.csv": b"label\nrest"}
            )
        manifest["recordings"][0]["tracking_path"] = "t.csv"
        path = prepare_collection_upload(
            workspace,
            json.dumps(manifest).encode(),
            {"t.csv": b"x,y\n1,2", "m.json": b"{}", "a.csv": b"label\nrest"},
        )
        resolved = json.loads(path.read_text())["recordings"][0]
        assert all(
            (workspace / resolved[k]).is_file()
            for k in ("tracking_path", "metadata_path", "annotations_path")
        )
    finally:
        reset_workspace(workspace)


def test_sessions_do_not_share_uploaded_results(app):
    app.button(key="load_demo").click().run()
    app.button(key="run_analysis").click().run()
    other = AppTest.from_file(ROOT / "app.py", default_timeout=60).run()
    try:
        assert_clean(other)
        assert "dataset" not in other.session_state
        assert "result" not in other.session_state
        assert other.session_state["workspace"] != app.session_state["workspace"]
    finally:
        reset_workspace(other.session_state["workspace"])
