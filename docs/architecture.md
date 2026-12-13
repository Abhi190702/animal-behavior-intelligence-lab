# Architecture and data flow

`io.load_tracking` dispatches canonical CSV, DLC prediction CSV or SLEAP Analysis HDF5 into `TrackingDataset`. `schemas.validate_samples` performs vectorized numeric, identifier and timing checks. Source columns and provenance are retained. `AnalysisConfig` is a strict nested Pydantic model; safe YAML rejects unknown keys.

`pipeline.run_analysis(dataset, config)` selects one recording, one animal and one landmark, copies inputs, resolves timing, applies quality/preprocessing, creates intervals and computes all measurements. `analysis/spatial.py` and `analysis/states.py` assign geometry and heuristic labels. `AnalysisResult` contains the only authoritative values used in exports and dashboard metrics.

CLI commands in `cli.py`, Streamlit in `ui/app.py`, sensitivity in `experiments`, and supervised features in `ml/workflow.py` all call that pipeline. Reports and visualization consume results; they do not recompute movement totals. Dataset fingerprints plus resolved settings, package version and schema produce a deterministic identity. Export timestamps and output directories are excluded.

`demo.make_demo` produces independent corrupted observations and clean truth. Truth is only consumed by explicit sensitivity comparisons. The default UI analyzes observations. Optional imports occur at feature boundaries, keeping core startup independent of h5py, OpenCV, scikit-learn and joblib.

Session state holds private inputs and computed snapshots. Managed UUID paths avoid uploaded filename collisions and traversal. Reset cleans only owned session resources. Model training/prediction uses a separate explicitly trusted local registry shared by CLI and UI. Raw private videos are never automatically bundled.
