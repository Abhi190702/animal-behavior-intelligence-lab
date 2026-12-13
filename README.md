# Animal Behavior Intelligence Lab

**Reproducible movement analysis from animal pose predictions.**

ABIL is a local Streamlit research prototype for one selected animal and landmark in a stationary top-down 2D recording. It imports predicted coordinates, measures tracking quality and movement, explores arena occupancy and heuristic states, compares preprocessing settings, and exports reproducible reports. Importing predictions does not run a neural pose estimator.

The complete demo works offline after installation, without a GPU, model, video or external account. Its observations and truth are explicitly synthetic and stored separately. This is not a validated diagnostic or neuroscience instrument.

## Research results and sample data

[Research result site](https://Abhi190702.github.io/animal-behavior-intelligence-lab/) · [Technical manuscript](research/paper.md) · [PDF paper](research/paper.pdf) · [Plain-language explanation](research/UNDERSTANDING_THE_PAPER.md) · [Dataset and release](https://github.com/Abhi190702/animal-behavior-intelligence-lab/releases/tag/v0.1.0)

The publication study evaluates 100 independent noise realizations of **one fixed synthetic trajectory**, with 18 settings per replicate. The dataset contains 540,000 observation rows and 540,000 separate truth rows. These are not real animals or 100 independent motion patterns. See the [fixed protocol](research/PROTOCOL.md) and [actual publication status](PUBLICATION_STATUS.md) before interpreting completion claims.

One complete recording is included in `examples/synthetic-recording`; the full dataset is distributed as a release asset. The public website hosts results and an interactive report. The Streamlit application runs locally and is not hosted by GitHub Pages.

## Install and launch

Python 3.11 or later is the declared target. Development and local checks use **Windows x64 / CPython 3.13.2**. The [initial hosted CI run](https://github.com/Abhi190702/animal-behavior-intelligence-lab/actions/runs/49076279809) passed the Windows/Linux and Python 3.11/3.13 matrix plus optional tests. See PUBLICATION_STATUS.md for final revision evidence. Existing environments should not be reused for installation.

Windows PowerShell, from the repository directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev,poseio,video,ml]'
.\.venv\Scripts\python.exe -m abil doctor
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The interpreter actually used here was `C:\Users\abhij\AppData\Local\Programs\Python\Python313\python.exe`; substitute your own existing interpreter for `python` if needed. No activation or PowerShell policy changes are necessary.

POSIX:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,poseio,video,ml]'
.venv/bin/python -m abil doctor
.venv/bin/python -m streamlit run app.py
```

For the core application alone, install `-e .`; development checks use `-e '.[dev]'`. Optional extras are `poseio` (h5py), `video` (one headless OpenCV distribution), and `ml` (scikit-learn/joblib). They load only at feature boundaries. Never install competing OpenCV distributions together.

To reproduce the complete study and paper, add the `research` extra, then run:

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[dev,poseio,video,ml,research]'
.\.venv\Scripts\python.exe scripts/run_publication_study.py --output outputs/reproduced-study --replicates 100 --workers 4
.\.venv\Scripts\python.exe -m pytest -q --basetemp .pytest-publication --junitxml=outputs/pytest-publication.xml
.\.venv\Scripts\python.exe -m abil demo --output data/verified-demo --seed 42
.\.venv\Scripts\python.exe -m abil analyze --input data/verified-demo/tracking.csv --metadata data/verified-demo/metadata.json --config data/verified-demo/demo.yaml --output outputs/verified-demo
.\.venv\Scripts\python.exe scripts/build_publication.py --study outputs/reproduced-study
```

Use new demo/report output directories if those paths already contain results. On POSIX replace the interpreter path with `.venv/bin/python`. Figure/PDF dependencies are optional and do not affect the core application. Exact paper-rendering versions are in `research/requirements.txt`.

`constraints-windows-py313-all.txt` records resolved packages from this project's isolated Windows 3.13 environment, with all extras and development tools. It is not a universal lock. To reproduce that specific environment, add `-c constraints-windows-py313-all.txt` to installation. Other platforms should resolve compatible packages afresh and run their own checks.

## First workflow

1. Open the local URL printed by Streamlit, normally `http://127.0.0.1:8501`.
2. On **Data**, choose **Load synthetic demo**. Inspect its origin, landmark choices and import preview.
3. Choose **Run analysis**. **Quality** explains rejected and reconstructed data; **Analysis** shows computed movement, occupancy and heuristic states.
4. Change a processing setting. The previous snapshot becomes stale and report downloads are disabled. Run analysis again.
5. On **Experiments**, explicitly run a bounded sensitivity grid. On **Export**, prepare the report and download the HTML or complete ZIP.

The dashboard has five pages plus methodology/help. Results are session-specific; reset affects only that session. A real video without predictions can be inspected but never acquires synthetic coordinates.

## Command-line workflow

Use the virtual-environment Python prefix above in place of `python`. Outputs must be new or empty directories unless the analysis export's explicit `--overwrite` option is selected.

```bash
python -m abil demo --output data/sample/demo --seed 42
python -m abil validate --input data/sample/demo/tracking.csv --metadata data/sample/demo/metadata.json
python -m abil analyze --input data/sample/demo/tracking.csv --metadata data/sample/demo/metadata.json --config configs/demo.yaml --output outputs/demo-run
python -m abil sensitivity --input data/sample/demo/tracking.csv --metadata data/sample/demo/metadata.json --truth data/sample/demo/ground_truth.csv --config configs/demo.yaml --output outputs/sensitivity-run
```

The executed seed-42 demo produced **2196.922258 px** sampled processed path over **58.133333 s** usable support, **58.000000 s** directly observed support, **1.833333 s** unobserved support, and **37.791094 px/s** duration-weighted mean speed. Observation span is **59.966667 s**; nominal playback is 60 s. These are measurements of noisy synthetic observations after the illustrative demo preset, not true travel or real-animal findings. See [example results](docs/example_results.md).

CLI exit codes: `0` success, `2` malformed/invalid user input, `3` unavailable optional dependency, `1` unexpected execution failure. All-invalid but well-formed tracking can successfully export unavailable metrics. `python -m abil --help` and each subcommand's `--help` describe options.

## Bring your own predictions

Canonical CSV has `recording_id,animal_id,keypoint,frame,time_s,x_px,y_px,confidence`. Simple single-track files can use explicit defaults for identifiers; missing confidence stays missing. Supply valid timestamps or a positive known FPS, never an assumed frame rate. Frame numbers refer to source video frames, with explicit one-based/offset normalization when needed. Metadata is strict JSON using `RecordingMetadata`; source/citation/license remain unknown until supplied.

Use `--mapping mapping.json` for an object such as `{"x_px":"centroid_x","y_px":"centroid_y","time_s":"seconds"}`. No ambiguous column-name guessing occurs. Keep auxiliary columns for provenance; they do not automatically enter analysis. Choose `--recording-id`, `--animal`, and `--keypoint` explicitly when needed. Defaults preserve pixels, with outlier rejection, interpolation and smoothing off, and no inferred arena.

```bash
python -m abil analyze --input predictions.csv --format canonical --metadata recording.json --config configs/default.yaml --keypoint center --output outputs/real-run
python -m abil validate --input dlc_predictions.csv --format dlc-csv --fps 30 --scorer YOUR_SCORER
python -m abil validate --input analysis.h5 --format sleap-h5 --fps 30 --layout matlab --identity-confirmed
python -m abil video-info --input recording.mp4
python -m abil overlay --video recording.mp4 --analysis outputs/real-run --alignment alignment.json --output outputs/annotated.mp4
```

The FPS above is an example that must match your acquisition. The SLEAP identity flag is an assertion about known stable tracks, not an identity-repair algorithm. See [exact formats and fixture evidence](docs/supported_formats.md) and [dataset guidance](docs/datasets.md). Video export requires verified same-recording correspondence, explicit transforms and a known constant-rate timing policy. It consumes the exported processed snapshot. Codecs and browser playback vary by machine.

## Capabilities and evidence

| Capability | Implementation and verification |
|---|---|
| Shared CLI/UI/report pipeline | Independent numerical fixtures and demo-to-report integration |
| Quality, confidence, spikes, gaps, smoothing | Known-answer support and boundary tests |
| Calibration, kinematics, spatial dwell, states | Weighted timing, angle, endpoint and threshold tests |
| Five-page dashboard and report bundle | Streamlit AppTest and export integrity checks |
| Sensitivity with matched support | Independent truth/support fixtures; fixed seeds 42, 123, 456 |
| DLC CSV / SLEAP Analysis HDF5 | Constructed format fixtures; no actual upstream animal export supplied |
| Video metadata/frames/overlay | Transform tests and constructed local codec roundtrip |
| Grouped supervised baseline | Synthetic independent recordings; annotation and leakage checks |
| Native pose inference/training, 3D, cloud | Outside version 1 scope |

The definitive statuses, actual test counts and environment limitations are in [ACCEPTANCE_MATRIX.md](ACCEPTANCE_MATRIX.md), [BUILD_STATUS.md](BUILD_STATUS.md), and [verification record](docs/verification.md). Do not interpret a written Dockerfile or CI workflow as an executed build/run.

## Outputs, architecture and learning

Each analysis exports self-contained `report.html`, `processed_samples.csv`, `interval_metrics.csv`, `behavior_bouts.csv`, strict `summary.json`, `config_resolved.json`, `manifest.json`, and `bundle.zip`. Figures embed Plotly locally. Manifests include input and output hashes, resolved policies, software and provenance. No raw private videos are bundled. Exported processed samples are normalized analysis artifacts; do not reapply source frame-origin metadata when reimporting them.

The implementation lives under `src/abil`: typed `config.py`/`schemas.py`, `pipeline.py`, `analysis`, `io`, `demo`, `experiments`, `ml`, `visualization`, `reporting`, and `ui`. `app.py` is a thin repository-root entry point; an installed wheel supports CLI/resources outside the repository, while this app launch requires the checkout.

Read [architecture](docs/architecture.md), [methodology](docs/methodology.md), [exports](docs/exports.md), [ML workflow](docs/ml.md), [learning guide](docs/learning_guide.md), and [limitations](docs/limitations.md). New code is MIT-licensed; external software and data retain their own licenses. See [contributing](CONTRIBUTING.md) and [citation guidance](CITATION.md).
