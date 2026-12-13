# Local execution and delivery evidence

Verification took place on Windows 11 x64 with CPython 3.13.2, across 12–13 December 2026 (Asia/Calcutta). Python 3.11 and Linux are declared targets with CI configuration, not locally verified platforms. No hosted CI run or real-animal validation was performed.

## Environment and quality gates

The project `.venv` was created using an existing Python 3.13.2 interpreter. `python -m pip install -e '.[dev,poseio,video,ml]'` completed successfully after the initial sandbox network denial was approved. No system-wide package installation was performed. Installed versions are pinned in `constraints-windows-py313-all.txt`; this file excludes unrelated global packages.

The following gates were executed using `.\.venv\Scripts\python.exe` and observed to exit 0:

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m build
.\.venv\Scripts\python.exe -m abil doctor
```

Ruff preserves the user-supplied master specification verbatim; only that external specification is excluded from formatting. Project code and documentation remain checked. Build produced both `dist/animal_behavior_intelligence_lab-0.1.0.tar.gz` and its `py3-none-any.whl`; build log is `outputs/build-final.log`. Doctor's actual environment output is `outputs/doctor-final.json`.

Scientific testing began with **31 passing tests**. The first consolidated suite passed **103**, then **107**, then **110** as additional CLI, uniform-smoothing, score-policy and selection checks were added. No scientific expectations were removed or weakened. The final complete run passed **111 tests in 78.29 seconds, zero failures and zero skips**, exit 0 (`outputs/pytest-all-current.xml`). Optional-marker verification separately passed **12 tests**, with 95 other tests deselected at that point (`outputs/pytest-extras.xml`).

```powershell
.\.venv\Scripts\python.exe -m pytest -q --basetemp .pytest-all-current --junitxml=outputs/pytest-all-current.xml
.\.venv\Scripts\python.exe -m pytest -q -m 'poseio or video or ml' --basetemp .pytest-extras-final --junitxml=outputs/pytest-extras.xml
.\.venv-core\Scripts\python.exe -m pytest -q --basetemp .pytest-core-final -o cache_dir=.abil/pytest-core-cache --junitxml=outputs/pytest-core.xml
```

Tests use project-owned temporary paths because the machine's global pytest temporary directory had access-denied errors. The original pytest cache also had an ACL error, so the configured cache now lives in `.abil/pytest-cache`. This changes temporary storage, not assertions or test selection.

## Executed complete application workflows

These exact fresh-output commands completed successfully (exit 0):

```powershell
.\.venv\Scripts\python.exe -m abil demo --output data/verified-demo --seed 42
.\.venv\Scripts\python.exe -m abil validate --input data/verified-demo/tracking.csv --metadata data/verified-demo/metadata.json
.\.venv\Scripts\python.exe -m abil analyze --input data/verified-demo/tracking.csv --metadata data/verified-demo/metadata.json --config configs/demo.yaml --output outputs/verified-demo
.\.venv\Scripts\python.exe -m abil sensitivity --input data/verified-demo/tracking.csv --metadata data/verified-demo/metadata.json --truth data/verified-demo/ground_truth.csv --config configs/demo.yaml --output outputs/verified-sensitivity
```

Logs are `outputs/validate-final.log`, `analyze-final.log`, and `sensitivity-final.log`. Analysis identity is `1012823f82100de04b63b2aaf6e049a981d132ee12caaf04cec965736c7f8c19`. The independent repeat reproduced the earlier CLI identity and numerical output. Primary deliverables:

- `data/verified-demo/`: corrupted tracking, separate truth, metadata, corruption log, demo configuration.
- `outputs/verified-demo/report.html`: standalone HTML, approximately 5.4 MB.
- `outputs/verified-demo/bundle.zip`: approximately 1.9 MB; seven required artifacts.
- `outputs/verified-demo/manifest.json`: source identities, policy, versions and output checksums.
- `outputs/verified-sensitivity/`: all 18 settings, results, common-support summary and standalone plot.

Earlier `outputs/demo-run` remains preserved; after the permission profile changed, some earlier sandbox-created artifacts were unreadable. The accessible verified paths above were independently regenerated, without changing ACLs or using another access mechanism to bypass the denial.

Actual metrics and their interpretation are in [example_results.md](example_results.md). Hand-calculated tests verify line/calibration, irregular speed and acceleration, missing/interpolated support, stationary heading, sampled circle chords, wrapped angles, weighted dwell, final endpoint entry, all-invalid input, boundary resets and state duration accounting.

## Optional workflows

All optional extras installed and their marked tests executed. DLC/SLEAP integration uses constructed format fixtures; there was no supplied actual upstream export. Video exercised transform/frame-offset checks independently of codecs and a real MJPG encode/decode roundtrip.

```powershell
.\.venv\Scripts\python.exe scripts/verify_video.py --output outputs/video-example
.\.venv\Scripts\python.exe -m abil video-info --input outputs/video-example/source.avi
.\.venv\Scripts\python.exe -m abil overlay --video outputs/video-example/source.avi --analysis outputs/video-example/analysis --alignment outputs/video-example/alignment.json --output outputs/video-example/annotated.avi --codec MJPG
```

The first overlay CLI attempt exited 1 because its progress callback expected a fraction while the video service supplied completed/total frames. The partial newly owned video was removed by failure cleanup. The callback was repaired and regression-tested through the CLI. The corrected command exited 0 and verified **30 frames written and redecoded, 640×480, 10 FPS**, with a checksum/alignment sidecar. Video hashing now streams chunks rather than reading a full video into memory.

[ml_verification.md](ml_verification.md) records all five executed ML commands and their outputs. Six synthetic groups produced 72 feature windows and 72 predictions. Grouped folds were disjoint. These results demonstrate the workflow only; they are not human-validated accuracy.

## Installed wheel without optional extras

A separate `.venv-core` was created and the built wheel plus pytest installed using the Windows constraints. It was not an editable install. `abil.__file__` resolved to `.venv-core/Lib/site-packages/abil/__init__.py`. The package was exercised from `%TEMP%/abil-wheel-check-20261213`, outside the repository.

Core imports, bundled demo/default resources, pipeline computation, `python -m abil --help`, and `python -m abil doctor` succeeded with h5py, cv2, sklearn and joblib all absent. The independent core demo measured 2196.9222577315227 px over 58.13333333333334 s (in-memory generation differs from CSV rereading only at floating-point rounding). Missing optional features were reported as unavailable, not broken core. The full core-only collection finished with **99 passed, 12 skipped in 53.21 seconds**, exit 0. All skips require the deliberately absent optional packages; test modules remained collectable.

## UI and operational boundaries

`python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501 --server.headless=true` launched and logged its local URL. Entry-point Streamlit AppTest exercises demo loading, all primary navigation, setting changes and stale exports, invalid configuration, sensitivity, session isolation, report preparation and optional synthetic ML.

Live in-app browser checks loaded the demo, ran analysis, displayed expected metrics and trajectory/figure controls, and reached “Report bundle prepared and validated.” Desktop and narrow viewports were inspected and the temporary viewport override reset. This is a basic visual check, not exhaustive browser compatibility. No screenshot file is claimed.

The real browser download attempt was **blocked by the browser permission gate**: it reported declined authority for downloading from the local site. The action was not retried through another browser or download mechanism. Actual browser file-picker upload and video playback remain **not inspected**. Artifact generation and ZIP integrity are tested locally, which is distinct from browser download verification.

`docker version` found the Docker client but could not connect to the local Docker Desktop Linux engine named pipe. Local Docker execution remains unavailable. During the authorized publication extension, [hosted CI](https://github.com/Abhi190702/animal-behavior-intelligence-lab/actions/runs/49076560550) successfully built the Docker image, ran `abil doctor` inside it and started the dashboard with a passing HTTP health check. The Windows/Linux and Python 3.11/3.13 core matrix, optional tests and a 36-analysis study smoke run also passed. Compose binds `127.0.0.1:8501`.

## Publication extension

The 100-replicate protocol, execution evidence, paper and data card live in `research/`. [Publication status](../PUBLICATION_STATUS.md) tracks the final result, release and deployment checks. Study uncertainty is calculated across simulation noise realizations, not frames or animals. New statistical tests verify reproducible bootstrap intervals, finite-input enforcement, expected means, retained interpolation-off groups and duplicate-seed rejection.
