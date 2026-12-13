# Build status — application complete; publication extension

Updated 13 December 2026, Asia/Calcutta. Target remains the unchanged ABIL_CODEX_MASTER_PROMPT.md v1.0. No unrelated Desktop work or parent Git state was modified.

The user subsequently authorized public GitHub publication under Abhi190702, a larger synthetic study and a research manuscript. This extension is complete: a project-local repository, public result site and v0.1.0 release are published; 100 noise realizations / 1,800 configurations completed; five-page revised paper and explanatory guide delivered. Final local tests: 117 passed. Published commit d72839a passed hosted CI (49077627809), including Windows/Linux 3.11/3.13, optional features, Docker build/health and study/artifact checks. Pages deployed (49077627771); six public files and all five release asset hashes verified. PUBLICATION_STATUS.md and docs/publication_verification.json hold the current continuation/evidence record; the original local-delivery record below remains historical evidence.

## Milestones and observed evidence

1. Package and vertical slice: completed. Existing Python 3.13.2 selected; isolated .venv with core/dev/extras installed. Canonical ingestion, demo generation, shared pipeline, CLI validation/analysis and standalone report executed successfully.
2. Scientific analysis: completed. Independent known answers for all required fixtures passed; interpolation, confidence, outlier, smoothing, geometry, calibration and heuristic-state boundaries tested.
3. Dashboard and exports: completed. Five pages and help, explicit analysis, stale result protection, session isolation and download preparation pass entry-point AppTest. HTML/CSV/JSON/ZIP exports reread and validated. Live browser demo/analysis/report preparation inspected.
4. Adapters and video: completed for narrow documented contracts. Constructed DLC/SLEAP fixtures and actual local MJPG encode/decode tested. CLI overlay repaired after a progress-callback mismatch and verified with a 30-frame pipeline-derived example.
5. Sensitivity and ML: completed. 18 sensitivity settings executed with matched truth and shared support. Six independent synthetic ML recordings, 72 windows and public feature/train/evaluate/predict workflows executed. See docs/ml_verification.md.
6. Delivery verification: completed for available local capabilities. 111 tests passed, zero skips/failures (78.29 s). Fresh core-only wheel: 99 passed, 12 expected optional skips (53.21 s). Separate extras: 12 passed. Ruff check/format, pip check, build and doctor exit 0. Built wheel imports and runs demo/resources/CLI outside repository with all four optional packages absent.

## Current accessible artifacts

- data/verified-demo: observations, separate truth, metadata, corruption events and preset.
- outputs/verified-demo/report.html, bundle.zip, manifest.json and required CSV/JSON tables.
- outputs/verified-sensitivity: 18 configurations, result table, summary and standalone plot.
- outputs/video-example: source.avi, annotated.avi, alignment and verified export/sidecar.
- outputs/ml-example-verified: generated collection, 72 feature rows, grouped evaluation/model card and 72 predictions.
- dist: source archive and wheel.
- outputs/pytest-all-current.xml, pytest-core.xml, pytest-extras.xml, build-final.log, doctor-final.json, validate-final.log, analyze-final.log and sensitivity-final.log.

Actual demo: path 2196.9222577315236 px; weighted mean speed 37.791093882996385 px/s; usable 58.13333333333334 s; directly observed 58.00000000000001 s; unobserved 1.8333333333333321 s; span 59.96666666666667 s. CLI analysis identity 1012823f82100de04b63b2aaf6e049a981d132ee12caaf04cec965736c7f8c19.

## Repaired execution issues

- Initial sandbox network denial: approved pip retry succeeded; no system-wide installation.
- Premature initial pytest before editable install: import failed, then succeeded after installation.
- Global pytest Temp and original cache ACL errors: switched to project-owned temporary/cache directories, without changing ACLs or weakening tests.
- JSON configuration fixture compared a JSON array with Python tuple: corrected comparison through typed AnalysisConfig, preserving geometry values.
- Video CLI progress accepted one argument instead of completed/total: fixed and regression-tested via actual CLI codec export.
- Invalid YAML and malformed sensitivity gaps now produce input errors; configured import caps applied before parsing.
- Some artifacts created under the initial sandbox became unreadable after permissions changed. Preserved them and regenerated independent synthetic examples into the verified paths above; did not bypass access controls.

## Remaining verification boundaries

- Browser Download complete bundle was denied by the browser permission gate. No workaround attempted. Local export generation and integrity pass; actual browser download remains blocked.
- Browser file-picker interaction and video playback not inspected. Basic desktop/narrow visual inspection is not exhaustive compatibility testing.
- Docker client installed but Docker Desktop Linux engine pipe absent; image build/run blocked. Dockerfile and loopback compose supplied.
- Hosted CI not run. Python 3.11/Linux are intended targets, not locally verified; Windows 3.13.2 is tested.
- DLC/SLEAP tests are constructed fixtures, not actual upstream animal exports. No real-animal or human-label biological validation claimed.
- Native pose inference/training, multi-animal identity repair, 3D, cloud and diagnoses are outside scope.

## Continuation and operation

The implementation is complete within available capabilities. Read ACCEPTANCE_MATRIX.md and docs/verification.md before changing claims. Preserve existing outputs and use a new output directory for further runs. Launch with .\.venv\Scripts\python.exe -m streamlit run app.py from this checkout. The temporary verification server was stopped; no listener remained on port 8501. No standing automation was created.

Final artifact audit reread the test XML: 111/0/0/0 tests/failures/errors/skips for full extras; 111/0/0/12 for core-only; 12/0/0/0 for the separate optional suite. Report checksums, ZIP membership/integrity and documentation relative links were rechecked successfully. The final documentation-inclusive source archive and wheel build exited 0.

No pending code fixes or required failing tests remain. Re-run only checks affected by future changes. Optional browser/Docker/upstream-real-data verification must not be reported as complete until actually performed.
