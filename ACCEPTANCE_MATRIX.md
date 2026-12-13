# Acceptance matrix — verified delivery

Evidence comes from actual local execution on Windows 11 x64 / CPython 3.13.2. See docs/verification.md for commands, repairs and boundaries. No required scientific test was skipped in the all-extras environment.

| Requirement | Implementation | Actual evidence | Status / limitation |
|---|---|---|---|
| §0 Inspection and stable specification | Master prompt and build records | Full 712-line read; empty project inspected; parent Desktop Git untouched | passed |
| §3 Package and dependency isolation | pyproject.toml, src/abil, defaults | pip install/check, build, installed wheel smoke check | passed on Windows 3.13.2 |
| §3 Tested constraints | constraints-windows-py313-all.txt | Isolated resolver installation and pip freeze | passed; not universal lock |
| §4 One pure shared pipeline | pipeline.run_analysis, AnalysisResult | nonmutation/determinism tests; CLI/UI/experiments/ML use same path | passed |
| §5 Numeric/schema/time validation | schemas.py, io/canonical.py | malformed/duplicate/order/frame-time disagreement/disjoint-track fixtures | passed |
| §5 Source rows, frames, confidence, metadata | RecordingMetadata and normalization | BOM/mapping/origin/auxiliary-field/missing-score fixtures | passed; incomplete provenance remains unknown |
| §6 Coordinate preview without timing | preview_tracking, Data page | preview works; analysis refuses absent timestamps/FPS | passed at service level |
| §6 DLC single-animal CSV | io/dlc.py | constructed three-header/scorer/score/image-table tests | passed for documented schema |
| §6 SLEAP Analysis HDF5 | io/sleap.py | four marked axis-sentinel/legacy/occupancy/limits/link tests | passed for documented schema |
| Actual upstream DLC/SLEAP export | adapter integration boundary | no upstream recording supplied | not run; constructed fixtures only |
| §7 Half-open intervals and support | pipeline.py | line/irregular/lone/missing-row/all-invalid fixtures | passed |
| §7 Hard gaps, observed vs processed coverage | segments and preprocessing | missing/long gap/subsampling/interpolation tests | passed |
| §8 Explicit recording/animal/point selection | Selection and pipeline._select | ambiguity rejection and explicit nose selection | passed |
| §8 Confidence and overlapping flags | preprocessing | equality, missing-required score, nonfinite fixtures | passed |
| §8 Conservative spikes | unchanged candidate snapshot | isolated spike preserves neighbors; sustained jumps split support | passed |
| §8 Time-based interpolation | preprocessing | uneven times, no extrapolation/hard-gap bridging, explicit outlier option | passed |
| §8 Median/Savitzky–Golay | preprocessing | irregular median, irregular SavGol refusal, uniform linear fixture, short segments and gaps | passed |
| §9 Kinematics and unit contract | pipeline._kinematics | all required line/calibration/irregular/stationary/circle/wrapped-angle answers | passed |
| §9 Calibration and unit consistency | Calibration and AnalysisConfig | positive factor, invalid scale and threshold-unit tests | passed |
| §10 Spatial geometry, dwell, transitions | analysis/spatial.py | weighted A/B dwell, final endpoint entry, boundaries/outside/all-invalid/gaps | passed |
| §11 States/bouts/denominators | analysis/states.py | hysteresis equality, negative angular magnitude, short-bout abstention, duration totals | passed |
| §12 Deterministic separate truth | demo | 5400-row fixture, corruption log, seeds 42/123/456 | passed |
| §13 Bounded sensitivity | experiments | real 18-setting CLI run; grid-cap and coverage tests | passed |
| §13 Matched truth and shared support | experiments | independent matched-interval errors, zero truth bias, empty intersection | passed; no real-data accuracy claim |
| §14 Annotations and clipped windows | ml/workflow.py | irregular interval split, contradictions/unions, coverage/dominance/zero support | passed |
| §14 Predictors and grouped evaluation | feature schema and sklearn Pipeline | IDs/labels excluded; group disjointness, one group, missing classes, subject IDs | passed |
| §14 Registry and prediction compatibility | shared .abil/models | checksum/path rejection, feature-order and unit mismatch tests | passed; registered models remain trusted executable code |
| §14 Full supervised workflow | ML CLI and UI | 6 synthetic recordings, 72 windows, grouped evaluation and prediction; AppTest | passed on simulated labels only |
| §15 Video inspection and transforms | io/video.py, Data page | actual MJPG frame decode; coordinate/offset tests independent of codec | passed for installed codec |
| §15 Export from completed analysis | export_overlay and CLI | 30-frame pipeline example redecoded at 640×480, 10 FPS; CLI progress regression | passed for MJPG AVI |
| Browser video playback | optional video display | no playback inspection | not run; local decode is distinct |
| §16 Five pages plus help | ui/app.py and app.py | entry-point AppTest loading/navigation/invalid settings/sensitivity/ML | passed |
| §16 Staleness and displayed export | request identity/session state | settings disable exports; rerun changes ID; export matches snapshot | passed |
| §16 Session isolation/reset | ui/services.py | separate results/workspaces, owned cleanup and unsafe-path tests | passed |
| §16 Gap-aware bounded figures | visualization/figures.py | line-break/many-segment tests and live metrics/trajectory inspection | passed; basic visual inspection only |
| §17 HTML/CSV/JSON/ZIP artifacts | reporting | reread/checksums/ZIP integrity, one embedded Plotly bundle, strict JSON | passed |
| §17 Hostile text and formula safety | serialization and figure escaping | closing-script title, formula strings and genuine negative numeric tests | passed |
| §17 Atomic preparation/overwrite | export_result | directory-independent identity and unrelated-file refusal | passed |
| Live browser report preparation | local Streamlit | observed Report bundle prepared and validated | passed |
| Actual browser download | Download complete bundle | download permission gate explicitly denied authority | blocked; no bypass attempted |
| Browser file-picker upload | UI import services | byte/mapping/manifest services tested; picker not used | not run in browser |
| §18 CLI commands and exit codes | cli.py | actual core/ML/video commands; invalid input/YAML/limits/all-invalid tests | passed |
| §19 Complete synchronized defaults | defaults and configs | default/demo/ML consistency tests; installed wheel resources | passed |
| §20 Resource and path limits | Limits/importers/session services | bytes/rows/HDF5 preallocation and uploaded-manifest confinement | passed; caps are not benchmarks |
| §21 Scientific acceptance | test_science and test_importers | independent known answers and invariants | passed |
| §22 Integration and AppTest | test_exports and test_ui | true demo-to-report and supported explicit UI reruns | passed |
| §22 Core without optional packages | .venv-core installed wheel | 99 passed, 12 deliberate optional skips; outside-repository demo/doctor | passed |
| §24 Optional test separation | pytest markers | 12 passed, 95 deselected at separate extras run; no skips | passed |
| §24 Lint/format/pip/build/doctor | quality gate commands | all executed with exit 0; logs/XML in outputs | passed |
| §20/24 Docker build/run | Dockerfile and compose.yaml | hosted run 49076560550 built image, passed container doctor and live HTTP health check | passed in hosted Linux; local engine unavailable |
| §24 Hosted CI | .github/workflows/ci.yml | runs 49076279809 and 49076560550 completed successfully | passed; see PUBLICATION_STATUS.md for final revision |
| Python 3.11 / Linux compatibility | declared targets and CI | hosted Windows/Linux, Python 3.11/3.13 matrix passed | passed on hosted runners |
| §25 Docs and learning deliverables | README/docs/LICENSE/CONTRIBUTING/CITATION | actual examples, methods, limitations and verification records reviewed | passed |
| Native inference/3D/cloud/live cameras/diagnosis | specification boundary | deliberately excluded | outside scope |

Original application delivery: **111 passed, zero failures, zero skips, in 78.29 seconds**, exit 0 (`outputs/pytest-all-current.xml`). Core-only wheel result: **99 passed, 12 deliberate optional skips in 53.21 seconds**, exit 0 (`outputs/pytest-core.xml`). The publication extension adds statistical and artifact verification; see PUBLICATION_STATUS.md for the latest full-suite evidence.

Accessible deliverables: outputs/verified-demo/report.html, bundle.zip and manifest.json; outputs/verified-sensitivity; outputs/video-example; outputs/ml-example-verified. No real-animal biological validation is claimed.

## Authorized publication extension

| Requirement | Actual evidence | Status |
|---|---|---|
| Isolated public GitHub repository | Abhi190702/animal-behavior-intelligence-lab; source pushed on codex/publication; parent Desktop Git unchanged | passed |
| Large generated sample dataset | 100 noise realizations, 540,000 observation rows plus 540,000 truth rows; ZIP 32,957,930 bytes, stored SHA-256 verified | passed; one fixed trajectory, not animal diversity |
| Complete prespecified experiment | 1,800 configurations, 100 checkpoints, source hashes, 144 aggregate metric rows and paired bootstrap contrasts | passed |
| Research paper and explanation | five-page revision-2 PDF, Markdown/HTML, figures, references, data card and plain-language guide; all rendered pages visually reviewed | passed; technical manuscript, not peer reviewed |
| Local application and statistical tests | final 117 passed, no failures/errors/skips, 211.15 s | passed |
| Publication integrity | 21 artifact hashes, expected seed/settings/support bounds, 16 local links; Git-blob hashes matched too | passed |
| Hosted verification on published study commit | CI run 49077627809; Windows/Linux 3.11/3.13, extras, study smoke/artifact audit and Docker health | passed |
| Public result website | Pages run 49077627771; six public resources returned HTTP 200 and matched local hashes | passed |
| Versioned release | v0.1.0 public prerelease; all five uploaded asset sizes and stored digests verified | passed |

See PUBLICATION_STATUS.md and docs/publication_verification.json for URLs, exact hashes and remaining boundaries.
