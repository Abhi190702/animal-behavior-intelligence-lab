# Codex master build specification: Animal Behavior Intelligence Lab

Build specification version: 1.0. Prepared 12 December 2026.

This document is a complete implementation request. It contains product requirements, scientific definitions, engineering contracts, verification requirements, and completion criteria. Read the entire document before implementing. Do not depend on access to an earlier conversation.

## 0. Your assignment and execution rules

Act as the engineer responsible for delivering a working, understandable, tested scientific software project. Build **Animal Behavior Intelligence Lab (ABIL)** in the current project workspace.

The user is a student with intermediate Python experience and an interest in AI. The project should be suitable for a public learning portfolio and later research collaboration. It must be understandable enough for its owner to explain the calculations and limitations.

This request authorizes ordinary reversible development inside the project: inspect files, create and modify project code, create a project virtual environment, install necessary project dependencies when permitted, run local commands and tests, and repair problems you discover. Observe the environment's permissions and applicable repository instructions. Preserve unrelated user work and existing secrets. Do not bypass access controls, weaken security settings, rewrite existing guidance to manufacture authorization, or install system-wide software without an independently authorized need. External publication, paid services, account creation, and uploading user datasets are outside this request.

Work through the whole specification. Do not stop after writing a plan, scaffolding folders, generating screenshots, or implementing the first phase. Make reasonable reversible implementation decisions and record them. Ask a question only if a missing fact genuinely blocks safe progress and cannot be resolved by the explicit defaults here. No GPU, external account, real video, or private dataset is needed for the mandatory demonstration.

Use this implementation loop: inspect, implement a coherent increment, run relevant checks, diagnose failures, repair them, and update progress. Then proceed to the next increment. If agent delegation is available, use it for independent reviews or modules after agreeing on shared interfaces. Avoid concurrent edits to the same files.

Create `BUILD_PLAN.md`, `BUILD_STATUS.md`, and `ACCEPTANCE_MATRIX.md`. These are ordinary project documents, not overrides of repository policies. Keep the plan concise, the status current, and the matrix traceable to evidence. Preserve this specification as the target; do not delete or weaken requirements to obtain a green status. If the session is interrupted, make it possible to resume from those files without starting again.

Do not fabricate executed commands, passing tests, screenshots, software support, published datasets, research results, or model accuracy. If a resource is unavailable, finish everything independent of it and describe the exact blocked capability. A genuine blocker must remain visibly blocked rather than being reported as complete.

## 1. Product purpose and completion boundary

Build a polished local research application for importing animal pose predictions, checking their quality, quantifying movement, exploring spatial occupancy and heuristic movement states, investigating preprocessing sensitivity, and exporting reproducible results.

The primary use case is **one tracked animal in a stationary, top-down, two-dimensional recording**. Preserve multiple recording, animal, and landmark identifiers in the schema, but require selection of one recording, animal, and analysis point for a single analysis. A batch or ML workflow may process separate recordings independently. Do not silently merge tracks, animals, recordings, or coordinate systems.

Use the subtitle **“Reproducible movement analysis from animal pose predictions.”** The product may import outputs of AI pose estimators. Do not imply that importing predictions is the same as running a neural model in this application.

### 1.1 Required complete core

- Deterministic synthetic examples with separately stored ground truth and corrupted observations.
- Canonical CSV ingestion and explicit column mapping.
- Data and time validation, quality flags, confidence filtering, conservative outlier handling, short-gap interpolation, and segment-aware smoothing.
- Precisely defined kinematics, rectangular-arena occupancy, and interpretable movement-state classification.
- Interactive Streamlit interface and a command-line interface using the same analysis pipeline.
- A parameter-sensitivity experiment with coverage-aware comparisons.
- CSV, JSON, self-contained HTML, and ZIP exports with reproducibility metadata.
- Automated scientific tests, pipeline integration tests, and UI workflow tests.
- Documentation, local setup instructions, meaningful example outputs, and an accurate capability matrix.

### 1.2 Required implementations with optional installation extras

Implement these features, but isolate their dependencies so the core starts without them:

- SLEAP Analysis HDF5 import using a narrow verified format contract.
- DeepLabCut single-animal prediction CSV import; this should normally need only core dependencies.
- Local video metadata inspection, frame inspection, and annotated-video export when the installed codecs support the operation.
- A small supervised-learning workflow using externally supplied annotations, plus a clearly synthetic workflow demonstration.

Try to install and test these extras in the permitted development environment. If installation or a codec is unavailable, report the affected tests separately. Optional installation does not mean permission to leave the implementation as a placeholder.

### 1.3 Outside the required first version

Native SLEAP/DeepLabCut model training or inference, downloading model weights, arbitrary multi-animal identity tracking, 3D reconstruction, perspective correction, social-behavior inference, live camera streaming, a cloud backend, accounts, billing, and public deployment are extensions. Do not let them delay the required product. Native inference may be added only after the core passes, when a documented compatible runtime, a real model, representative data, and a meaningful test are available.

This is a well-tested research prototype. Do not describe it as clinically validated, a validated neuroscience instrument, or production-certified software.

## 2. The first experience must work

A new user should be able to install the package, launch the app, choose **Load synthetic demo**, run the analysis, inspect real computed results, change a processing setting, rerun, and download a complete report bundle without supplying any files or obtaining credentials.

The default demo must remain usable without video codecs, internet access at runtime, a GPU, an external model, or a machine-learning dependency.

A user who uploads a real video without predictions should see video inspection and instructions to import predictions. Do not attach synthetic coordinates to that video, invent tracked landmarks, or show a fake inference progress bar.

Every visible action must either perform the advertised operation or clearly explain the exact unavailable dependency or missing input. Avoid decorative controls with no behavior.

## 3. Environment and dependencies

Prefer Python 3.11. First inspect the actual Python interpreters, existing files, package manager, operating system, and relevant repository instructions. Do not assume the workspace is empty. If another interpreter is used for development, record its exact version and distinguish tested compatibility from intended compatibility.

Use `pyproject.toml` with a conventional `src/` package layout. Choose compatible released versions based on installation and tests, not guessed version numbers. Declare meaningful version constraints and produce a resolver-generated lock or constraints artifact for the tested environment. Record its interpreter, platform, and dependency groups. Do not present a Linux-only frozen environment as a verified universal Windows lock. Do not freeze unrelated global packages.

Recommended dependency responsibilities:

| Group | Dependencies or responsibility |
| --- | --- |
| Core | NumPy, pandas, SciPy, Pydantic, Streamlit, Plotly, PyYAML |
| `dev` extra | pytest, Ruff, package-build tooling; coverage only if useful |
| `poseio` extra | h5py for the specified SLEAP export reader |
| `video` extra | One compatible OpenCV distribution, preferably `opencv-python-headless` for this web UI |
| `ml` extra | scikit-learn and joblib |

Use standard-library argparse for the CLI unless an existing project convention provides a clear reason otherwise. Use pathlib, dataclasses where useful, and importlib resources for bundled defaults. Do not add FastAPI, React, a database, Redis, Celery, Kubernetes, or a second visualization stack for this local prototype.

Do not install competing OpenCV distributions together. Never import optional pose, video, or ML packages at core package import time. Detect them at the feature boundary and show a concrete installation instruction. The core must operate offline after dependencies are installed.

Provide Windows PowerShell and POSIX setup instructions. Show direct virtual-environment Python commands so activation scripts are optional. Do not advise disabling PowerShell security policies merely to run this project.

## 4. Architecture and shared interfaces

Keep scientific computation independent of Streamlit and file writing. Use one central function with the following conceptual contract:

```python
def run_analysis(
    dataset: TrackingDataset,
    config: AnalysisConfig,
) -> AnalysisResult:
    ...
```

The implementation must perform the work; the ellipsis above only illustrates the interface. Inputs must not be mutated in place. Identical inputs and resolved settings should produce identical numerical outputs in the same tested environment.

Importers return the same validated `TrackingDataset`. The CLI, UI, reports, and sensitivity experiment call the shared pipeline. None should maintain a second implementation of distance, speed, duration, or state assignment.

`AnalysisResult` should contain processed samples, intervals, segment identifiers, quality summaries, kinematic summaries, spatial summaries, state labels and bouts, resolved configuration, warnings, units, data provenance, and a deterministic analysis identity. Filesystem timestamps and output paths belong to export metadata rather than the pure numerical calculation.

Organize code by real responsibilities. A reasonable structure is:

| Location | Responsibility |
| --- | --- |
| `app.py` | Thin Streamlit entry point |
| `src/abil/__main__.py`, `cli.py` | CLI entry point and argument handling |
| `src/abil/config.py`, `schemas.py`, `errors.py` | Configuration, data contracts, domain errors |
| `src/abil/pipeline.py` | Shared orchestration of numerical analysis |
| `src/abil/io/` | Canonical CSV, DLC CSV, SLEAP HDF5, and video readers |
| `src/abil/analysis/` | Quality, preprocessing, kinematics, spatial calculations, states |
| `src/abil/demo/` | Seeded synthetic data and truth generation |
| `src/abil/experiments/` | Parameter sensitivity and comparisons |
| `src/abil/ml/` | Annotations, features, grouped evaluation, training, prediction |
| `src/abil/visualization/` | Figures and optional video overlays |
| `src/abil/reporting/` | HTML, tables, manifests, and export bundles |
| `src/abil/ui/` | Pages, session state, controls, and presentation |
| `configs/`, `docs/`, `tests/` | Editable examples, documentation, and tests |

Combine small modules where that improves readability. Avoid creating empty files to match a diagram. Add type hints to public functions, concise scientific docstrings, structured logging, and domain-specific exceptions such as `InputValidationError`, `UnsupportedFormatError`, and `OptionalDependencyError`.

Use Pydantic for configuration and metadata rather than constructing millions of per-row objects. Validate large numerical tables with vectorized checks.

## 5. Canonical data contracts

### 5.1 Pose sample table

Each row describes one landmark observation:

| Field | Contract |
| --- | --- |
| `recording_id` | Nonempty stable string |
| `animal_id` | Nonempty track or subject identifier within the recording |
| `keypoint` | Nonempty landmark name |
| `frame` | Integer, normalized to zero-based source video frame numbering |
| `time_s` | Finite timestamp in seconds, nonnegative after a documented origin mapping |
| `x_px`, `y_px` | Floating coordinates in the declared image coordinate system; missing values permitted |
| `confidence` | Nullable native per-point score, with meaning and scale in metadata |

The unique key is `(recording_id, animal_id, keypoint, frame)`. Reject duplicate keys, conflicting timestamps, infinity in times, nonintegral frame numbers, and malformed numeric tokens. Coordinate NaNs indicate missing observations. Nonfinite coordinates must be flagged and made unusable rather than reaching numerical derivatives.

All landmarks and animals for one source frame must agree on its timestamp. Timestamps must increase strictly within each ordered trajectory. Repeated timestamps across different landmarks at the same frame are normal and must not be rejected as duplicate samples.

Preserve source row and frame information when normalization changes indexing. Permit an explicitly declared one-based source, subtract one, and record it. Never renumber a cropped sequence from frame 1000 to frame zero without recording the offset and time relationship.

If identifiers are absent from a simple single-track CSV, allow documented user-selected defaults. A default label such as `animal_0` is a track label, not evidence of globally stable biological identity.

Missing confidence stays missing; never replace it with 1.0. Preserve source scores and their meaning. Validate source-specific ranges when verified, but do not impose one universal score interpretation on every adapter. An estimator score is not a calibrated probability that a prediction is correct.

Keep unknown columns in retained source data or an explicitly identified auxiliary table. List unmapped fields in the import summary. Do not silently treat them as analyzed variables.

### 5.2 Recording metadata

Include a schema version, source type (`synthetic`, `real`, or `unspecified`), dataset title, recording identifier, optional biological subject identifier, original filenames, optional source URL and citation, license when known, coordinate origin, source image dimensions, frame origin, time origin, timestamp source, optional FPS, and any crop/resize transform.

User-supplied provenance may be incomplete. Label missing source or license information as unknown; do not invent it. Do not automatically download or redistribute a dataset merely because a URL was entered.

Metadata containing a source video path is descriptive. Do not automatically follow arbitrary local paths or remote URLs found inside uploaded files.

### 5.3 Processed samples

Preserve `x_raw_px`, `y_raw_px`, and raw confidence alongside analysis coordinates. Include separate Boolean flags for missing coordinates, absent source row, low confidence, missing confidence, rejected outlier, interpolation, smoothing, and analysis validity. Keep a stable list or enum of rejection reasons.

Flags may overlap. Do not display them as mutually exclusive percentages that must sum to 100%. Distinguish directly observed, accepted data from reconstructed or smoothed positions.

### 5.4 Interval table

Represent time-dependent measurements in a separate interval table. Include recording and animal identifiers, start/end frame, start/end time, midpoint time, duration, segment identifier, validity, interpolation involvement, displacement, speed, tangential acceleration, movement heading, turning angle, angular velocity, zone, and heuristic state.

Export units in metadata and use column names that remain unambiguous. For example, `speed` is acceptable only when its unit is clearly attached in the result schema and exported manifest. Prefer explicit unit-suffixed columns when practical.

## 6. Importers and supported-format boundaries

Implement import preview, row count, identified animals and keypoints, time-source information, warnings, and a small sample table before analysis.

### 6.1 Canonical and mapped CSV

Support UTF-8 CSV with a header. Handle a UTF-8 byte-order mark. Allow explicit column mapping for time, frame, coordinates, score, and identifiers. Do not rely on guessing similarly named columns when ambiguous. A failed numeric parse must identify the field and representative offending rows.

If valid timestamps exist, use them. Otherwise require a finite positive FPS and a documented frame offset. If neither exists, preview coordinates but block time-dependent analysis with a helpful instruction. Do not assume 30 FPS for an uploaded file.

Do not sort inconsistent times silently into a seemingly valid recording. Permit an explicitly selected row-order normalization only when the resulting frame/time relation is unambiguous, and record the operation.

### 6.2 DeepLabCut prediction CSV

Support the verified single-animal CSV structure with `scorer`, `bodyparts`, and `coords` header levels and coordinate fields `x`, `y`, and optional `likelihood`. Select a scorer explicitly if multiple exist. Preserve bodypart names and scores. Require video-frame indices; reject image-label training tables as video predictions.

If multi-animal CSV support is implemented, preserve the `individuals` level and require one animal selection. Unsupported header layouts need a clear message. DLC HDF5 and model inference are outside the guaranteed CSV adapter. Record fixture provenance and avoid claiming testing against actual upstream exports when only constructed fixtures were used.

Reference: https://deeplabcut.github.io/DeepLabCut/dev/main/reference/deeplabcut/utils/conversioncode/

### 6.3 SLEAP Analysis HDF5

Support Analysis HDF5, not arbitrary `.h5` or `.slp` files. Use per-dataset dimension metadata when present. Known coordinate layouts include `(tracks, 2, nodes, frames)` and `(frames, tracks, nodes, 2)`; occupancy uses `(frames, tracks)`. Never blindly transpose every dataset. Validate names and axis lengths, decode strings, preserve point scores, and retain other scores separately. Occupancy false means an absent track. If the occupancy dataset itself is absent, use a documented coordinate-validity fallback or reject that schema; do not silently invalidate every frame. Require a verified time source.

For metadata-free legacy files, accept an explicitly documented layout or require a layout selection; reject unresolved ambiguity. Track slots without established temporal identity must not become claimed animal trajectories. Test axis order with distinct coordinate sentinels. Document which tests use constructed fixtures and which use actual exported files.

Reference: https://io.sleap.ai/latest/formats/analysis_h5/

Maintain `docs/supported_formats.md` listing each exact format, import dependency, supported schema, fixture type, evidence of testing, and known restrictions. Inspect current official documentation before using changing APIs.

## 7. Time, segments, and observation support

This section governs every duration, speed, state, occupancy, and comparison.

For sample times `t[i]`, the corresponding interval is `[t[i], t[i+1])`. Its duration is `dt[i] = t[i+1] - t[i]`, and its midpoint is `(t[i] + t[i+1]) / 2`. The observation span is `t[last] - t[first]`. Do not invent another interval after the final sample.

Video playback duration may differ from the analysis span. Show both with appropriate names. For example, 300 observations at 10 Hz have a 29.9-second first-to-last timestamp span under this convention.

An interval is usable only if both endpoint analysis positions are valid, the samples belong to the same recording/animal/continuous segment, time increases, and there is no unresolved missing-frame or excessive-time-gap condition.

Default expected source frame step is one. Explicitly support a different declared step for deliberately subsampled data. An unexpected frame jump breaks continuity. If a complete frame timeline is recoverable from trustworthy timestamps or FPS, missing rows may be inserted as missing samples; they must not become measured zero coordinates.

Use `max_interval_s` to reject excessive gaps. If it is absent, resolve a visible, recorded default of three times the median positive sample interval when the timeline supports that estimate. Warn that deliberate slow or irregular sampling may require an explicit setting. Do not use this default to excuse unexpected frame gaps.

Every elapsed interval belongs to usable or unobserved support, so `usable_time + unobserved_time = observation_span`. Include invalid intervals in elapsed-time accounting. Distinguish hard continuity boundaries, such as a recording change, unresolved identity, or an excessive gap, from provisional missingness that is eligible for short-gap interpolation. Construct final processed segments after interpolation; they restart after remaining invalidity or a hard boundary. Preserve raw segmentation separately. Plots must break at their applicable boundaries.

Maintain separate **directly observed usable time** and **processed usable time** when interpolation expands support. Never call reconstructed time directly observed coverage. Zero usable duration means rates and movement totals are unavailable, not a measured zero.

For a nonempty timeline with no usable intervals, usable time is zero, unobserved time equals the observation span, path length and speed summaries are unavailable, all elapsed intervals are `Unknown`, and known-zone occupancy fractions are unavailable. Unknown state duration remains measurable. For one sample, the span and all durations are zero, there are no intervals, and every ratio with a zero denominator is unavailable. Export unavailable values as JSON null or empty CSV fields.

## 8. Analysis point and preprocessing

Choose an explicit analysis point. Default to a landmark named `center` only when it exists. Otherwise require selection or use a documented metadata preference. Do not silently substitute nose or tail coordinates during missing intervals.

An optional derived midpoint may use `(nose + tail_base) / 2`, but both landmarks must be valid and the formula must stay fixed across frames. Do not average whichever landmarks happen to be visible. Label this an analysis point rather than a proven center of mass.

Apply preprocessing in this order:

1. Validate schema and the frame/time relationship.
2. Flag missing, nonfinite, and confidence-rejected observations.
3. Detect configured outliers and discontinuities.
4. Interpolate eligible short internal gaps if enabled.
5. Smooth within contiguous usable segments if enabled.
6. Calculate intervals and preserve the provenance of reconstructed positions.

### 8.1 Confidence policy

Enable a clearly named score threshold. Use `score >= threshold` for acceptance. Missing scores follow an explicit policy: allow with an “unscored” flag, or reject when confidence is required. Show that choice. A threshold's meaning is specific to its source; do not compare raw score values as if they were interchangeable across models.

### 8.2 Conservative outlier handling

Provide an optional maximum plausible speed threshold with explicit units. It is a user assumption, not a universal biological constant. Do not silently infer it from the most extreme observed speed.

For an isolated-spike rule, reject sample `i` only when both adjacent candidate speeds exceed the limit while the direct connection from `i-1` to `i+1` is plausible. Require three finite, score-accepted observations with a verified frame/time relationship and no preexisting hard boundary. Calculate candidates from the same prefilter snapshot to avoid cascading order-dependent removal. Flag unresolved discontinuities and split support; do not erase entire sustained trajectories through repeated rejection.

Outlier detection is off for a newly imported real dataset until a threshold is supplied. The synthetic demo may provide a clearly labeled preset. Keep rejected coordinates in the exported raw fields.

### 8.3 Interpolation

Default interpolation to off for new real data. When enabled, use linear interpolation in actual time for eligible internal gaps. Define `max_gap_s` as the elapsed time between the valid observations bounding the gap. Never extrapolate at the beginning or end. Do not interpolate across hard continuity boundaries defined in Section 7. An eligible provisional missing-data break is not itself a hard boundary. Reconstructed adjacent intervals must still satisfy the configured frame and time rules.

Default eligible reasons are missing coordinates, absent rows on a known timeline, and low score. Rejected motion outliers require a separate explicit option. Every reconstructed sample remains flagged; do not fabricate a confidence score for it. Report the count and reconstructed time contribution.

### 8.4 Smoothing

Support `none`, time-window median smoothing, and Savitzky–Golay where applicable. Apply only inside contiguous usable segments. Never fill a long gap through a rolling filter. Preserve raw and pre-smoothed values for comparison.

Use a duration-based median window for irregular sampling. Require approximately uniform intervals for sample-based Savitzky–Golay filtering; otherwise disable that choice with an explanation. Define the regularity tolerance, record the resolved odd window length and polynomial order, and validate against segment length. Leave too-short segments unchanged with a warning. Do not silently resample time.

Smoothing coordinates changes the geometric trajectory. Calculate the main kinematics from the selected processed coordinates. If a speed curve is additionally smoothed for display, label it as display smoothing and do not use it silently for totals.

## 9. Kinematics and unit contract

For each usable interval, with position `p[i]`:

```text
dx[i] = x[i+1] - x[i]
dy[i] = y[i+1] - y[i]
distance[i] = hypot(dx[i], dy[i])
speed[i] = distance[i] / dt[i]
processed_path_length = sum(distance on usable processed intervals)
mean_speed = sum(distance on usable intervals) / sum(dt on usable intervals)
```

The main path result is an estimated path length over usable processed intervals. Report its support and interpolation involvement. Reserve “directly observed” for accepted original observations. The default mean is duration-weighted. Do not substitute an arithmetic mean of interval speeds for irregular sampling. Define the duration-weighted median by sorting usable interval speeds and choosing the first speed whose cumulative duration reaches at least half the total usable duration. If an ordinary sampled median is also provided, name it separately.

Calculate scalar tangential acceleration between adjacent usable interval speeds using their midpoint time separation. The first interval of each segment has no acceleration estimate. Distinguish this from vector acceleration; do not label one as the other.

Use mathematical direction for angles: `theta = atan2(-dy_image, dx_image)` when source y increases downward. Heading is defined only when displacement is strictly positive and speed is strictly greater than the configurable nonnegative `heading_min_speed`. Zero displacement always gives an unavailable heading, including when that threshold is zero. Movement heading is distinct from body orientation. Optional nose-to-tail orientation must have a separate name and sufficient landmarks.

For contiguous usable movement headings, use the principal wrapped difference `atan2(sin(delta_theta), cos(delta_theta))`. Divide by midpoint-time separation to obtain angular velocity. Do not unwrap or differentiate across gaps. Keep radians in computation; convert to degrees only with explicit labels where useful.

Store acceleration and angular velocity calculated from intervals `i-1` and `i` on interval `i`. The first interval of each processed segment has neither estimate. Record this backward interval alignment in methodology.

Report usable duration, unobserved duration, path length, duration-weighted mean speed, median definition, maximum observed interval speed, acceleration summaries, movement heading, turning angle, and angular velocity. Include units and support with each summary.

Compute net displacement and straightness per contiguous segment. Straightness is endpoint displacement divided by segment path length; zero path length gives an unavailable ratio. A whole-record endpoint displacement may be shown separately when endpoints are valid, but must not be divided by a path length missing unobserved sections. Do not claim total true travel over gaps.

### Calibration

Support an explicit positive scalar conversion `cm_per_px = known_length_cm / measured_length_px`. Require both lengths to be finite and positive. Apply calibration consistently before physical derivatives. Never infer scale from assumed animal size or from video dimensions alone.

Retain pixel coordinates and calibration provenance. Without calibration, use pixels, pixels/second, and pixels/second squared. With calibration, use centimeters and corresponding derived units. Thresholds must declare their units. Changing calibration or units must convert compatible thresholds explicitly or require a new choice; never reinterpret the same number silently.

Document the planar-camera and uniform-scale assumption. A scalar factor does not repair lens distortion or perspective.

## 10. Spatial analysis

Implement a rectangular arena defined in the original coordinate system. Arena bounds must be finite, ordered, and valid. The synthetic demo supplies bounds. For a real recording, require user or dataset-supplied arena geometry; do not treat the animal's observed extrema as the arena walls. If geometry is absent, disable only spatial calculations with a clear reason; other supported analyses and report export must still work.

Use a configurable centered rectangle whose width and height are fractions of the arena dimensions. The default center width and height fraction is 0.5. These are demonstration geometry settings, not a validated anxiety test.

Define center as including its boundary, periphery as inside the arena but outside center, and outside-arena as a separate category. Unknown tracking is separate from outside-arena. Allow named nonoverlapping custom rectangles; reject overlap for the first version. Custom-zone mode should also include `unassigned_inside` where necessary and must not double-count default zones.

Use **left-endpoint dwell allocation** for each usable interval: assign its entire duration to the starting point's zone or occupancy bin. State that this is a finite-sampling approximation. Do not add dwell time after the last observation.

Output time by zone, fraction of total usable time, outside time, unknown time, zone-entry counts, and zone-transition counts. Starting in a zone is not an entry. A transition across unknown time is not observed and must not be counted. Reset transition memory at discontinuities.

Count a zone transition when the two endpoint zone labels of a usable interval differ. This includes an entry into the final observed sample's zone, even though no subsequent dwell duration belongs to that sample. Do not derive transitions only from starting-zone dwell labels, which would miss this final endpoint case.

For the first version, allocate interval displacement to its starting zone and label it **“distance attributed to starting zone.”** Do not call it exact distance traveled inside the boundary. Exact geometric splitting can be a later extension.

Provide occupancy heatmaps with elapsed time as the weight, not a count of samples when timing is irregular. The in-arena heatmap divided by all usable time may sum below one if outside observations exist. Show the denominator and outside fraction; offer in-arena normalization only as an explicitly labeled alternative.

Provide trajectory overlays, occupancy heatmaps, zone-duration charts, and zone timelines. Use equal axis scaling and image-coordinate orientation where appropriate. Do not stretch an arena into a misleading shape.

## 11. Heuristic movement states

Implement `Immobile`, `Locomotion`, `Turning`, and `Unknown` as **heuristic movement states**. They are operational definitions, not validated behavioral diagnoses. Do not infer grooming, anxiety, stress, or emotion from these metrics alone.

Assign provisional labels per interval with this priority:

1. Unusable position interval: `Unknown`.
2. Valid speed satisfying the immobility decision: `Immobile`.
3. Otherwise, sufficient angular information and turning threshold met: `Turning`.
4. Otherwise: `Locomotion`.

Missing angular information by itself must not turn otherwise valid locomotion into unknown. Turning requires movement and a defined direction change. Test `abs(angular_velocity) >= turning_threshold` using a nonnegative threshold in radians per second internally; preserve the sign separately for direction plots.

Expose thresholds with units. Support speed hysteresis through an enter-immobility threshold and a larger exit-immobility threshold. On a new segment, start immobile only when speed is at or below the enter threshold; otherwise start moving. While moving, enter immobility when speed is at or below the enter threshold. Once immobile, remain so until speed reaches or exceeds the exit threshold. Reset hysteresis at gaps. If hysteresis is disabled, use one clearly defined comparison.

Support a minimum bout duration in seconds. Group consecutive identical provisional labels within a continuous segment, sum interval durations, and change short nonunknown bouts to `Unknown` with reason `below_minimum_bout_duration`. Use a documented single pass. Do not automatically bridge unknown intervals or repeatedly merge short bouts until an arbitrary result appears.

Report bouts, duration by state, elapsed-time proportions, classified-time proportions where useful, and transitions. Clearly name denominators. Include unknown time. State durations must sum to the observation span, even when classification abstains on otherwise usable positions.

Create a linked ethogram and speed plot, a duration chart, and an observed transition table. Explain the thresholds in the UI and report. Never use these labels as human ground truth for a claim of model validation.

## 12. Deterministic demonstration data

Implement a generator with seed 42 by default. Generate 60 seconds of nominal 30 FPS samples in a 640 by 480 pixel synthetic arena. State explicitly that first-to-last timestamp support is shorter than nominal playback duration by one frame interval. Use `center`, `nose`, and `tail_base` landmarks and one stable synthetic animal.

Create a smooth bounded truth trajectory with several locomotion segments, rests, curved turns, and changes in speed. Keep transitions physically continuous. Use vector-based motion or bounded parametric segments; do not create abrupt jumps by clipping an unconstrained random path at arena walls.

Construct noisy observations separately. Include small measurement noise, a short internal dropout, a longer dropout that the default gap policy will not repair, low-confidence observations, and at least one isolated large outlier with a known location. Preserve a corruption-event log.

Write at least:

- `tracking.csv`: corrupted observations in the canonical schema.
- `ground_truth.csv`: clean positions, never used as a substitute for predictions.
- `metadata.json`: source type, seed, geometry, timestamps, landmark definitions, corruption settings, and provenance.
- A demo configuration that selects an appropriate analysis point and illustrative thresholds.

If video support is available, optionally render a synthetic geometric animal with a prominent `SYNTHETIC DEMO` watermark. Video generation failure must not prevent the tracking demo from working.

Keep synthetic state or motion-regime labels separate from measured features. If ML demonstration data are generated, use multiple independent recordings with different seeds and group IDs. Label all resulting evaluation as a software demonstration on simulated data.

Make truth, observations, quality flags, and final measurements visually distinguishable. Default dashboard metrics must be calculated on observations through the actual pipeline, not copied from the generator's truth.

## 13. Required research feature: preprocessing sensitivity

Implement an experiment answering: **How do confidence filtering, interpolation, and smoothing change measured movement and retained observation time?**

Use the same analysis pipeline for a finite grid of configurations. Provide sensible bounded presets and allow the user to edit them. A starting demo grid may compare confidence thresholds 0.5, 0.8, and 0.95; interpolation off or with a 0.2-second bounding limit; and smoothing off or short/long median windows. These are experiment settings, not biological recommendations.

Cap the initial interactive grid at 36 configurations and show progress. Record every resolved setting. Do not perform a huge search on every Streamlit rerun.

For each configuration record accepted raw samples, missing and rejected counts, directly observed usable time, processed usable time, interpolated count, path length, speed summaries, immobility duration, turning duration, and unknown duration.

For synthetic data with truth, also calculate coordinate RMSE on explicitly matched samples and path-length error against truth **on the identical usable intervals**. Keep full-record truth distance separate. If true distance is zero, show absolute error and leave percentage bias unavailable.

Provide matched-support comparisons across processing configurations, or explicitly state that a shared intersection is empty. Lower RMSE after deleting difficult samples must always be displayed alongside coverage. Do not call lost observation time a successful recovery of movement.

Keep a development seed separate from fixed evaluation seeds, such as 123 and 456. Do not use evaluation truth to select a best configuration and then claim unbiased performance. Present this as a synthetic robustness study, not real-world pose-estimation accuracy.

For real data without independent truth, show sensitivity and coverage only. Do not display an accuracy metric. Export the full configuration-results table, comparison plots, and a short factual experiment summary.

## 14. Optional supervised-learning installation, complete workflow

Implement the workflow under the `ml` extra. It should operate on multiple independently identified recordings and use the same preprocessing and interval definitions as the core.

Define a collection manifest with `schema_version` and a `recordings` array. Each entry maps `recording_id` to `tracking_path`, `metadata_path`, `annotations_path`, and optional globally stable `subject_id`. CLI paths resolve relative to the manifest directory and must refer to user-selected input files. The UI must support a prepared collection in the managed workspace or a manifest plus the complete set of uploaded constituent files, resolving those names only inside that session's workspace. Do not follow arbitrary paths from an uploaded manifest. Expose which recordings are included before training.

### 14.1 Annotation schema

Accept an annotation CSV with `recording_id`, `animal_id`, `start_s`, `end_s`, `label`, and optional `annotator_id` and `subject_id`. Use half-open intervals `[start_s, end_s)`. Require finite ordered times within the recording, a documented label vocabulary, and no contradictory overlaps. Unlabeled time stays unlabeled. Distinguish human annotations, synthetic generator labels, and heuristic outputs in metadata.

### 14.2 Features and windows

Default to two-second nonoverlapping windows anchored to a recording's time origin, discarding the final incomplete window by default. Use seconds rather than a guessed frame count. Do not cross recordings or animals. Clip interval and annotation durations to their intersection with each window before calculating features or coverage. Required coverage fractions use the full window duration as denominator; label dominance uses annotated duration. Require at least 80% directly observed usable support, at least 80% annotation coverage, and at least 80% label dominance. These are explicit project defaults and must be editable. Record excluded-window reasons. Derivative samples may use their documented neighboring observations within the same recording, but must not add duration outside the window.

Allocate an interval's displacement to a window in proportion to overlap duration under an explicitly stated constant-speed interval approximation. Do not count an entire interval in both windows. Test an irregularly sampled interval crossing a window boundary.

Extract duration-aware mean speed, speed variability, maximum speed, acceleration statistics, angular-motion statistics, observed displacement, observed path length, segment-aware straightness where defined, and quality indicators. Define every feature and its unit in a feature schema. Do not silently bridge missing sections to calculate net displacement or straightness.

No recording ID, animal ID, filename, ground-truth coordinates, annotation label, or synthetic motion-regime flag may enter the predictor matrix. Store identifiers alongside features for grouping and audit only.

### 14.3 Training and evaluation

Use a modest Random Forest baseline with fixed seed, bounded tree count, and bounded parallelism. A scaler is unnecessary unless the chosen method requires one. Put any learned imputation, feature selection, or other learned transformations inside a scikit-learn Pipeline fitted only on training groups.

Declare the generalization question. For new-recording evaluation, group by recording; for new-animal evaluation, use a globally stable subject ID. An `animal_0` label repeated in files does not establish subject identity. Group splitting must happen before any learned transform. Windows from a group must stay together, including overlapping windows if that option is enabled.

With one independent group, allow training demonstration but refuse independent evaluation. With two, allow an explicitly exploratory group holdout if classes permit. With at least three, use a feasible grouped cross-validation strategy. Group counts alone do not establish scientific reliability. Show train/test groups and class support for every fold. Never fall back to a random frame split when a grouped split fails.

Report confusion counts, per-class precision/recall/F1/support, macro-F1, fold variability, and excluded classes or folds. Keep a fixed class vocabulary and confusion-matrix axes across folds, disclose classes absent from training or evaluation, and define zero-support metric handling. Show the number and reason for any excluded folds alongside the aggregation denominator. Do not require a target accuracy as an acceptance condition. Do not tune against the held-out evaluation data. Heuristic or synthetic labels must never become claimed human-validated performance.

### 14.4 Prediction and model storage

Save a model card with feature names and order, units, processing configuration, annotations' source type, split groups, seed, input hashes, class vocabulary, dependencies, and actual evaluation output. Verify schema, units, and preprocessing compatibility before prediction.

Permit loading models generated in the application's own run registry. Do not expose an arbitrary pickle/joblib upload. Treat serialized models as trusted code artifacts rather than harmless data. Save a checksum and verify registry membership; do not describe this as making a hostile model safe.

Use the same managed local model registry for UI and CLI training. Successful training registers the artifact, checksum, and model card. Prediction resolves a registry identifier. Document registry location and selection; a user-supplied file path alone does not establish registry membership.

The UI must explain how to enable ML when the extra is absent. The feature-generation and training workflow must also have a real CLI. Test group separation, unit mismatch rejection, annotation validation, and training/prediction on clearly synthetic independent recordings.

## 15. Video inspection and overlays

Use the optional video extra. Accept MP4, AVI, and MOV only when the local decoder supports them. An extension alone is not proof of readability.

Read metadata defensively: dimensions, reported frame count, nominal FPS, duration when trustworthy, and codec information when available. Validate a decoded frame. Mark estimated or unavailable metadata accurately. Stream frames instead of loading an entire video into memory.

Provide a frame-index slider with landmarks, optional skeleton, trail, timestamp, speed, and movement state. The slider and plots may share a selected frame/time; do not require a fragile custom live-video synchronization component.

Verify that the selected video and tracking refer to the same frames and coordinate space. Require explicit frame offsets and crop/resize mappings where necessary. For a declared resize scale and crop offset, use a tested mapping such as `x_original = x_export / scale_x + offset_x`. Reject impossible mappings. Keep transforms in the manifest.

For constant-frame-rate inputs with verified correspondence, export annotated video using original dimensions and FPS. Check the writer opened, write frames incrementally, close resources in `finally`, reopen the result, and verify dimensions and frame count. Do not silently drop failed frames or produce an empty success artifact. Record the chosen codec. Browser playback may need a different encoding; test it when possible and otherwise describe the limitation.

Native variable-frame-rate timing preservation is outside the first version. Do not claim nominal FPS proves constant timing. Require a known constant-rate source or an explicit frame-time policy for reliable export. Analysis of supplied valid timestamps may still proceed independently.

Break trails at invalid intervals. Indicate interpolated landmarks distinctly. Missing speed/state must display unavailable or unknown. The final source frame has no new duration contribution. Synthetic overlays must retain their watermark. Do not draw ground-truth points as if they were model predictions.

## 16. Interface specification

Use Streamlit and Plotly with a clear, calm research interface. Prefer native components, readable typography, consistent spacing, visible units, and accessible contrast. A restrained light theme with one accent color is a sensible default. Do not depend on externally hosted fonts or images.

Use five primary pages plus a concise methodology/help section:

| Page | Required behavior |
| --- | --- |
| Data | Demo loader, tracking import, metadata, recording/animal/point selection, optional video inspection |
| Quality | Missingness, score distributions, rejection reasons, processing controls, raw/processed comparison |
| Analysis | Metrics, trajectories, speed, acceleration, angular motion, spatial analysis, ethogram |
| Experiments | Sensitivity study and separate optional supervised-learning workflow |
| Export | Run summary, data provenance, configuration, report preview, downloads |

Global status must show dataset name, synthetic/real/unspecified origin, selected recording and analysis point, calibration state, processing status, and usable coverage. Label all synthetic figures and summaries. Use `N/A` with a reason for undefined values rather than a plausible-looking zero.

Place concise explanations next to the controls whose meaning matters. Explain time coverage, units, and heuristic labels without overwhelming the first screen. Provide advanced parameters in expanders. Do not put implementation jargon into ordinary navigation.

### State and recomputation

Use an explicit **Run analysis** action. Store uploaded bytes, parsed data, settings, and results in per-session state. Do not rerun expensive analysis, train models, or regenerate videos on every widget change.

Calculate a dataset fingerprint from relevant file bytes and import settings. Calculate the analysis identity from that fingerprint, resolved analysis configuration, relevant pipeline version, and schema version. Exclude generation timestamps and output-directory paths from the deterministic identity.

When data, import mapping, selected animal, analysis point, crop, calibration, or calculation parameters change, mark existing results stale. The previous snapshot may remain visible if clearly labeled, but disable downloads until the user reruns or explicitly selects the earlier saved snapshot. Export must use exactly the result being displayed.

Do not use an unrestricted shared cache for private user uploads or results. Cache public demo resources only where appropriate. Any other cache must include complete input and configuration identity and respect session isolation. Reset must clear only the current project's owned resources.

### Visuals

Use linked time axes where useful; equal spatial scale; legends distinguishing raw, processed, interpolated, and truth data; confidence and missingness timelines; and visible gaps. Downsample large plots for display only, preserving discontinuities. Compute metrics on full retained data and show when a display is decimated.

No fabricated performance cards, disabled-looking unexplained buttons, fake live counters, or success notifications before an operation succeeds. Maintain useful empty, loading, error, and zero-coverage states.

## 17. Reports and reproducibility bundles

Create a self-contained HTML report with escaped text and locally embedded Plotly JavaScript once per report. Embed figure data; do not require a CDN. Avoid making mandatory export depend on browser-based PNG rendering, PDF engines, or unavailable system binaries.

The report must include dataset origin, source/citation/license when provided, recording and point selection, timeline semantics, data-quality summary, metrics and units, spatial and state summaries, plots, resolved configuration, interpolation and smoothing explanations, sensitivity results when generated, limitations, software versions, and export timestamp.

Synthetic banners must appear in the title area, figure captions, and methodology. For real data without truth, omit accuracy claims. Include the limits of gaps, finite sampling, camera geometry, heuristic states, and any reconstructed support.

A standard completed analysis export directory must contain:

| File | Content |
| --- | --- |
| `report.html` | Standalone report |
| `processed_samples.csv` | Raw and processed coordinates with flags |
| `interval_metrics.csv` | Timed measurements and validity |
| `behavior_bouts.csv` | State bouts and reasons |
| `summary.json` | Numerical summaries, units, availability, warnings |
| `config_resolved.json` | Actual resolved configuration |
| `manifest.json` | Inputs, identities, environment, provenance, artifacts |

Include experiment results and model cards when applicable. Build a ZIP containing the same artifacts using safe relative member names. Do not silently include private source videos or raw uploads in an export bundle; offer explicit inclusion only if implemented and selected.

Record SHA-256 identities of input files, import mapping, timestamps/FPS source, frame offsets, coordinate transforms, calibration, quality thresholds, interpolation/smoothing settings, state policy, analysis point, seeds, dependency versions, schema version, code revision when available, and output checksums. Exclude the manifest itself from recursive checksum requirements.

Use strict JSON: represent unavailable numerical values as `null` with a reason, not `NaN` or infinity. Escape imported text in HTML and avoid executing user content. CSV exports intended for spreadsheets should protect text metadata from formula injection without corrupting genuine negative numeric coordinates.

Write files atomically where feasible and mark completion only after required artifacts validate. Use new run directories by default. An existing completed export must not be overwritten unless the user explicitly selected an overwrite option.

## 18. Command-line contract

Implement `python -m abil` with useful `--help` and subcommand help. Every command below must be implemented or clearly marked as requiring its optional extra. The basic pipeline must work from the repository root after installation:

```bash
python -m abil doctor
python -m abil demo --output data/sample/demo --seed 42
python -m abil validate --input data/sample/demo/tracking.csv --metadata data/sample/demo/metadata.json
python -m abil analyze --input data/sample/demo/tracking.csv --metadata data/sample/demo/metadata.json --config configs/demo.yaml --output outputs/demo-run
python -m abil sensitivity --input data/sample/demo/tracking.csv --metadata data/sample/demo/metadata.json --truth data/sample/demo/ground_truth.csv --config configs/demo.yaml --output outputs/sensitivity-run
python -m streamlit run app.py
```

`doctor` should check interpreter, core imports, optional feature availability, workspace writability, and basic configuration without network requests. Distinguish missing optional features from a broken core. A successful doctor does not replace test evidence.

Support `--format canonical`, `--format dlc-csv`, and `--format sleap-h5` as appropriate in import/validate/analyze workflows. Require an FPS or timestamp source when needed. Provide scorer, animal, and landmark selection without needing source edits. Defaults must be visible in help and documentation.

Implement `video-info` and `overlay` commands behind the optional video extra. Their implementation and presence in CLI help are required; execution depends on that extra and codecs. Missing dependencies must produce an actionable message and the documented dependency exit code. The overlay command consumes a previously exported analysis and its verified video relationship. Validate required processed artifacts and manifests; do not recalculate with different settings silently.

For ML, implement and document concrete commands for generating synthetic labeled recording fixtures, extracting features, training with annotations and groups, evaluating, and predicting. Provide `ml-demo --output <dir> --seed 42`, which generates a labeled collection and its manifest; `ml-features --collection <manifest> --config <yaml> --output <dir>`; and `ml-train --collection <manifest> --config <yaml> --group-by recording_id --output <dir>`. Training may call the shared feature extractor. Add a prediction command that selects a model from the locally generated run registry and checks the supplied collection against its feature schema. Document an alternate `subject_id` grouping option, and include a working `configs/ml.yaml`. The synthetic demo must exercise the public feature and training paths.

Use exit code zero for success. Distinguish invalid user input, missing optional dependencies, and unexpected execution failures using documented nonzero codes. A valid all-invalid tracking dataset is a quality condition that can produce a report of unavailable metrics; it is not necessarily malformed input. Do not hide exceptions and return success.

All paths must work with spaces. Never require users to edit hard-coded absolute paths. Logs should be useful but must not print entire private datasets, credentials, or unrelated environment variables.

## 19. Configuration and validation

Use one typed `AnalysisConfig` with named nested sections: selection, timing, confidence, outliers, interpolation, smoothing, calibration, arena, behavior, and limits. Parse YAML with a safe loader. Reject unknown keys or clearly report them; a misspelled threshold must not be silently ignored.

Defaults for imported data should be conservative: preserve original units, no guessed FPS, no guessed arena, no outlier threshold without input, interpolation off, and smoothing off. The demo preset may enable illustrative settings and must be clearly identified as such.

Validate cross-field constraints: positive time limits, valid frame step, confidence-policy consistency, positive calibration, ordered arena bounds, center fractions between zero and one, valid filter lengths, correct polynomial order, enter-immobility below exit-immobility, nonnegative bout duration, and threshold units matching the analysis.

Provide complete `configs/default.yaml`, `configs/demo.yaml`, and the optional ML workflow's `configs/ml.yaml`, matching actual model field names. Make the demo workflow use the demo preset explicitly. Keep bundled package defaults and repository example configurations synchronized through one source or a consistency test. If schema fields are changed during development, update examples, tests, CLI, UI, and docs together.

A resolved configuration must include computed defaults, such as an automatically selected gap limit or sample window length. Display the resolved values rather than leaving them hidden in implementation details.

## 20. Resource limits and local reliability

Treat this as a local single-user application, while still isolating browser sessions. Keep uploaded files local. Use generated internal IDs for workspace paths and retain original names only as display metadata. Prevent path traversal, symlink escapes, accidental external-file reads from metadata, and overwriting unrelated user files.

Choose configurable initial limits suitable for a laptop: approximately 100 MiB per tracking upload, 500 MiB per video, two million normalized landmark rows, 36 sensitivity configurations, and bounded preview frames and ML workers. State that these are project limits, not performance guarantees. Align Streamlit upload settings with application checks and enforce type-specific caps before expensive processing. Estimate HDF5 expanded sizes before allocating dense arrays.

Use temporary directories under the app's managed workspace. Clean only resources owned by the current session or explicitly expired inactive runs. Do not delete active files used by another session. Ensure cleanup on ordinary exceptions and provide a safe reset action.

Report progress for video and experiments. Avoid recursive retries and infinite loops. After a failed command, diagnose the failure; do not rerun the identical failing command indefinitely. Missing optional software should not crash unrelated screens.

Provide Dockerfile, compose configuration, `.dockerignore`, and `.gitignore`. Bind local Docker access to loopback by default. Keep datasets and generated outputs out of Git by default, except small intentional synthetic fixtures. Avoid secrets and unnecessary network services. A Docker configuration is not evidence that the image was built or exercised.

## 21. Scientific acceptance tests with known answers

Write tests based on independent small fixtures and invariants. Do not obtain expected values by calling the same implementation under test. Use explicit floating-point tolerances appropriate to each calculation. Disable filtering and smoothing unless the test targets them, and set gap limits so they do not unintentionally reject deliberately slow fixtures.

### 21.1 Required numerical fixtures

| Case | Input | Required result |
| --- | --- | --- |
| Straight line | `t=[0,1,2]`, `x=[0,3,6]`, `y=[0,4,8]` | Steps 5 and 5 px; path 10 px; usable time 2 s; both speeds 5 px/s; straightness 1 |
| Calibration | Straight-line fixture at 0.2 cm/px | Path 2 cm; both speeds 1 cm/s |
| Irregular times | `t=[0,1,3]`, `x=[0,2,8]`, `y=[0,0,0]` | Speeds 2 and 3 px/s; path 8 px; weighted mean 8/3 px/s; tangential acceleration 2/3 px/s² |
| Missing point | `t=[0,1,2,3,4]`, `x=[0,1,NaN,3,4]`, `y=0`, interpolation off | Path 2 px; usable time 2 s; unknown time 2 s; mean 1 px/s; no step or transition across gap |
| Filled short gap | Previous fixture; interpolation on with bounding gap limit 2.0 s | One interpolated sample; processed path 4 px; processed time 4 s; original observed coverage remains separately reported |
| Stationary | Five 1 Hz samples at identical coordinates | Path 0; speed 0; usable time 4 s; heading and straightness unavailable |
| Circle samples | Image points `(11,10),(10,9),(9,10),(10,11),(11,10)` at `t=0..4` | Path `4*sqrt(2)` px; interval speed `sqrt(2)`; successive turning angles `+pi/2`; angular velocity `+pi/2` rad/s; endpoint displacement 0 |
| Dwell weighting | Zones A,B,B at `t=[0,1,4]` | A duration 1 s; B duration 3 s; fractions 25% and 75%; one observed A-to-B transition |
| Wrapped angle | Successive mathematical headings +179° and -179° | Principal change +2°, not -358° |
| All invalid | `t=[0,1,2]`, all coordinates missing | Span 2 s; usable 0 s; unobserved and Unknown state duration 2 s; path and speed unavailable |
| Final endpoint entry | Zones A,B at `t=[0,1]` with valid positions | One A-to-B transition; dwell A=1 s and B=0 s |

The circle measures sampled chord lengths, not theoretical continuous arc length. Do not force the result to equal `2*pi*r`.

### 21.2 Additional required cases

Test empty files, one sample, missing required columns, malformed numbers, duplicate keys, repeated or decreasing times, disagreement among landmarks about frame time, absent confidence, all-invalid positions, missing rows, long gaps, leading/trailing gaps, zero scale, invalid arena bounds, exact zone boundaries, out-of-arena samples, ambiguous identity, and multiple recordings requiring selection.

Test isolated-spike rejection without destroying valid neighboring motion. Verify short interpolation respects elapsed time and never extends endpoints. Test irregular-time median smoothing and rejection or disabling of unsupported irregular Savitzky–Golay operation. Verify no smoothing, differentiation, or transition counting crosses gaps.

Test that state durations including unknown equal observation span, that usable plus unobserved time equals span, and that spatial zone durations plus outside/unassigned categories reconcile with usable support. State abstention due to short bouts must not be confused with unobserved tracking time. Test exact state-threshold equality, negative angular velocity triggering turning through its magnitude, and stationary heading with a zero heading threshold.

Test adapter shape ambiguity, missing per-point score, multiple scorer selection, invalid frame origin, and SLEAP axes with unmistakable sentinel values. Test coordinate-transform and frame-offset mapping for overlays independently of codec availability.

For optional ML, test contradictory annotations, no labels, too few groups, train/test group disjointness, matching feature order, unit mismatch, missing classes, and rejection of arbitrary model uploads. Do not assert a flattering accuracy score as a scientific test.

## 22. Pipeline, UI, and artifact acceptance

Create a true integration test that generates demo data into a temporary directory, validates it, runs the public analysis path, exports all required artifacts, rereads them, and checks units, synthetic labeling, support accounting, configuration identity, and nonempty figure/report content. Re-run the same input and configuration and verify numerical reproducibility and stable deterministic identity while allowing export timestamps to change.

Verify that changing an analysis parameter changes the identity. Verify that renaming an output directory does not alter numerical results. Verify exported summary metrics agree with the displayed result object and interval table.

Use Streamlit's supported AppTest facility, with the API verified against the installed version, to exercise demo loading, analysis, navigation, setting changes, stale-result handling, invalid inputs, and export preparation. Test at the entry point. Call reruns explicitly where the testing API requires them. If a file-upload or download interaction is unsupported by the installed AppTest, use supported state injection and service-level tests, and label that interaction untested until a browser verifies it. Do not invent a testing API. A server health response alone does not establish that the app works.

Where browser automation is available, inspect actual chart layout, missing-data gaps, responsive behavior, video preview if supported, and a real downloaded report. Save screenshots only when the tools and environment allow useful evidence. If browser checks are unavailable, label visual rendering and download interaction as not inspected. Do not claim AppTest proves video playback or visual quality.

Verify exported HTML has no external CDN dependency and escapes hostile dataset titles. Verify ZIP members are safe, expected, and nonempty. Verify strict JSON contains no NaN or infinity. Check that exports do not include raw private videos by default.

Exercise core startup in an environment without optional dependencies. Test modules themselves must remain collectable without optional packages; use deliberate feature-specific import checks and explicit optional markers. If extras are installed, execute their tests separately and report those counts. Use skips only for truly unavailable optional resources with explicit reasons; do not skip a failing required test or mark it expected-failing to obtain success.

## 23. Implementation sequence and checkpoints

Proceed through these milestones automatically. Each has a working output and specific verification. Keep earlier milestones functional while expanding the application.

### Milestone 1: Package and complete vertical slice

Inspect the workspace, establish the package and dependency setup, define data/config contracts, generate the deterministic demo, import canonical CSV, calculate basic interval kinematics, and implement demo/validate/analyze CLI commands. Produce an initial valid HTML report from the shared pipeline. Verify the straight-line, irregular-time, missing-point, and all-invalid cases.

### Milestone 2: Scientific analysis

Implement quality flags, outlier policy, interpolation, smoothing, calibration, spatial analysis, state classification, and the numerical fixtures. Verify support accounting and missing-data boundaries. Update methodology and parameter documentation as behavior becomes real.

### Milestone 3: Usable dashboard and complete exports

Build the five-page Streamlit workflow, complete visualizations, state invalidation, session isolation, reports, and bundles. Run the demo-to-report integration test and UI workflow tests. Fix UI and computation mismatches immediately.

### Milestone 4: Adapters and video

Implement verified DLC CSV and SLEAP Analysis HDF5 readers, format fixtures, metadata/frame inspection, alignment validation, and optional overlays. Document exact supported formats and distinguish mocked, constructed-fixture, and upstream integration evidence. Keep the core working without these extras.

### Milestone 5: Research experiment and ML

Implement sensitivity sweeps and matched-support truth comparisons. Add optional supervised features, annotations, grouped evaluation, model cards, and prediction. Run synthetic workflow demonstrations without presenting them as scientific validation.

### Milestone 6: Delivery verification

Complete README, methodology, limitations, dataset guidance, Docker, CI configuration, and learning notes. Run the final required validation suite once after substantive fixes. Resolve failures before reporting completion. Repeat only checks affected by later changes or unresolved risk.

At every milestone update requirement statuses, design decisions, exact commands run, failures repaired, remaining limitations, and the next step. Do not pause for routine approval between milestones.

## 24. Final quality gates and evidence

Run the equivalent of the following using the actual project environment and resolved dependencies:

```bash
python -m pip check
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
python -m build
python -m abil doctor
```

Also run the documented demo, validate, analyze, and sensitivity CLI workflows in a fresh output directory. Run optional ML and video checks when their resources exist. Launch the Streamlit process, confirm startup, execute UI tests, and inspect the interface when possible. Terminate only development processes that you started when no longer needed.

Test installation of the built wheel in a fresh permitted environment at least for core import and CLI discovery. Prefer resolving packaging errors over adding ad hoc `sys.path` modifications. Confirm bundled default resources remain available outside the repository working directory. The documented `app.py` launch may remain a repository-root workflow if this limitation is explicit.

Create a CI workflow for the core tests and linting. Include Linux/Python 3.11 and Windows compatibility checks when practical, isolating codec-sensitive tests. Do not claim a hosted CI run passed merely because the YAML exists.

For Docker, build and run the image if Docker is available and permitted. Otherwise report configuration written but execution unverified. Do not let missing Docker block the working local product.

`ACCEPTANCE_MATRIX.md` must show, for every material requirement: implementation location, relevant test or inspection, actual status, and any blocker. Use statuses such as passed, failed, blocked, not run, and outside scope. No core item may be marked passed solely because code was written.

Do not remove assertions, lower scientific expectations, fake command outputs, globally suppress warnings, or disable a failing quality gate to manufacture success. If an independent fixture is wrong, explain and correct it with the underlying mathematical reasoning.

## 25. Documentation and learning deliverables

Write a clear README explaining purpose, current implemented capabilities, limitations, setup, demo commands, UI launch, input formats, optional extras, and an actual example result. Include a capability table with verified status.

Provide documentation for:

- Architecture and the shared data flow.
- Time/interval conventions and every reported scientific quantity.
- Tracking quality and the influence of interpolation and smoothing.
- Calibration, geometry, and spatial occupancy approximation.
- Heuristic state rules, threshold units, and minimum-bout policy.
- Supported import formats and evidence of adapter testing.
- Reproducibility manifests and output-file contents.
- Annotation requirements and the limits of grouped ML evaluation.
- Dataset provenance, licensing, and how to bring independently acquired real data.
- Known limitations and a practical path to native inference later.

Add `docs/learning_guide.md` written for an intermediate Python student. Explain how to trace one input through the pipeline, reproduce one numerical fixture by hand, inspect a missing-data artifact, and explain the sensitivity experiment. Suggest a small set of honest portfolio claims that match the implemented state. Do not imply that the student already ran a real-animal study or trained an AI model if that has not happened.

Include an MIT license for newly authored project code using a neutral project-contributors attribution, a contributing guide, and citation guidance. Do not invent publication DOIs, authorship, results, or affiliations. Keep third-party software/data licenses distinct.

Provide a short research-question template and methods/results/limitations outline for future real-data work. Report the actual generated demo results in example documentation, clearly synthetic. If the demo has not been run, do not fill the template with invented numbers.

## 26. Final response required from Codex

When implementation and available verification are complete, respond with:

1. What was built and which complete workflows work.
2. The actual major files and architecture, not merely the proposed structure.
3. Exact Windows and POSIX setup and launch commands matching the implementation.
4. A short walkthrough from demo loading to report download.
5. Commands actually executed, exit status, test counts, skips, and checks not run.
6. Scientific numerical checks that passed and the actual demo output summary.
7. Supported external formats and how to import a real recording.
8. Which optional extras were installed and tested, and which were blocked.
9. Remaining scientific and software limitations.
10. Paths to the acceptance matrix, example report, and reproducibility outputs.

Do not finish with an offer to implement the remaining mandatory product. Complete authorized work first. If the environment imposes a genuine hard limit, leave the working state, save an exact continuation record, identify the blocker, and report incomplete requirements honestly.

## 27. Official implementation references

These references are starting points to verify format and library behavior. Prefer the documentation for the versions actually installed. A URL is not evidence that you tested an integration.

- Codex task instructions and verification: https://developers.openai.com/codex/prompting/
- Durable specifications and validation loops: https://developers.openai.com/blog/run-long-horizon-tasks-with-codex
- Streamlit AppTest: https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest
- SLEAP Analysis HDF5: https://io.sleap.ai/latest/formats/analysis_h5/
- DeepLabCut export conversion reference: https://deeplabcut.github.io/DeepLabCut/dev/main/reference/deeplabcut/utils/conversioncode/
- SciPy Savitzky–Golay filter: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html
- Grouped cross-validation: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html
- Preventing ML leakage: https://scikit-learn.org/stable/common_pitfalls.html
- Model persistence limitations: https://scikit-learn.org/stable/model_persistence.html

If browsing or package installation is unavailable, use available local documentation and state exactly what remains unverified. Do not invent APIs to fill the gap.

**Begin by inspecting the workspace and applicable instructions, then implement this specification through the required milestones and evidence checks.**
