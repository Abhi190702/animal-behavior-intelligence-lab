# Supervised learning workflow

ABIL implements a small Random Forest baseline on externally supplied interval annotations. This is a separate workflow from the heuristic movement states. Synthetic labels demonstrate software behavior; they are not human validation or evidence of real-animal accuracy.

Install `python -m pip install -e ".[ml]"`. Importing or launching the core does not require scikit-learn or joblib. The feature extractor uses the shared `run_analysis` pipeline, and fitting is deferred until an explicit training action.

```powershell
.\.venv\Scripts\python.exe -m abil ml-demo --output data/ml-demo --seed 42
.\.venv\Scripts\python.exe -m abil ml-features --collection data/ml-demo/collection.json --config configs/ml.yaml --output outputs/ml-features
.\.venv\Scripts\python.exe -m abil ml-train --collection data/ml-demo/collection.json --config configs/ml.yaml --group-by recording_id --output outputs/ml-training
# Use the model_id printed by training, not a joblib path:
.\.venv\Scripts\python.exe -m abil ml-predict --model-id MODEL_ID --collection data/ml-demo/collection.json --config configs/ml.yaml --output outputs/ml-predictions
.\.venv\Scripts\python.exe -m abil ml-evaluate --model-id MODEL_ID
```

On POSIX substitute `.venv/bin/python` for `.\.venv\Scripts\python.exe`. Output directories must be new or empty. The synthetic demo contains six independently seeded recordings, six explicitly synthetic subjects, noisy tracking, separate ground-truth positions, and generator-regime annotation files. All public feature, training, evaluation, and prediction paths are used.

## Collection and annotations

A UTF-8 JSON manifest has `schema_version: "1.0"`, `annotation_source_type` (`human`, `synthetic`, `heuristic`, or `unspecified`), an optional explicit `label_vocabulary`, and `recordings`. Each recording entry contains `recording_id`, `tracking_path`, `metadata_path`, `annotations_path`, and optional globally stable `subject_id`. CLI paths resolve relative to the selected manifest. The UI's upload service accepts the complete constituent byte set, rejects absolute/traversal names, writes generated internal names, and resolves only inside the current session. Metadata never causes an arbitrary video to be opened.

Each annotations CSV has `recording_id,animal_id,start_s,end_s,label` and may have `annotator_id,subject_id`. Intervals are half-open `[start_s,end_s)`, finite, positive-duration, and contained in the observed recording span. Their labels must belong to the configured vocabulary. Different labels cannot overlap. Overlapping identical labels are unioned so coverage is not counted twice. The original input file remains unchanged and hashed. Unannotated time stays unannotated; neither pipeline heuristic states nor missing labels are substituted.

## Windows and features

The default window is two seconds, nonoverlapping and anchored to normalized time zero. The importer has already subtracted the metadata's source time-origin offset; feature extraction does not apply that offset a second time. The final incomplete window is excluded. A cropped recording starts at the first full anchored window inside its observed span. Derivative values retain the pipeline's backward interval alignment, but their weights are clipped to window support. Full windows require 80% directly observed usable time, 80% annotation coverage, and 80% dominance of the winning label within annotated time. All three settings are editable in `configs/ml.yaml`. Exclusion reasons are exported, including incomplete final windows. Zero directly observed support always excludes a window, even when its configured minimum coverage is zero.

Each interval contributes only its overlap duration with the window. Path displacement is prorated by overlap/interval duration under a constant-speed, linear-displacement approximation. Thus an interval crossing a window boundary is split rather than counted twice. Feature calculations use directly observed accepted intervals; interpolation contributes only to its explicit quality indicator. Processed coordinates may have been smoothed according to the recorded configuration.

The exact predictor order and definitions appear in every `feature_schema.json` and model card:

| Feature | Definition / unit |
|---|---|
| mean_speed, speed_std, max_speed | Duration-weighted mean, population standard deviation, and maximum intersecting interval speed; px/s or cm/s |
| mean_abs_acceleration, max_abs_acceleration | Defined tangential acceleration magnitudes; px/s² or cm/s² |
| mean_abs_angular_velocity, max_abs_angular_velocity | Defined angular velocity magnitudes; rad/s |
| observed_path_length | Sum of clipped directly observed interval displacements; px or cm |
| segment_displacement | Sum of chord lengths of distinct observed continuous pieces; px or cm |
| segment_straightness | Sum of piece chords / observed path; unavailable at zero path |
| observed_coverage | Directly observed usable duration / full window duration |
| processed_coverage | Processed usable duration / full window duration |
| interpolated_fraction | Processed duration involving reconstructed points / full window duration |

Gaps reset displacement pieces, so missing sections are not bridged. Recording, animal and subject IDs, timestamps, filenames, labels, truth positions, annotation coverage and dominance are audit fields, never predictors. Unavailable derivatives remain missing until fold-local imputation.

## Evaluation and storage

`--group-by recording_id` asks about new recordings. `--group-by subject_id` asks about new biological subjects and requires a globally stable subject ID for every recording. Repeated `animal_0` labels do not establish cross-recording identity. One independent group permits fitting a training demonstration but explicitly reports independent evaluation unavailable. Two groups use one exploratory holdout. Three or more use up to five GroupKFold folds. There is no random-frame fallback.

Each fold fits its own median imputer inside a scikit-learn Pipeline, followed by a bounded Random Forest (80 trees by default, maximum 300, one worker by default, maximum four). The final model is subsequently fit on all eligible training windows. Folds lacking two training classes or a class required by the held-out set are excluded and disclosed. All class axes remain fixed; precision, recall and F1 use zero for undefined/zero-support classes. Macro-F1 includes the full vocabulary. Reports include confusion counts, per-class metrics/support, train/test group lists, absent classes, number and reasons of excluded folds, and mean/standard deviation across included folds only. No target score is an acceptance test.

CLI and UI share the local `.abil/models` registry under the project working directory; an explicit registry parameter is available to service callers. A successful training creates a generated model ID, executable `model.joblib`, `model_card.json`, and checksummed registration. The public prediction command accepts only a generated registry identifier. It verifies registry membership, checksums, dependency versions, exact feature order/units, and preprocessing/window configuration. Arbitrary model file uploads and paths are rejected. Checksums detect modification; they do not make hostile serialized code safe. Keep this local registry trusted.

Feature exports include `features.csv`, `excluded_windows.csv`, `feature_schema.json`, and `feature_manifest.json`. Training adds actual `evaluation.json`, `model_card.json`, and a registry reference. Prediction exports labels with recording/window identifiers, excluded-window reasons, and a reproducibility manifest. Input hashes, resolved per-recording analysis configurations, annotation source type, class vocabulary, seed, dependencies and split evidence are retained. Raw recordings and videos are not included in model exports.

`ml-evaluate` verifies registry membership and checksums and displays the grouped evaluation saved during training. It does not create a new held-out dataset or claim fresh independent evidence. See [the executed workflow record](ml_verification.md) for actual local results.

The design follows the documented [grouped cross-validation contract](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html), [training-only preprocessing guidance](https://scikit-learn.org/stable/common_pitfalls.html), and [serialized model trust restrictions](https://scikit-learn.org/stable/model_persistence.html). Upstream documentation is format/API guidance, not evidence of scientific validation.
