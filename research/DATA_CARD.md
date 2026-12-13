# ABIL synthetic measurement-error dataset v1

## Scope and license

Generated locally by `abil.demo.make_demo`, using seeds 10000 through 10099. MIT license, like the project. No real animal, person, camera recording, human annotation or private dataset is included. No consent or animal-study approval is claimed or required for these generated numerical trajectories.

The release asset `synthetic-dataset.zip` contains 100 folders. Each has five files: `tracking.csv`, `ground_truth.csv`, `metadata.json`, `corruption_events.json` and `demo.yaml`. The ZIP SHA-256 and byte size are in `study_summary.json`; individual-file checksums are retained in the execution checkpoints. The repository includes seed 10000 as a small directly browsable example.

## Size and independence

- 100 recordings, each 60 nominal seconds at 30 Hz.
- 1,800 samples per landmark; center, nose and tail_base; 5,400 rows per table.
- 540,000 observation rows and 540,000 separate truth rows in total.
- 59.9666667 s observation span per recording, because intervals stop at the final sample.
- The true geometry and corruption schedule are identical across replicates. Seeds independently change Gaussian noise and ordinary score draws. Repeated truth tables add no independent information.
- The center landmark alone is used in the published 1,800-analysis experiment. Other landmarks are sample data, not independent study units.

## CSV dictionary

| Column | Meaning | Unit/constraint |
|---|---|---|
| recording_id | Unique simulation recording | demo_10000 through demo_10099 |
| animal_id | Synthetic identity placeholder | synthetic_animal_0, not a real subject |
| keypoint | Landmark | center, nose, tail_base |
| frame | Source frame index | integer 0 through 1799 |
| time_s | Generator timestamp | frame / 30, seconds |
| x_px, y_px | Image-coordinate positions | pixels; top-left origin, y down |
| confidence | Source-native simulated score | missing allowed; not a probability |

Blank numeric fields represent missing observations. Ground-truth confidence is intentionally missing. The arena is 640 x 480 px. No physical calibration is supplied; distances and speeds remain in pixel units.

## Corruption and recommended use

Coordinate noise has independent per-axis Gaussian SD 0.65 px. Scores on ordinary samples are uniform from 0.92 to 0.995, independent of that noise. Short dropout: frames 300-302 inclusive. Long dropout: 900-944. Low confidence 0.3: 600-605. Isolated center spike: frame 1200, offset (+250,-230) px. Dropouts affect all landmarks; the spike affects center only.

Use this dataset for reproducing the supplied software benchmark, learning the pipeline, regression checks and testing exports. Do not use it to claim real-animal behavior accuracy, population-level inference, realistic confidence calibration, multi-animal identity tracking or diverse motion coverage. An excellent result on this simulator does not imply external validity.

## Reproduction

Install the project and run `python scripts/run_publication_study.py --output outputs/reproduced-study --replicates 100 --workers 4`. Seeds and protocol are fixed before execution. Individual samples can be regenerated with `python -m abil demo --seed 10000 --output data/seed-10000`.

The study computes from the full-precision in-memory generated data and exports CSVs for interchange. A CSV reload can introduce last-bit floating-point differences. Compare reproduced numeric outputs with justified tolerances, rather than requiring identical analysis identifiers across CSV parsing or different numerical-library versions. All data and result hashes identify the actual supplied bytes.
