# Executed supervised-workflow verification

This record describes actual local execution on Windows with Python 3.13.2. Installed ML dependencies were scikit-learn 1.10.0, joblib 1.6.0, NumPy 2.5.5 and pandas 2.3.3. No real recordings or human annotations were used.

The following commands completed with exit code **0**:

```powershell
.\.venv\Scripts\python.exe -m abil ml-demo --output outputs/ml-example-verified/collection --seed 42
.\.venv\Scripts\python.exe -m abil ml-features --collection outputs/ml-example-verified/collection/collection.json --config configs/ml.yaml --output outputs/ml-example-verified/features
.\.venv\Scripts\python.exe -m abil ml-train --collection outputs/ml-example-verified/collection/collection.json --config configs/ml.yaml --group-by recording_id --output outputs/ml-example-verified/training
.\.venv\Scripts\python.exe -m abil ml-evaluate --model-id 506bed703a364c969198ba6eefee6294
.\.venv\Scripts\python.exe -m abil ml-predict --model-id 506bed703a364c969198ba6eefee6294 --collection outputs/ml-example-verified/collection/collection.json --config configs/ml.yaml --output outputs/ml-example-verified/prediction
```

The actual generated collection has six independently seeded synthetic recordings, six synthetic subject IDs, and separate clean truth and noisy observation files. Feature extraction produced **72 complete two-second windows** with **zero exclusions**. Five grouped evaluation folds were included and zero excluded; train/test group lists are recorded in `training/evaluation.json`. The recorded macro-F1 was **1.0** with zero fold standard deviation on these deliberately simple simulated regime labels. This is software demonstration evidence, not a validated real-animal accuracy result. No assertion requires a target score.

Prediction produced **72 rows** using the same demonstration collection. This checks schema compatibility and the prediction path; it is not an additional independent evaluation. `ml-evaluate` displays the saved grouped evaluation rather than creating a new test set.

Artifacts relative to the project root:

- `outputs/ml-example-verified/collection/collection.json`: source collection and six constituent folders.
- `outputs/ml-example-verified/features/`: feature table, excluded-window table, schema and manifest.
- `outputs/ml-example-verified/training/model_card.json`: actual processing settings, feature order/units, hashes, class vocabulary, dependencies and evaluation.
- `outputs/ml-example-verified/training/evaluation.json`: grouped fold evidence and actual metrics.
- `outputs/ml-example-verified/prediction/predictions.csv`: prediction rows and model ID.
- `outputs/ml-example-verified/train-command.json` and `evaluate-command.json`: captured CLI JSON output.
- `.abil/models/506bed703a364c969198ba6eefee6294/`: locally registered executable model and checksummed card/registration. This local artifact is trusted code, never an arbitrary upload.

Automated verification includes independently calculated irregular-window clipping (the interval `[1,3)` is split across two windows, yielding path 5 px in each), gap-separated displacement, annotation overlap and coverage, normalized time-origin handling, zero-support exclusion, missing classes, disjoint groups, one-group evaluation refusal, feature order and unit mismatch, registry checksum rejection, and uploaded-manifest confinement. Synthetic labels and identity fields are excluded from the predictor schema.

Initial pytest runs encountered Windows access denial in the global `Temp/pytest-of-abhij` fixture directory. A first project-local nested basetemp also lacked its parent directory. These were execution-path errors, not weakened scientific assertions; a project-local basetemp with an existing parent resolved them. The subsequent suite passed 27 tests before additional checks were added. Targeted checks passed after those additions. The final complete suite command is:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_ml.py -q --basetemp .pytest-ml-final
.\.venv\Scripts\python.exe -m ruff check src/abil/ml tests/test_ml.py
.\.venv\Scripts\python.exe -m ruff format --check src/abil/ml tests/test_ml.py
```

The final ML suite completed with exit code **0: 30 passed in 51.16 seconds, zero skips**. ML lint and format checks passed. Hosted CI and compatibility with different dependency versions are separate from this local evidence.
