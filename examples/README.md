# Included synthetic example

`synthetic-recording` contains seed 10000 from the public 100-replicate dataset. Observations and ground truth are separate. These are generated geometric trajectories, not animal recordings.

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m abil analyze --input examples/synthetic-recording/tracking.csv --metadata examples/synthetic-recording/metadata.json --config examples/synthetic-recording/demo.yaml --output outputs/sample-analysis
```

Use a new output path for each run. The complete dataset is a [release asset](https://github.com/Abhi190702/animal-behavior-intelligence-lab/releases/tag/v0.1.0). Read [the data card](../research/DATA_CARD.md) before interpreting it.
