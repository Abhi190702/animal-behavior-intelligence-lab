# Learning guide for an intermediate Python student

Start with `python -m abil demo`, then follow `cli.execute` → `io.read_tracking` → `TrackingDataset` → `pipeline.run_analysis`. Put a breakpoint after preprocessing and compare `x_raw_px`, `x_presmooth_px`, `x_px`, `observed_valid`, `analysis_valid` and `segment_id`. The report consumes this result; it does not calculate another answer.

Reproduce the straight-line fixture by hand: points (0,0), (3,4), (6,8) one second apart have two 5-pixel chords. The path is 10 pixels, usable time is 2 seconds, and duration-weighted mean speed is 5 pixels/s. At 0.2 cm/pixel, path is 2 cm and speed is 1 cm/s. For times 0,1,3 and x=0,2,8, speeds are 2 and 3; weighted mean is 8/3, not 2.5. Their midpoint separation is 1.5 seconds, so tangential acceleration is 2/3 px/s².

Inspect a missing-point artifact with x=0,1,NaN,3,4 at integer times. Two valid 1-second intervals give 2 pixels of observed travel and 2 seconds usable support; the two adjacent-to-missing intervals are unknown. Filling the internal gap with a 2-second bounding limit gives a 4-pixel processed path, but directly observed coverage remains 2 seconds. Find the exported interpolation flags and explain why “reconstructed” is different from “observed.”

Open the sensitivity CSV. Compare path and RMSE together with usable support, then compare the shared-intersection path columns. Explain why a filter can lower error simply by discarding difficult samples. Ground truth is a separate synthetic file, used only for comparison. Demonstrate fixed evaluation seeds 123 and 456 without tuning on their truth.

Read one annotated ML window in `ml/workflow.py`: check interval/window overlap lengths, directly observed coverage, annotation coverage and dominance. Trace group IDs beside the feature matrix and verify none enter the predictor. Explain why random frame splitting would leak recording-specific information and why a synthetic score does not validate real animal behavior.

Honest portfolio statements include: “I built a tested local movement-analysis pipeline with explicit missing-data support,” “I compared preprocessing using matched synthetic truth support,” and “I implemented a grouped supervised-learning software demonstration.” Do not claim a real-animal study, validated neuroscience conclusions, or native pose-model training unless you actually conduct those additional steps.
