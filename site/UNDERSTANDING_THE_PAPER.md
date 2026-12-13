# Understanding and presenting this project

## The 30-second explanation

ABIL takes a table of predicted animal positions and turns it into quality checks, movement measurements, spatial summaries and cautious movement-state labels. Every result says how much time was actually observed. A synthetic experiment demonstrates how filtering and smoothing change the measurements. It does not prove that the software recognizes real animal behavior.

## Follow one recording through the system

1. A pose tool supplies frame, time, x, y and optionally confidence for each landmark.
2. Validation checks identifiers, numeric values and time ordering. Select one recording, animal and landmark.
3. Low confidence, missing coordinates and isolated spikes receive explicit flags.
4. Short internal gaps may be interpolated under a declared bound. Long or unexplained gaps remain unknown.
5. Optional smoothing operates within continuous segments.
6. Consecutive valid points define distance, speed, heading and other interval metrics.
7. Arena geometry defines occupancy. Operational rules define Immobile, Turning, Locomotion or Unknown.
8. The report records parameters, units, quality, hashes, tables and figures so the result can be audited.

## A worked calculation

Suppose positions are (0,0), (3,4), (6,8) at 0, 0.5 and 1 seconds. Each step is 5 px; each speed is 10 px/s. The total sampled path is 10 px, usable time is 1 s and mean speed is 10 px/s. If the middle point is invalid and interpolation is off, neither interval has two valid endpoints: usable time is zero and mean speed is unavailable, not zero. If that gap is explicitly allowed and reconstructed, processed support can become 1 s, but directly observed support is still zero. The reconstruction is an assumption, not an additional observation.

## Read the main results correctly

- RMSE: average coordinate error, with larger errors receiving more weight. Lower is better only on the stated matched samples.
- Signed path bias: percentage overestimate (positive) or underestimate (negative) on the same intervals in truth and observations. Zero means no net path bias; it does not mean every coordinate is right.
- Coverage: the fraction of elapsed time on which processed movement is defined. Report it beside every error.
- Shared intersection: intervals retained by every setting. It makes comparisons fairer but may discard much of the recording.
- Bootstrap interval: how the estimated mean varies across simulated noise replicates. It does not describe uncertainty across animal populations.
- A million table rows: includes observations and separate, repeated truth. It is not a million independent animals, trials or labeled behaviors.

## Why the study has repeated motion

Each of the 100 seeds changes coordinate noise and confidence draws. The true trajectory stays the same. This isolates measurement-error sensitivity. It cannot tell us whether the method works equally well for a darting mouse, swimming fish or flying bird. The manuscript says this explicitly, and no real recording was replaced with simulated coordinates.

## Where AI fits

DeepLabCut and SLEAP can produce pose predictions upstream. ABIL imports a documented subset of their exports; it does not run those neural networks. Its primary movement-state labels are transparent rules. An optional random-forest workflow learns from user-supplied annotations with recording/subject grouping. The simple synthetic learning demo is a software demonstration, not a biological accuracy claim.

## Questions you should be able to answer

- Why use seconds instead of just frame counts? Because rates and dwell times depend on elapsed time, and recordings may have different or irregular timing.
- Why can smoothing change distance? Jitter adds zig-zags; smoothing removes some zig-zags and may also shorten real turns.
- Why not interpolate every gap? Missing motion is unknown; a straight line across a long gap can invent the animal's route.
- Why can a higher confidence threshold be worse? It may remove informative samples, and scores are not always calibrated to coordinate error.
- Why does Unknown appear even with available coordinates? Very short heuristic bouts are intentionally rejected; this abstention is separate from missing tracking.
- Why not call Turning grooming or anxiety? A geometric movement rule does not validate an ethological or psychological interpretation.
- What is the strongest claim? A tested, reproducible downstream movement-analysis workflow with an executed synthetic sensitivity benchmark.
- What is the next research step? Independent real-data landmark and behavioral annotations, development/evaluation separation and external validation.

## A practical reading order

Start with the abstract and Table 1, then the protocol and Section 2.7 on comparison support. Read limitations before quoting any performance number. Use docs/methodology.md for exact boundary rules, docs/architecture.md for code organization and docs/learning_guide.md for the learning roadmap. Run the local demo and inspect raw versus processed coordinates before presenting the project.
