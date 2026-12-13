# Scientific methods and parameter definitions

ABIL is a research prototype for a single selected 2D animal trajectory from a stationary top-down camera. It imports predictions; it does not establish their biological validity.

## Time support

An interval is `[t[i], t[i+1])`; its duration is `dt`, midpoint is the mean of endpoints, and observation span is last minus first timestamp. There is no interval after the final sample. The 1800-sample 30 Hz demo therefore has 59.9666667 seconds of support and 60 seconds nominal playback.

Both endpoints must be valid and in the same continuous segment. Unexpected frame steps and excessive elapsed gaps break support even if positions are finite. Expected step defaults to 1; deliberate subsampling needs a declared step. Missing source rows are inserted only when a supplied recording timestamp map or consistent FPS recovers them. Unknown rows are never zero coordinates. If absent, `max_interval_s` resolves visibly to three times median positive spacing; a lone sample uses 1 second without inventing intervals. Explicitly increase it for deliberately sparse sampling.

Usable plus unobserved duration equals span. Directly observed usable duration uses confidence-accepted original observations after conservative rejection. Interpolation may increase processed support; it never increases directly observed support. All-invalid input is a reportable quality condition: elapsed and Unknown time remain measurable, movement totals/rates are unavailable. A lone sample has zero span and undefined ratios.

## Quality and preprocessing

Order: validate → missing/confidence flags → isolated spikes and discontinuities → short-gap interpolation → within-segment smoothing → intervals. Raw coordinates and confidence are preserved. Nonfinite coordinates are unusable. Missing confidence remains missing. Confidence acceptance is score ≥ threshold, with an explicit allow-unscored or reject policy. Scores are source-native and not calibrated correctness probabilities.

The optional speed bound rejects an isolated point only when both adjacent speeds exceed it and the direct neighbor connection is plausible, using one unchanged snapshot. Sustained excessive transitions split support rather than deleting entire trajectories. Thresholds are user assumptions, not species constants. Rejected outliers require explicit permission for interpolation.

Linear interpolation uses actual timestamps and only internal gaps whose bounding valid endpoints are at most `max_gap_s` apart. Leading/trailing gaps and hard continuity boundaries remain unknown. Missing-required-score observations are conservatively not reconstructed. Every reconstructed point remains flagged and receives no invented score.

Median smoothing uses a symmetric duration window inside each segment, including endpoints within half the configured width. Savitzky–Golay requires interval spacing within the configured relative tolerance of the segment median (default 1%). Odd sample length is rounded from duration/median spacing, increased by one when even, and recorded. It must exceed polynomial order; too-short segments remain unchanged with warnings. Irregular segments cause an actionable error; no hidden resampling occurs. Smoothing changes path geometry and all main derivatives use those processed positions.

## Movement and units

Step distance is `hypot(dx,dy)` and speed is distance/duration. Path is the sum on usable intervals. Mean speed is total usable path/usable duration. Duration-weighted median is the first sorted speed whose cumulative interval duration reaches half the usable duration. Maximum speed is the largest usable interval speed. No zero substitutes for an unavailable metric.

Tangential acceleration is the difference between adjacent scalar speeds divided by their midpoint separation; it is not vector acceleration. It is stored on the later interval and absent at every segment start. Mean absolute acceleration weights available derivative estimates by the later interval duration and reports that support separately.

Movement heading uses `atan2(-dy_image,dx)` for a top-left image origin. Heading requires strictly positive displacement and speed strictly greater than the configured heading threshold. Turning is `atan2(sin(delta),cos(delta))`. Angular velocity divides that principal angle by midpoint separation. These estimates are stored on the later interval and never cross invalid support. Radians are the computation unit. Movement heading is not body orientation.

Each continuous segment reports endpoint displacement, sampled path and straightness (displacement/path). Stationary segment straightness is unavailable. A whole-record endpoint displacement is separate and never divided by a path missing unknown sections. The circle fixture measures four chords, `4*sqrt(2)`, not continuous circumference.

Calibration is a positive supplied cm/px factor or known-length/measured-pixel-length ratio. Coordinates stay in original pixels; displacement and derivatives consistently use the factor. Behavior and outlier threshold units must explicitly match. Changing calibration requires compatible thresholds; no silent reinterpretation. Planar uniform scale does not correct perspective or lens distortion.

## Spatial quantities

Arena bounds are supplied original-image pixels, never observed trajectory extrema. Center includes its rectangular boundary (default width/height each 50% of arena); periphery is the remainder of the closed arena. Outside and unknown remain separate. Custom closed rectangles must be nonoverlapping and non-touching so boundaries cannot belong to two zones; custom mode uses `unassigned_inside` and replaces center/periphery.

Each usable interval allocates all duration and displacement to its left endpoint zone. This is a finite-sampling dwell approximation; distance is explicitly “distance attributed to starting zone,” not exact in-zone travel. Endpoint label changes count transitions, including a final endpoint entry with no later dwell. No transition crosses missing support. Starting in a zone is not an entry.

Occupancy bins are weighted by duration. Normalization uses all usable time; outside support can make the in-arena total less than one. Plot spatial axes at equal scale and use image orientation. Spatial absence disables only spatial output.

## Heuristic states

Priority: unusable→Unknown; immobility→Immobile; sufficient angular magnitude above threshold→Turning; otherwise→Locomotion. New segments enter immobility at speed ≤ enter threshold. Immobile persists while speed < exit threshold; moving enters at speed ≤ enter threshold. Hysteresis requires enter < exit. With hysteresis off, speed ≤ enter alone defines immobility. Turning tests absolute angular velocity ≥ threshold, preserving signed values separately; missing angular information alone does not make locomotion unknown.

Consecutive identical provisional states are grouped within segments. One pass changes short nonunknown bouts to Unknown with `below_minimum_bout_duration`. This abstention is distinct from missing tracking. No iterative merging or unknown bridging occurs. Durations including Unknown sum to observation span; elapsed and classified denominators are named. State transitions omit unknown bridges. These operational labels do not establish grooming, anxiety, stress or emotion.

## Sensitivity

The bounded grid changes confidence thresholds, interpolation bounding gaps and median windows. Every row includes raw acceptance, directly observed/processed support, reconstructed counts, movement and state durations. Synthetic coordinate RMSE uses matched valid frames/times. Path error uses identical usable start/end/time interval keys in observations and truth. Full-record truth path remains separate. Zero truth distance leaves percentage bias undefined. Cross-setting comparisons additionally use the intersection of all usable intervals, or explicitly report it empty. No accuracy appears for real data without independent truth.

Seed 42 is development; fixed seeds 123 and 456 exercise robustness tests. No evaluation-truth-based optimum is selected or claimed. Lower error with less coverage is not recovery. See `docs/ml.md` for independently grouped annotation learning and clipped feature definitions.
