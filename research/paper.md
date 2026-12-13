# Preprocessing bias in animal tracking: a simulation study with ABIL

Animal Behavior Intelligence Lab

Abhi190702 · Technical report · 13 December 2026 · Manuscript revision 2

## Abstract

Filtering and smoothing change both the movement estimated from a tracked trajectory and the time over which that estimate is defined. We examined these effects using 100 independent noise realizations of a fixed two-dimensional trajectory. Eighteen combinations of confidence threshold, interpolation and median smoothing were evaluated with Animal Behavior Intelligence Lab (ABIL). Errors were calculated against separate ground truth on matched samples or intervals. At confidence 0.8 with interpolation disabled, a 0.1 s median window reduced mean coordinate RMSE from 0.919 to 0.709 px and signed path bias from 62.45% to 21.42%, at 96.72% coverage. The paired RMSE change was -0.210 px (95% bootstrap interval, -0.212 to -0.209). Raising the confidence threshold to 0.95 reduced coverage to 34.93% without interpolation and sometimes removed the neighboring samples needed for spike rejection. These results show how preprocessing choices interact with observation support. They describe measurement error under one simulation model and do not establish performance on real animal recordings.

## 1. Introduction

Pose-estimation systems such as DeepLabCut [1] and SLEAP [2] provide landmark coordinates from which movement can be measured. The subsequent analysis still requires decisions about confidence scores, missing samples and coordinate noise. These decisions affect path length, speed and the duration available for analysis.

Position noise adds short displacements even during rest. Smoothing can reduce this accumulation, but can also shorten genuine turns. A related distance bias has been described for GPS measurements [3]. Missing data introduce a separate problem: two processing settings may estimate movement over different portions of the same recording. Comparing their errors without accounting for those portions can favor a setting that simply discards more data.

This study evaluates confidence filtering, bounded interpolation and median smoothing in ABIL, a Python application for downstream analysis of pose tables. The objective is to measure changes in coordinate error, path bias and retained time under a specified corruption model. The analysis uses the same pipeline as the application's command-line interface, dashboard and reports.

## 2. Methods

### 2.1 Simulated trajectories

Each replicate contains 1,800 frames at 30 Hz in a 640 × 480 px arena. The center follows an ellipse, x = 320 + 220 cos(phi), y = 240 + 155 sin(phi), with quintic phase easing and scheduled rests. Two additional landmarks lie at tangent offsets of +15 and -18 px. Only the center is analyzed. The three landmarks produce 5,400 rows per observation table and a separate table of the same size for ground truth.

Seeds 10000-10099 independently determine measurement noise and confidence draws. The underlying motion, frame rate and corruption schedule are identical across replicates. Gaussian noise has standard deviation 0.65 px per coordinate. Ordinary confidence scores are uniform on [0.92, 0.995] and independent of that noise. Additional corruption consists of a three-frame dropout (frames 300-302), a 45-frame dropout (900-944), six scores set to 0.3 (600-605), and a center-coordinate spike of (+250, -230) px at frame 1200. Dropouts affect all landmarks. Ground truth is used for evaluation only.

### 2.2 Preprocessing and valid intervals

The pipeline validates identifiers, frame indices and timestamps before selecting one recording, animal and landmark. It then applies confidence filtering, spike rejection, interpolation and smoothing, in that order. Raw coordinates and quality flags are retained. A score is accepted when it is at least the configured threshold; missing scores remain missing.

The isolated-spike rule requires three consecutive valid samples. It rejects the middle sample when both adjacent speeds exceed 400 px/s and the direct connection between the outer samples is within that bound. Decisions use an unchanged coordinate snapshot. Excessive transitions that remain unresolved split the trajectory into separate segments.

Interpolation is linear in elapsed time. It fills only internal gaps whose bounding valid samples are no more than 0.2 s apart, without crossing a discontinuity. Rejected spikes are not interpolated in this study. Median smoothing uses a symmetric time window within each segment. Neither operation bridges the long dropout or extrapolates beyond observed endpoints.

Movement is defined on half-open intervals between consecutive timestamps. Both endpoints must be valid and within the same segment. Unexpected frame steps or excessive elapsed gaps invalidate the interval. There is no interval after the final sample. Thus each recording has 59.9667 s of observation span, despite a nominal playback duration of 60 s.

### 2.3 Movement and observation support

Let I denote the usable interval set. The distance between consecutive processed positions, usable duration U, sampled path D and mean speed are:

![Distance, usable duration, path length and mean speed definitions](figures/equation-motion.png)

Coverage is U divided by the observation span. Directly observed support is computed from accepted original samples; interpolation may increase processed support but cannot increase observed support. No displacement is assigned across an invalid interval. The path estimate is a sum of sampled chords, rather than continuous arc length. All study measurements use pixel units.

The wider application also computes midpoint-based derivatives, time-weighted spatial occupancy and threshold-defined movement states. Those outputs are not evaluated for accuracy here. Savitzky-Golay smoothing [4] is available in the application but is not part of this experiment.

### 2.4 Experimental design and error measures

The protocol was fixed before the full run. The grid crosses confidence thresholds {0.5, 0.8, 0.95}, interpolation {off, 0.2 s} and median windows {off, 0.1 s, 0.3 s}. All 18 settings are applied to all 100 replicates. Other parameters remain at the demo preset. Thresholds 0.5 and 0.8 accept the same generated scores; the complete grid retains this expected equivalence.

Coordinate RMSE is evaluated on matching valid frames and timestamps. Signed path bias compares processed and true path length on identical usable interval keys:

![Coordinate RMSE and matched-interval path bias definitions](figures/equation-errors.png)

Here V is the matched sample set, N its size, and the reference path is evaluated on the candidate's usable intervals. Percentage bias is undefined for zero true path length. A second comparison restricts every setting to the intersection of its usable intervals with those of all other settings and truth. The duration of this common support is reported separately. Neither comparison estimates motion during unobserved periods.

Setting-level means are calculated across noise replicates. Percentile bootstrap intervals use 2,000 replicate-level resamples with seed 20261213. Individual frames are not treated as independent replicates. The prespecified paired contrast is the 0.1 s median result minus the unsmoothed result, within seed, at confidence 0.8 with interpolation off. No parameter optimum or significance test is reported. The intervals describe Monte Carlo variation conditional on the simulated trajectory.

## 3. Results

### 3.1 Coordinate error and path bias

All 1,800 planned analyses completed. The dataset contains 540,000 observation rows and 540,000 separate truth rows; the analysis uses 180,000 center samples repeatedly across settings. At confidence 0.8 with interpolation off, the 0.1 s median window reduced RMSE while leaving coverage unchanged (Table 1).

| Score | Gap (s) | Median (s) | RMSE (px) | Path bias (%) | Coverage (%) |
|---|---|---|---|---|---|
| 0.8 | off | 0 | 0.919 | 62.45 | 96.72 |
| 0.8 | off | 0.1 | 0.709 | 21.42 | 96.72 |
| 0.8 | off | 0.3 | 0.651 | 8.60 | 96.72 |
| 0.8 | 0.2 | 0.1 | 0.709 | 21.48 | 96.94 |
| 0.95 | off | 0 | 4.665 | 62.61 | 34.93 |
| 0.95 | 0.2 | 0.1 | 3.888 | 21.58 | 94.91 |

Table 1. Mean outcomes across 100 noise replicates for selected settings. Bias is calculated on each candidate's matched intervals. Coverage is the fraction of elapsed time with defined processed movement. The full grid and bootstrap intervals are supplied as CSV files.

The paired RMSE change was -0.210 px (95% interval, -0.212 to -0.209). Matched-support path bias changed by -41.020 percentage points (-41.230 to -40.796); on the common interval intersection, the change was -41.207 percentage points (-41.853 to -40.568). Figure 1 shows the full grid. The lower error at a given setting does not imply recovery of discarded observations.

![Effects of confidence filtering, interpolation and smoothing](figures/preprocessing.png)

Figure 1. Mean coordinate RMSE (A), matched-support path bias (B) and processed coverage (C). Error bars show 95% replicate-level bootstrap intervals. Thresholds 0.5 and 0.8 coincide. Solid lines indicate interpolation off; dashed lines indicate a 0.2 s gap bound.

### 3.2 Coverage and the spike-rejection interaction

Without interpolation, confidence 0.95 retained 34.93% coverage, compared with 96.72% at 0.8. The common intersection across all settings averaged 20.95 s per recording. Error and coverage therefore need to be interpreted jointly (Figure 2).

A post hoc diagnostic explains the large coordinate errors in some strict-threshold runs. The planted spike failed the 0.95 confidence threshold in 36 replicates. In 25, it and both neighbors passed, allowing the spike rule to reject it. In the remaining 39, the spike passed but at least one neighbor did not. The rule then lacked its required context and retained the coordinate. Unresolved excessive transitions still broke movement support, so the retained point could affect coordinate RMSE without contributing valid travel. This diagnostic did not change the protocol or settings.

![Coordinate error versus retained time for individual setting-replicate pairs](figures/coverage_error.png)

Figure 2. Coordinate RMSE against processed coverage. Each point represents one setting in one noise replicate; the 1,800 points are not independent recordings. Thresholds 0.5 and 0.8 overlap. High coordinate errors can persist when confidence filtering removes the local context required to identify the planted spike.

## 4. Discussion

The main effect is a reduction in noise-induced path accumulation after median smoothing. At confidence 0.8, the 0.1 s window reduced signed path bias from 62.45% to 21.42%, with 96.72% coverage in both cases. This result is specific to the trajectory and noise scale studied. Smoothing also modifies true geometry, so the same window may suppress brief movements in other recordings.

Confidence filtering interacts with subsequent processing. In this simulation, ordinary scores carry no information about Gaussian coordinate error. A stricter threshold consequently removes useful samples as well as some corrupted ones. It also disrupts the three-point context used for isolated-spike rejection. The resulting difference between coordinate RMSE and path bias is consistent with their different supports: the first is defined on samples, the second on valid intervals.

Restricting comparisons to a common interval intersection controls one source of incomparability, but can leave a small, unrepresentative subset of the recording. Candidate-matched error, common-support error and coverage answer different questions. None provides an estimate of the missing trajectory.

The principal limitation is the use of one motion pattern and one corruption mechanism. Real tracking errors may be temporally correlated, posture-dependent or associated with occlusion and identity swaps. Confidence scores may also relate to error differently. The bootstrap intervals exclude uncertainty about these mechanisms, camera geometry and biological variation. More noise realizations reduce Monte Carlo uncertainty without addressing those omissions.

Validation on real recordings would require independent landmark annotations, verified identities and held-out sessions or subjects. Behavior classification would require a separate annotation and evaluation study. The present results establish neither behavioral accuracy nor general-purpose preprocessing thresholds.

## 5. Reproducibility and software verification

The source, fixed protocol, complete result tables, resolved configurations and synthetic dataset are available in the public ABIL repository and release. The study runner calls the same analysis pipeline as the CLI and dashboard. It records source hashes and verifies checkpoint checksums before resuming. Exact commands and environment constraints are provided in the repository README and data card.

The local suite passed 117 tests without failures or skips (Windows, Python 3.13.2). Hosted checks passed on Windows and Linux with Python 3.11 and 3.13, including optional modules, publication integrity and Docker startup. Detailed execution records and verification boundaries are retained in PUBLICATION_STATUS.md.

Tests cover known-answer movement calculations, interval validity, preprocessing boundaries and export integrity. Adapter tests use constructed DeepLabCut and SLEAP fixtures. These checks verify software behavior, rather than the accuracy of an external pose model. Floating-point results may differ at the last bits after CSV parsing or changes to numerical-library versions.

## 6. Conclusion

In this simulation, median smoothing reduced coordinate error and path overestimation, while stricter confidence filtering reduced observation coverage and sometimes prevented isolated-spike rejection. Reporting error together with its sample or interval support made these effects distinguishable. Transfer to real animal tracking remains an empirical question.

## Data and code availability

Repository: https://github.com/Abhi190702/animal-behavior-intelligence-lab

Study data and application: release v0.1.0. This manuscript revision changes presentation and exposition; the protocol, dataset and numerical results are unchanged. Software and generated data are distributed under the MIT license.

## Declarations

All study data are simulated; no animal or human recordings were used. Implementation and manuscript drafting used AI assistance. This technical report is not a peer-reviewed article. No institutional affiliation or funding is asserted.

## References

1. Mathis A, Mamidanna P, Cury KM, Abe T, Murthy VN, Mathis MW, Bethge M. DeepLabCut: markerless pose estimation of user-defined body parts with deep learning. Nature Neuroscience. 2018;21:1281-1289. https://doi.org/10.1038/s41593-018-0209-y

2. Pereira TD, Tabris N, Matsliah A, et al. SLEAP: A deep learning system for multi-animal pose tracking. Nature Methods. 2022;19:486-495. https://doi.org/10.1038/s41592-022-01426-1

3. Ranacher P, Brunauer R, Trutschnig W, van der Spek SC, Reich S. Why GPS makes distances bigger than they are. International Journal of Geographical Information Science. 2016;30(2):316-333. https://doi.org/10.1080/13658816.2015.1086924

4. Savitzky A, Golay MJE. Smoothing and Differentiation of Data by Simplified Least Squares Procedures. Analytical Chemistry. 1964;36(8):1627-1639. https://doi.org/10.1021/ac60214a047
