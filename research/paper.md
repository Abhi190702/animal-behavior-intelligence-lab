# Animal Behavior Intelligence Lab: coverage-aware movement analysis and a reproducible synthetic sensitivity study

**Technical manuscript, version 0.1.0 - 13 December 2026**

Project: Animal Behavior Intelligence Lab (ABIL). Maintainer: Abhi190702. Prepared with AI-assisted engineering and writing. This is a software methods and simulation report, not a peer-reviewed article. No institutional affiliation, ethics approval, DOI, biological discovery or real-animal validation is asserted.

## Abstract

Animal pose predictions require careful treatment of missing observations, confidence scores and time support before they can support movement summaries. ABIL provides a shared Python analysis pipeline exposed through a command-line interface, Streamlit dashboard, sensitivity experiments and reproducible reports. We evaluated preprocessing on 100 independent noise realizations of one fixed synthetic trajectory, comprising 540,000 observation rows and an equal number of separate truth rows. A prespecified factorial grid evaluated 1,800 analyses using three confidence thresholds, two interpolation choices and three median-smoothing settings. At confidence 0.8 with interpolation disabled, mean coordinate RMSE changed from 0.919 px without smoothing to 0.709 px with a 0.1 s median window. Matched-support path bias changed from 62.45% to 21.42%. The paired change in RMSE was -0.210 px (95% Monte Carlo bootstrap interval -0.212 to -0.209). Processed coverage at those settings was 96.72%. These estimates are conditional on the simulator; scores are not calibrated and motion diversity is absent. The contribution is an auditable analysis workflow with explicit observation support and reproducible sensitivity evidence, rather than a new pose estimator or biologically validated behavior classifier.

## 1. Introduction

Pose estimation transforms video into landmark coordinates. DeepLabCut demonstrated markerless estimation of user-defined body parts [1], and SLEAP provides a system for multi-animal pose tracking [2]. Their predictions are inputs to subsequent measurement. Coordinate availability alone does not establish whether the estimates are accurate, whether identities remained stable, or whether an apparent movement arose from tracking noise. ABIL addresses this downstream measurement stage; it does not reproduce or benchmark either pose network.

The numerical distinction matters. A noisy stationary point can accumulate positive path length because distances cannot cancel. Differentiation amplifies high-frequency coordinate errors. Conversely, smoothing can shorten corners and suppress real brief movements. Work on positional measurement error in GPS trajectories illustrates how recorded distance can exceed true distance [3]; this motivates attention to measurement error but does not transfer GPS-specific results to animal tracking.

Missing observations create another problem: two configurations may report different distances simply because they retain different time intervals. A smaller error computed over less time is not necessarily a better reconstruction. ABIL therefore pairs every movement estimate with usable, directly observed, reconstructed and unobserved time. Its sensitivity study compares distances on identical interval keys and also reports a common intersection across settings.

The engineering objectives were to establish one scientific pipeline, make the full synthetic-demo-to-report workflow executable on a CPU, implement narrow explicit adapters, and document the boundaries of inference. The study asks how filtering, short-gap interpolation and median smoothing change coordinate error, path bias and coverage under a fixed corruption model. It does not seek a globally optimal parameter choice or test a biological hypothesis.

## 2. Software and scientific methods

### 2.1 Data contract and selection

The canonical long-format table contains recording identifier, animal identifier, keypoint, frame, timestamp in seconds and pixel coordinates. Confidence is optional and remains missing when unavailable. Metadata records source type, coordinate convention, dimensions, timing, calibration and provenance. The pipeline validates numeric values, integer frame indices, duplicate keys, chronological consistency and agreement of frame-to-time mappings across landmarks. It preserves raw coordinates, source rows and auxiliary fields.

Each analysis explicitly selects one recording, one animal and one keypoint. A batch processes recordings separately. Multiple animals or landmarks are not pooled into an artificial trajectory. Import adapters support canonical CSV, the documented three-header DeepLabCut CSV layout, and specified SLEAP Analysis HDF5 layouts. Ambiguous scorers, axes and identities require explicit configuration. The current adapter checks use constructed fixtures, not independent real exports from those tools.

### 2.2 Time support and validity

For samples at times t_i and t_(i+1), the analysis interval is [t_i, t_(i+1)) with duration dt_i = t_(i+1) - t_i. No extra interval follows the last sample. A 1,800-frame, 30 Hz recording therefore has 59.9667 s of observation span, although its nominal playback duration is 60 s. Both interval endpoints must be valid and belong to the same continuous segment. Unexpected frame jumps and excessive elapsed gaps break support.

Processed usable duration U is the sum of valid dt_i values. Observation span T equals U plus unobserved duration. Coverage is U/T when T is positive. Directly observed support is calculated from accepted original observations before reconstruction; interpolation cannot increase it. All-invalid tracking remains a reportable quality condition, with movement rates unavailable rather than zero. These definitions prevent a missing point from becoming a fabricated origin or a missing interval from becoming stationary behavior.

### 2.3 Preprocessing

The fixed order is validation, missing/confidence flags, isolated-spike and discontinuity handling, bounded interpolation, within-segment smoothing, then interval calculations. Confidence acceptance is score greater than or equal to the selected threshold. Scores remain source-native quantities, not probabilities of correctness.

An optional speed bound identifies an isolated spike only when both adjacent transitions exceed the bound while the direct neighbor connection is plausible. This decision uses an unchanged snapshot. Sustained excessive transitions create boundaries instead of indiscriminately deleting points. Linear interpolation uses timestamps, operates only on bounded internal gaps and never bridges a hard discontinuity. Leading or trailing missing data are not extrapolated. Reconstructed points retain explicit flags and receive no invented confidence score.

Median smoothing uses a symmetric duration window inside each continuous segment. The application also provides Savitzky-Golay smoothing, a local polynomial approach [4], with explicit regular-spacing checks and a recorded odd sample window. Savitzky-Golay was not evaluated in this study. The selected processed positions drive all downstream movement quantities, so preprocessing changes are scientifically consequential and visible in the resolved configuration.

### 2.4 Kinematic measurements

For valid consecutive processed positions p_i, displacement d_i = ||p_(i+1) - p_i||_2 and speed v_i = d_i/dt_i. Total sampled path D = sum(d_i), and duration-weighted mean speed equals D/U. This sampled path is not the exact continuous arc length. A duration-weighted median speed uses cumulative interval duration. Maximum speed is the largest valid interval estimate.

Tangential acceleration is the change in scalar speed divided by the separation of adjacent interval midpoints. It is not vector acceleration. Movement heading uses atan2(-dy_image, dx) for top-left-origin image coordinates; zero displacement has no heading. Principal angular changes lie within a wrapped half-turn range and angular velocity divides that change by midpoint separation. Derivatives never cross missing support. Movement heading is distinct from anatomical body orientation.

Calibration applies a positive supplied cm-per-pixel factor consistently to distances and derivatives; coordinates remain in original pixels. Calibration does not correct lens distortion or perspective. This study uses pixels throughout. Segment displacement, sampled path and straightness are reported separately; a whole-record displacement is not divided by a path containing unobserved gaps.

### 2.5 Spatial analysis and operational states

The arena uses supplied image-coordinate bounds. Center, periphery, outside and unknown remain distinct; optional nonoverlapping custom rectangles are supported. Each usable interval assigns its duration and displacement to its starting zone. This is a finite-sampling approximation, not an exact intersection of the continuous trajectory with zone boundaries. Occupancy is time-weighted, and transitions cannot cross unobserved support.

The heuristic state order is Unknown for unusable support, then Immobile according to configured speed thresholds, then Turning when angular magnitude crosses its threshold, otherwise Locomotion. Optional hysteresis uses distinct entry and exit speeds. A single pass changes short bouts to Unknown rather than merging across gaps. Unknown caused by short-bout abstention is distinguished from unobserved tracking. These labels describe operational movement patterns; they do not identify grooming, anxiety, stress or emotion. No state-classification accuracy is claimed in this manuscript.

### 2.6 Synthetic design

The protocol was written before the full run. Seeds 10000 through 10099 generate independent corruption draws on the unchanged ABIL demonstration. Each recording has three landmarks sampled for 1,800 frames at 30 Hz. The center follows an ellipse with x = 320 + 220 cos(phi) and y = 240 + 155 sin(phi), with quintic phase easing and scheduled rest periods. Nose and tail-base points are tangent offsets of +15 and -18 px. All replicates share this geometry and timing.

Gaussian coordinate noise has SD 0.65 px per axis. Ordinary scores are uniform from 0.92 to 0.995 and independent of that noise. Each replicate also contains three consecutive missing frames, a separate 45-frame dropout, six low-score frames at 0.3, and a single center spike offset by (+250, -230) px. Corruption locations and severity are fixed. Ground truth is stored separately and is used only to evaluate synthetic measurements, never to repair the observations.

The 18 settings cross confidence thresholds 0.5, 0.8 and 0.95; interpolation disabled or bounded to 0.2 s; and median smoothing disabled, 0.1 s or 0.3 s. Other settings remain the demo preset, including a 400 px/s spike bound and explicit arena geometry. Because no generated score lies between 0.5 and 0.8, those thresholds are expected to produce equivalent observations. The study includes this redundancy transparently rather than treating 18 rows as 18 distinct independent methods.

### 2.7 Outcomes and uncertainty

Coordinate RMSE is sqrt(mean(||p_processed - p_truth||_2^2)) on matched valid frames with matching timestamps. It is Euclidean two-dimensional RMSE, not per-axis RMSE. Candidate-matched path bias is 100*(D_processed - D_truth)/D_truth on exactly the same usable start/end frame and timestamp keys. Zero truth distance makes percentage bias undefined. The full-record truth path is retained separately. For cross-setting comparisons, shared-support bias uses the intersection of all usable intervals across the 18 settings and truth. Its duration is always reported.

We calculate setting-level means across the 100 noise replicates. Percentile bootstrap intervals use 2,000 recording-level resamples and fixed seed 20261213. Frames are not resampled as independent observations. A prespecified paired contrast subtracts no-smoothing outcomes from 0.1 s median outcomes within the same replicate at confidence 0.8 with interpolation disabled. No significance test, post hoc optimal setting or biological population inference is reported. Intervals quantify Monte Carlo variation conditional on this one simulated trajectory.

## 3. Results

### 3.1 Executed study and data accounting

The completed study contains 100 noise realizations, 540,000 observation rows and 540,000 separate truth rows. Only the 180,000 center samples feed the repeated analyses; the two other landmarks are retained as adapter-ready sample data. All 1,800 planned configurations completed. The nominal playback total is 100 minutes, representing repeated simulated motion rather than observed animal behavior. The compressed dataset contains all per-recording observations, truth, metadata, corruption descriptions and settings.

### 3.2 Preprocessing effects

| Score | Gap (s) | Median (s) | RMSE (px) | Path bias (%) | Coverage (%) |
|---|---|---|---|---|---|
| 0.8 | off | 0 | 0.919 | 62.45 | 96.72 |
| 0.8 | off | 0.1 | 0.709 | 21.42 | 96.72 |
| 0.8 | off | 0.3 | 0.651 | 8.60 | 96.72 |
| 0.8 | 0.2 | 0.1 | 0.709 | 21.48 | 96.94 |
| 0.95 | off | 0 | 4.665 | 62.61 | 34.93 |
| 0.95 | 0.2 | 0.1 | 3.888 | 21.58 | 94.91 |

Table 1. Selected prespecified settings. Values are means across 100 replicates. RMSE is in px, path bias is a signed percentage on candidate-matched intervals, and coverage is processed usable time divided by observation span. The complete 18-setting table and bootstrap intervals accompany the manuscript.

At confidence 0.8 with interpolation disabled, the paired 0.1 s median contrast changed RMSE by -0.210 px (95% interval -0.212 to -0.209), matched-support path bias by -41.020 percentage points (-41.230 to -40.796), and shared-support path bias by -41.207 percentage points (-41.853 to -40.568). These comparisons use the same seed on each side. They describe the simulator and should not be interpreted as proof that smoothing improves every real recording.

![Preprocessing effects with uncertainty](figures/preprocessing.png)

Figure 1. Mean coordinate RMSE, candidate-matched path bias and processed coverage for all settings. Error bars are recording-level percentile bootstrap 95% intervals. Thresholds 0.5 and 0.8 overlap by construction. Gap labels distinguish interpolation off from a maximum 0.2 s bounding interval.

### 3.3 Support and interpretation

Mean shared-intersection duration was 20.95 s per recording. Confidence 0.95 without interpolation and smoothing retained 34.93% processed coverage, compared with 96.72% at confidence 0.8 without interpolation and smoothing. A confidence score that is independent of the ordinary coordinate noise cannot justify treating its highest values as calibrated accuracy estimates. This design makes the loss of support especially visible.

A post hoc diagnostic audit explains the elevated coordinate RMSE at threshold 0.95. The planted spike was below threshold in 36 replicates. In 25, the spike and both neighbors passed confidence filtering and the conservative isolated-spike rule rejected it. In the other 39, the spike passed but at least one neighbor did not, so the rule lacked its required context and retained that coordinate. Coordinate RMSE includes such valid isolated samples; unresolved excessive transitions break movement support instead of becoming valid travel. Thus coordinate error and interval-based path error describe different supports. These counts explain an observed interaction; they were not a prespecified outcome, and no parameters were changed in response.

![Coverage and error by replicate](figures/coverage_error.png)

Figure 2. Each point is one configuration in one noise replicate. Coordinate error must be interpreted together with retained time. The same replicate appears repeatedly across settings; the 1,800 plotted points are not 1,800 independent recordings.

The full configuration table includes Unknown-state duration, observed support, reconstructed support, matched truth path, and shared-intersection path. The heuristic states are sensitive to coordinate fluctuations and minimum-bout abstention. The paper does not use their visual plausibility or the separate optional supervised-learning demo as evidence of biological accuracy.

### 3.4 Engineering verification

The final local all-extras suite executed 117 tests with zero failures, errors or skips on Windows with Python 3.13.2. A prior isolated core-only wheel verification passed 99 tests with 12 expected optional-dependency skips. CLI demo, analysis, sensitivity, reports, synthetic ML and local video overlay workflows were executed. Hosted CI and Pages status are recorded separately in PUBLICATION_STATUS.md. The local Docker engine was unavailable; a separate hosted Docker build, CLI doctor and running dashboard health check subsequently passed. A browser report download was denied by its permission gate; no workaround was attempted.

The pipeline has independent known-answer fixtures for time support, interpolation, kinematics, spatial boundaries and heuristic transitions. Export checks verify strict JSON, checksums, ZIP membership and safe report rendering. These checks establish specified software behavior; they do not establish the validity of a camera setup, pose model, real animal identity or behavioral annotation.

## 4. Discussion

The study supports a practical methodological point: reporting a movement number without its time support hides a major part of the measurement process. A stricter confidence threshold can reduce path length through discarded intervals. Interpolation can increase processed support without creating new direct observations. Smoothing can reduce jitter-induced path accumulation while also altering true short-timescale geometry. ABIL makes these mechanisms inspectable through raw and processed coordinates, interval flags, resolved configuration and matched-support comparisons.

The observed changes are conditional on low-amplitude independent Gaussian noise plus deterministic corruption events. Real pose errors can be correlated across time and landmarks, linked to posture or occlusion, and accompanied by identity swaps. Real confidence scores may have useful relationships with error or may be poorly calibrated. The synthetic confidence mechanism intentionally does not model those relationships. Therefore the result is a software benchmark and sensitivity illustration, not a recommendation to use a particular confidence threshold or smoothing window for all animals.

The shared intersection improves comparability but can itself be small and unrepresentative. An estimate on that intersection describes only common support; it cannot recover the missing trajectory. Candidate-matched metrics, full-record truth and coverage are retained together so readers can see this trade-off. The bootstrap interval becomes narrow with repeated noise draws, yet it does not account for uncertainty in the simulator, camera geometry, annotation or biological population. Increasing synthetic sample count cannot remove those limitations.

The optional supervised workflow uses local annotated recordings, group-based validation and fold-contained imputation. Its demonstration labels are deliberately simple synthetic regimes. An excellent score there demonstrates a working learning path, not performance on animal behavior. Meaningful external validation would require independent recordings, subject-level separation where appropriate, prespecified annotation guidelines, annotator agreement, and evaluation of class coverage and domain shift. No such study was performed here.

## 5. Reproducibility and availability

Source, documentation, manuscript and result tables are prepared for the public repository https://github.com/Abhi190702/animal-behavior-intelligence-lab. A versioned release carries the full synthetic dataset and publication artifacts. Publication status and actual hosted-check evidence are recorded separately in PUBLICATION_STATUS.md; a prepared URL is not evidence that deployment has succeeded.

Reproduction begins with Python 3.11 or newer, a project virtual environment and installation of the package with development and research extras. Run `python scripts/run_publication_study.py --output outputs/reproduced-study --replicates 100 --workers 4`, then `python scripts/build_publication.py --study outputs/reproduced-study`. The runner records source hashes and refuses to resume if the protocol or source changes. Checkpoints verify data and result checksums. Completed outputs contain per-replicate results, aggregate tables, paired contrasts and software versions.

The scientific computation is shared through `run_analysis`; the research script does not implement an alternate movement estimator. Reports export the same analysis results used by the CLI and dashboard. Exact floating-point identity across future numerical-library versions is not promised. The recorded environment supports numerical reproduction with appropriately chosen tolerances.

## 6. Limitations and next validation study

This study contains no real animals, real videos, real pose-model predictions or human behavioral labels. All 100 replicates share one motion pattern, corruption schedule, frame rate and noise scale. The amount of tabular data is substantial for a demonstration but does not create biological diversity. The benchmark evaluates only a selected center point in 2D with fixed camera geometry.

The adapters cover documented subsets of export formats; native SLEAP projects, neural pose inference, pose-network training, identity repair, 3D reconstruction and camera calibration are outside the implemented scope. The application requires explicit video correspondence and constant-rate assumptions before overlays. Browser playback, codec availability and Docker execution depend on the local environment. Unperformed checks remain identified as such.

A credible next study should use permissioned, representative recordings with independently verified identities and manually labeled landmarks. It should vary species, motion regime, camera geometry, occlusion and frame rate; characterize score-error calibration; prespecify analysis parameters on development recordings; and evaluate held-out subjects or sessions. A separate behavior-classification study should use independent annotations and report agreement and class-specific errors. Those are future requirements, not claims of this release.

## 7. Conclusion

ABIL implements an auditable route from pose tables to movement summaries, sensitivity experiments and self-contained reports. The executed synthetic study quantifies preprocessing effects while preserving the distinction between observed, reconstructed and unavailable time. Its contribution is transparent scientific software and reproducible simulation evidence. Biological interpretation requires separate real-data validation.

## Declarations

Data provenance: all study data were generated locally by the disclosed simulator. No private recording was uploaded. Software and generated synthetic data use the repository MIT license. No funding, institutional endorsement, animal ethics approval or peer review is claimed. Maintainer identity follows the requested GitHub account; formal authorship and institutional metadata should be reviewed before any journal or conference submission. AI assistance was used for implementation, verification and manuscript drafting. Human scientific review remains necessary before external scholarly submission.

## References

1. Mathis A, Mamidanna P, Cury KM, Abe T, Murthy VN, Mathis MW, Bethge M. DeepLabCut: markerless pose estimation of user-defined body parts with deep learning. Nature Neuroscience 21, 1281-1289 (2018). https://doi.org/10.1038/s41593-018-0209-y

2. Pereira TD, Tabris N, Matsliah A, et al. SLEAP: A deep learning system for multi-animal pose tracking. Nature Methods 19, 486-495 (2022). https://doi.org/10.1038/s41592-022-01426-1

3. Ranacher P, Brunauer R, Trutschnig W, van der Spek SC, Reich S. Why GPS makes distances bigger than they are. International Journal of Geographical Information Science 30(2), 316-333 (2016). https://doi.org/10.1080/13658816.2015.1086924

4. Savitzky A, Golay MJE. Smoothing and Differentiation of Data by Simplified Least Squares Procedures. Analytical Chemistry 36(8), 1627-1639 (1964). https://doi.org/10.1021/ac60214a047
