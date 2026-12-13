# Synthetic measurement-error study, protocol v1

Fixed before executing this study, 13 December 2026.

- Question: How do confidence filtering, bounded interpolation and median smoothing change coordinate error, path bias and retained observation time?
- Simulator: the unchanged ABIL geometric demonstration. One fixed 60 s nominal, 30 Hz elliptical trajectory with rest phases, three landmarks and a 640 x 480 pixel arena. Only the center landmark is analyzed.
- Replicates: seeds 10000 through 10099 inclusive. Each independently draws coordinate noise (Gaussian SD 0.65 px) and scores (uniform 0.92 to 0.995). Geometry, dropout locations and corruption severity are fixed. These are 100 noise realizations, not animals or independent motion patterns.
- Corruption: 3-frame and 45-frame dropouts, 6 low-score frames, one isolated center-coordinate spike. Details are exported with each recording.
- Grid: confidence {0.5, 0.8, 0.95}; interpolation {off, 0.2 s}; median window {off, 0.1 s, 0.3 s}. All 18 settings run on all 100 replicates. Other settings are the unchanged demo preset.
- No outcome-dependent parameter changes, exclusions, early stopping or selection of an optimal setting. A failed replicate blocks completion and remains visible.
- Primary descriptive outcomes: Euclidean coordinate RMSE in pixels, signed percentage path bias on candidate-matched intervals, processed coverage and directly observed time. Shared-intersection path bias is reported alongside candidate-matched bias to expose changes in support.
- Unit of Monte Carlo uncertainty: recording/noise replicate, never individual frame. Report means and percentile bootstrap 95% intervals with 2,000 resamples, fixed bootstrap seed 20261213. These quantify simulation uncertainty conditional on this one trajectory and corruption mechanism; they are not biological confidence intervals.
- Planned paired contrast: 0.1 s median minus no smoothing at confidence 0.8 with interpolation off, paired within seed. No significance testing or multiplicity-adjusted superiority claim.
- Confidence scores in this simulator are independent of ordinary Gaussian coordinate noise. Thus stricter thresholds can discard otherwise equally informative points. Thresholds 0.5 and 0.8 are expected to agree because no generated scores fall between them. This is a documented simulator limitation, not a finding about real pose models.
- Data size: 540,000 observation rows plus 540,000 separate truth rows; 180,000 center samples analyzed repeatedly across 1,800 configurations. Repeated truth tables do not add independent information.
- Availability: generated CSVs and metadata packaged separately from code; per-replicate results, protocol, aggregate tables, figures, manuscript and checksums retained. No real recordings or private datasets are used.
