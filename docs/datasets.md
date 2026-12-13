# Working with independently acquired real data

Obtain a recording and its pose predictions through an authorized source. Record acquisition FPS/timestamps, dimensions, crop/resize transforms, video frame numbering, animal/track identity, keypoint definitions, estimator version and native score meaning. Record dataset title, source URL, citation and license if known. ABIL does not fetch metadata URLs or redistribute data automatically.

Use a stationary top-down camera and one selected track/landmark for each analysis. Confirm that the chosen pose track has continuous identity. `animal_0` is only a local label; repeated labels across files are not proof of the same subject. Do not silently combine coordinate spaces, recordings or animals.

1. Preview the CSV or choose the exact DLC/SLEAP adapter.
2. Map fields explicitly; supply timestamps or verified FPS/frame offsets.
3. Inspect flags and scores before enabling filtering. Scores from different estimators are not calibrated onto one universal scale.
4. Supply original-image arena geometry only if known. Without it, kinematics still works.
5. Calibrate using measured pixel and physical lengths if appropriate. Keep threshold units consistent.
6. Run conservative settings first, then use sensitivity to inspect coverage and measurement changes. Real-data sensitivity has no accuracy claim without independently justified truth.
7. Export the full reproducibility bundle and retain source data separately under its own access policy.

Do not upload sensitive recordings to external services merely to use this project. The application stores uploads locally within its managed session workspace. Limits default to 100 MiB tracking, 500 MiB video, two million normalized rows and 36 sensitivity settings; they are safeguards, not performance guarantees.

For supervised work, annotations must be externally supplied half-open labeled intervals with documented annotator/source and label vocabulary. Preserve independent recording or globally stable subject groups. See the collection manifest and training requirements in [ML documentation](ml.md).
