# Executed synthetic example

The seed-42 demo has 5400 landmark rows (1800 each for center, nose and tail_base), 30 Hz nominal timing and a 640×480 synthetic arena. Noise, dropouts, native scores and one isolated center spike are present only in observations. Clean coordinates and the corruption log are separate artifacts.

Using `configs/demo.yaml` and the shared pipeline, the actual CLI run measured:

| Quantity | Observed result |
|---|---:|
| First-to-last observation span | 59.9666666667 s |
| Nominal playback | 60 s |
| Directly observed usable support | 58.0000000000 s |
| Processed usable support | 58.1333333333 s |
| Unobserved support | 1.8333333333 s |
| Processed coverage | 96.94274597% |
| Sampled processed path | 2196.9222577315 px |
| Duration-weighted mean speed | 37.7910938830 px/s |
| Duration-weighted median speed | 28.2993306236 px/s |
| Maximum usable interval speed | 152.2409821354 px/s |

The 18-configuration sensitivity run retained a shared usable intersection of **20.4 seconds** across all settings. Each configuration's truth error uses its own exactly matched usable interval support; the shared-intersection columns allow a separate common-support comparison. No configuration is called an unbiased optimum. Fixed evaluation seeds 123 and 456 are tested separately without selecting settings on their truth.

These are software-demonstration results from synthetic noisy positions, not measurements of a real animal. Estimated path over usable support is not true total travel. Full details, flags and software versions are in the generated report and manifest. Reproducible commands and current accessible artifact paths are recorded in `docs/verification.md`.

The optional 30-frame synthetic video fixture was encoded and redecoded at **640×480, 10 FPS, MJPG AVI**. The exported annotation also redecoded all 30 frames with unchanged dimensions. Local codec verification does not establish browser playback support.

See `docs/ml_verification.md` for the separate six-recording synthetic supervised workflow. Its simulated regime labels are not the heuristic state output and are not human validation.
