# Scientific and software limitations

This is a tested prototype, not a certified instrument. A single selected 2D landmark does not capture all body motion. Camera motion, perspective, occlusion, lens distortion and identity switches can invalidate interpretation. Positive uniform calibration does not fix these problems.

Finite-sampling chords underestimate unseen curved travel; noise can increase apparent travel. Interpolation reconstructs plausible coordinates without observing them. Smoothing changes trajectory geometry. No travel is estimated across unresolved gaps. Dwell and zone distance use left endpoints rather than exact boundary crossing. Heuristic states are operational movement labels, not diagnoses, anxiety scores or validated behavioral categories.

DLC/SLEAP tests use constructed files and verified documented layouts. No user-supplied real animal recording or actual upstream export was available for external validity checks. Native model training/inference, arbitrary multi-animal identity repair, body-orientation estimation, 3D and live cameras remain outside the requested first version.

Video export is conditional on local codecs and explicit constant-rate correspondence. Nominal decoder FPS is not proof of constant timing. Variable-frame-rate timestamp preservation is unsupported. Browser playback is separate from successful encode/decode and requires its own evidence.

ML uses a small fixed baseline, strict external annotation windows and independent groups. Synthetic evaluation demonstrates software behavior only. Few groups, missing classes, biased annotations, reused subjects and mismatched acquisition conditions constrain conclusions. Trusted local joblib models are executable artifacts; registry checks do not make hostile serialization safe.

Default resource caps target a laptop but are not benchmarks. Large analyses may be slow. No unattended cleanup removes another active session; reset is scoped to an owned session. Close-and-abandon sessions can retain local files until deliberate owner cleanup. The checkout-root Streamlit launch is distinct from wheel-only CLI use.

For native inference later: select a documented compatible estimator runtime, acquire a real licensed model and representative recording, verify coordinate/time metadata and confidence semantics, add isolated extras and meaningful upstream integration tests, then compare predictions to independent annotation. Do not download weights or make scientific claims merely to fill an interface button.
