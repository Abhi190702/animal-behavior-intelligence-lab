# Publication status and continuation

Updated 13 December 2026. User explicitly authorized public GitHub publication and specified Abhi190702.

- Project-local Git repository initialized on codex/publication. Parent Desktop repository untouched.
- Authenticated GitHub identity verified through existing Git Credential Manager credentials; no token printed or stored in project files.
- Public repository created: https://github.com/Abhi190702/animal-behavior-intelligence-lab
- Full study completed: outputs/publication-study-full; command `python scripts/run_publication_study.py --output outputs/publication-study-full --replicates 100 --workers 4`. All 100 replicates and 1,800 configurations completed in 978.25 s, with 540,000 observation rows and 540,000 truth rows. All 30 frozen protocol/source hashes matched.
- Initial sequential execution was stopped after two completed replicates solely to add bounded process concurrency. It is preserved in outputs/publication-study. Full execution uses a new output directory and unchanged scientific protocol. No outcome-based adjustment was made.
- Nine-page manuscript, HTML paper, figures, data card and plain-language guide generated from the completed results. PDF rendered with Poppler and visually inspected; table layout and figure readability repaired. Poppler emitted a generic Symbol-font notice, but inspected content rendered without missing glyphs or clipping.
- Source pushed to codex/publication. Hosted run 49076560550 passed all seven jobs: four Windows/Linux 3.11/3.13 core combinations, optional features, a 36-analysis study smoke run, and Docker build/doctor/live HTTP health.
- Final local suite: **117 passed**, zero failures/errors/skips, 211.15 s console time (211.119 s JUnit suite time). Ruff check/format, pip check, build and doctor passed.
- Artifact audit passed: 100 complete seeds, 1,800 rows, finite metrics, coverage/support bounds, expected threshold equivalence, bootstrap bounds, 21 artifact checksums and 16 local site links. Included example recording was analyzed through the CLI and exported successfully.
- Static result home and HTML manuscript inspected in the local browser; both chart images loaded. No browser file download was attempted during publication work.
- GitHub Pages is configured for Actions at https://abhi190702.github.io/animal-behavior-intelligence-lab/. Final artifact push, release upload and public deployment checks remain pending.

Dataset ZIP: 32,957,930 bytes; SHA-256 `5503589af433dd2cadcfc828d368d746982b2f1110865f4c0dac31f2c804ebd6`. The study is complete and need not be rerun to resume publication. Results are conditional on one synthetic trajectory; a post hoc diagnostic explains retained spike coordinates in 39 strict-threshold replicates without changing the protocol or settings.

Remaining publication work: push final generated artifacts, observe hosted CI and Pages, upload the release assets and verify public URLs/checksums. Keep the local environments, caches, private datasets and trusted executable model registry out of Git.
