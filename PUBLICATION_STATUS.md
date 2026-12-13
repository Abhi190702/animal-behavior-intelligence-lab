# Publication status — published and verified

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
- GitHub Pages deployed successfully: https://abhi190702.github.io/animal-behavior-intelligence-lab/ (run 49077627771). Public HTTP checks returned 200 with byte-for-byte SHA-256 matches for the home page, HTML paper, PDF, aggregate CSV, primary figure and interactive example report.
- Public prerelease v0.1.0 created: https://github.com/Abhi190702/animal-behavior-intelligence-lab/releases/tag/v0.1.0. All five assets uploaded and GitHub's stored SHA-256 digests matched local dataset ZIP, PDF, publication ZIP, wheel and source archive.
- Published scientific/artifact commit: `d72839a0b4481f43eb0880b32eb321ba2bc9c5d8`. Its hosted CI run 49077627809 completed successfully, including the committed publication integrity audit. Later documentation/deployment maintenance does not change the frozen study results or release assets.

Dataset ZIP: 32,957,930 bytes; SHA-256 `5503589af433dd2cadcfc828d368d746982b2f1110865f4c0dac31f2c804ebd6`. The study is complete and need not be rerun to resume publication. Results are conditional on one synthetic trajectory; a post hoc diagnostic explains retained spike coordinates in 39 strict-threshold replicates without changing the protocol or settings.

Evidence is preserved in docs/publication_verification.json, research/local_verification.json, research/hosted_verification.json and research/publication_manifest.json. Temporary API connection resets occurred during verification; a subsequent public REST read succeeded and all five digest comparisons passed. No credentials were exposed or stored in the repository.

The requested source, study, results website, manuscript and release are published. The public site is static; the Streamlit application runs locally. Real-animal validation, actual upstream DLC/SLEAP recordings, browser file-picker/video playback checks and the previously denied local browser report download remain outside verified claims. Local Docker remains unavailable, but hosted Docker build and runtime health passed. No private data, environments, caches or executable model registry were committed.

## Manuscript revision 2

The user requested a more professional paper style. The manuscript was revised from nine pages / 3,322 whitespace-delimited words to five pages / 2,228 words. Changes include a shorter title, tighter exposition, serif typography, numbered equations, unshaded tables, compact labeled figures, hanging references and a matching web reading layout. Synthetic-study limits, post hoc diagnostic labeling and AI-assistance disclosure remain explicit.

All five rendered PDF pages were inspected. Ruff check/format and the publication audit passed (23 artifact hashes, 19 local links). The aggregate results, replicate results, study summary, execution protocol, fixed protocol and failure-mode counts retained their exact previous SHA-256 values. The scientific pipeline and application tests were not changed. Revision assets are published alongside the original release artifacts so the first manuscript remains available.
