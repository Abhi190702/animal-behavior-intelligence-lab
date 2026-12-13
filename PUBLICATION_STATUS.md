# Publication status and continuation

Updated 13 December 2026. User explicitly authorized public GitHub publication and specified Abhi190702.

- Project-local Git repository initialized on codex/publication. Parent Desktop repository untouched.
- Authenticated GitHub identity verified through existing Git Credential Manager credentials; no token printed or stored in project files.
- Public repository created: https://github.com/Abhi190702/animal-behavior-intelligence-lab
- Full study running: outputs/publication-study-full; command `python scripts/run_publication_study.py --output outputs/publication-study-full --replicates 100 --workers 4`.
- Initial sequential execution was stopped after two completed replicates solely to add bounded process concurrency. It is preserved in outputs/publication-study. Full execution uses a new output directory and unchanged scientific protocol. No outcome-based adjustment was made.
- Manuscript template and plain-language guide prepared; final values await full execution. These files are not evidence of completed publication.
- Five new bootstrap statistical checks passed. Final combined suite, paper rendering, push, release, Pages and hosted CI remain pending.

Resume by checking the study process/checkpoints before starting another run. Source hashes intentionally protect resume; do not edit scientific source or runner during execution. Never report 100-replicate results until study_summary.json says complete and all checkpoints/checksums are verified.
