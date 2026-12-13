# ABIL 0.1.0: application, synthetic study and technical manuscript

This prerelease contains the complete CPU-based movement-analysis application, CLI and Streamlit dashboard, tests, documentation, synthetic sample data and reproducible research results.

The prespecified study comprises 100 independent noise realizations of one fixed synthetic trajectory, 540,000 observation rows plus 540,000 separate truth rows, and 1,800 pipeline analyses. It compares confidence filtering, bounded interpolation and median smoothing with matched-support error and retained time. It is not a study of 100 animals and does not validate biological behavior classification.

Assets:

- `synthetic-dataset.zip`: all 100 observation/truth recordings and their metadata/configurations.
- `paper.pdf`: technical manuscript with executed results, methods, uncertainty and limitations; not peer reviewed.
- `publication-artifacts.zip`: manuscript source, figures, result CSVs, study protocol, data card, plain-language guide and checksums.
- Python wheel and source archive: installable application.

The repository and result website provide the exact reproduction commands. `PUBLICATION_STATUS.md` records observed local and hosted verification. The static website does not host a live Streamlit service; run the Python dashboard locally.

No real recordings, personal datasets, credentials, environments or executable trained-model files are included. Native neural pose inference, multi-animal identity repair and 3D reconstruction are outside this release.
