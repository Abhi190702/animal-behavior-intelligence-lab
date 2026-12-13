# Contributing

Use a project virtual environment and install `.[dev]`. Optional format, video and learning tests use `.[poseio,video,ml]`.
Run `python -m ruff check .`, `python -m ruff format --check .`, `python -m pytest -q`, and `python -m build`.
If your machine's default temporary directory is restricted, use a new project-local `--basetemp outputs/test-tmp`.

Preserve interval semantics and the known-answer fixtures. Add an independent mathematical fixture for a scientific change, and explain any changed expectation. Do not use pipeline output as its own expected answer. Keep thresholds, package defaults, examples, UI, and methodology synchronized. Never add a second calculation implementation in a UI or report.

Keep datasets, videos, personal identifiers, credentials and generated models out of Git. Contributing code does not grant a license to redistribute third-party animal recordings. Distinguish synthetic demonstrations, constructed adapter fixtures, and actual upstream integration tests. No target ML accuracy is an acceptance criterion.
