"""Session-owned storage and import helpers, also exercised outside the UI."""

import hashlib
import json
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

from abil.config import AnalysisConfig
from abil.errors import InputValidationError
from abil.schemas import TrackingDataset


def session_workspace(root: str | Path = ".abil/sessions") -> Path:
    """Create an unguessable owned session directory, never following symlink roots."""
    root = Path(root).absolute()
    if root.is_symlink() or any(p.is_symlink() for p in root.parents):
        raise InputValidationError("Session workspace must not traverse a symlink")
    root.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix="session-", dir=root))
    (path / ".abil-session").write_text(path.name, encoding="utf-8")
    return path


def reset_workspace(path: str | Path) -> None:
    """Remove exactly one generated session with its matching ownership marker."""
    path = Path(path).absolute()
    if path.is_symlink() or any(p.is_symlink() for p in path.parents):
        raise InputValidationError("Refusing symlink workspace cleanup")
    marker = path / ".abil-session"
    if (
        not path.name.startswith("session-")
        or not marker.is_file()
        or marker.read_text(encoding="utf-8") != path.name
    ):
        raise InputValidationError("Refusing cleanup of an unowned workspace")
    shutil.rmtree(path)


def save_upload(workspace: Path, content: bytes, original_name: str, limit: int) -> Path:
    """Keep a display name separate from a generated local file name."""
    if len(content) > limit:
        raise InputValidationError(f"Upload exceeds the {limit / 1024**2:g} MiB limit")
    suffix = Path(original_name).suffix.lower()
    if suffix not in {".csv", ".json", ".yaml", ".yml", ".h5", ".hdf5", ".mp4", ".avi", ".mov"}:
        raise InputValidationError("Unsupported upload extension")
    if workspace.is_symlink() or not (workspace / ".abil-session").is_file():
        raise InputValidationError("Upload destination is not a session workspace")
    path = workspace / f"upload-{uuid4().hex}{suffix}"
    path.write_bytes(content)
    return path


def request_identity(dataset: TrackingDataset, config: AnalysisConfig) -> str:
    """Fingerprint current inputs before execution, independent of resolved defaults."""
    return hashlib.sha256((dataset.fingerprint + config.model_dump_json()).encode()).hexdigest()


def prepare_collection_upload(
    workspace: Path, manifest_bytes: bytes, files: dict[str, bytes], limit: int = 100 * 1024**2
) -> Path:
    """Resolve uploaded collection names only against the explicitly supplied file set.

    Manifest paths are never followed on the local filesystem. Absolute, traversal,
    and duplicate names are rejected; accepted references are rewritten internally.
    """
    if len(manifest_bytes) > limit:
        raise InputValidationError("Collection manifest exceeds upload limit")
    try:
        manifest: dict[str, Any] = json.loads(manifest_bytes)
    except (ValueError, UnicodeDecodeError) as exc:
        raise InputValidationError(f"Invalid collection JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise InputValidationError("Collection JSON must be an object")
    entries = manifest.get("recordings")
    if not isinstance(entries, list) or not entries:
        raise InputValidationError("Collection requires a nonempty recordings array")
    for name, content in files.items():
        posix = PurePosixPath(name.replace("\\", "/"))
        if posix.is_absolute() or ".." in posix.parts or ":" in name or len(content) > limit:
            raise InputValidationError("Unsafe collection name or oversized constituent")
    created: list[Path] = []
    copied: dict[str, str] = {}
    try:
        for entry in entries:
            if not isinstance(entry, dict):
                raise InputValidationError("Collection recording entries must be objects")
            for key in ("tracking_path", "metadata_path", "annotations_path"):
                name = entry.get(key)
                if key == "annotations_path" and name is None:
                    # Prediction may use unlabeled recordings; training service
                    # still requires adequate externally supplied annotation support.
                    continue
                if not isinstance(name, str):
                    raise InputValidationError(f"Each recording requires {key}")
                posix = PurePosixPath(name.replace("\\", "/"))
                if posix.is_absolute() or ".." in posix.parts or ":" in name or name not in files:
                    raise InputValidationError(
                        f"Provide the exact safe uploaded constituent: {name}"
                    )
                if name not in copied:
                    path = save_upload(workspace, files[name], name, limit)
                    copied[name] = path.name
                    created.append(path)
                entry[key] = copied[name]
        target = workspace / f"collection-{uuid4().hex}.json"
        target.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return target
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        raise
