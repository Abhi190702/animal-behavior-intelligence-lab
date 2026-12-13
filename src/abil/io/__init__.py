"""Import adapters. Optional libraries load only at their feature boundary."""

from abil.errors import UnsupportedFormatError
from abil.io.canonical import preview_tracking, read_tracking


def load_tracking(path, format: str = "canonical", **kwargs):
    """Load one explicitly chosen format into the common validated dataset."""
    if format == "canonical":
        return read_tracking(path, **kwargs)
    if format == "dlc-csv":
        from abil.io.dlc import read_dlc

        return read_dlc(path, **kwargs)
    if format == "sleap-h5":
        from abil.io.sleap import read_sleap

        return read_sleap(path, **kwargs)
    raise UnsupportedFormatError(
        f"Unsupported format {format!r}; choose canonical, dlc-csv, sleap-h5"
    )


__all__ = ["load_tracking", "preview_tracking", "read_tracking"]
