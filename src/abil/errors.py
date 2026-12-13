"""Actionable domain errors at application boundaries."""


class InputValidationError(ValueError):
    """Input or configuration violates the scientific contract."""


class UnsupportedFormatError(InputValidationError):
    """The source is outside a verified format contract."""


class OptionalDependencyError(ImportError):
    """An optional feature requires an installation extra."""
