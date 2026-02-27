"""Domain-level exceptions."""

from __future__ import annotations


class CissaError(RuntimeError):
    """Base exception for service-level CISSA errors."""


class ConfigurationError(CissaError):
    """Raised when configuration cannot be resolved/validated."""


class ResultNotFoundError(CissaError, FileNotFoundError):
    """Raised when a requested result directory/artifact is missing."""


class PresetNotFoundError(CissaError, FileNotFoundError):
    """Raised when a requested preset is missing."""


class PresetConflictError(CissaError):
    """Raised when preset mutation arguments are conflicting."""
