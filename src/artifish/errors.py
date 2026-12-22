"""Exceptions with messages meant for the person at the terminal.

The CLI prints an :class:`ArtifishError` as one line and exits with
``exit_code``; anything else is a bug and keeps its traceback.
"""

from __future__ import annotations


class ArtifishError(Exception):
    """Base class for every failure a user can act on."""

    exit_code = 1


class ConfigError(ArtifishError):
    """A setting, recipe or argument is missing or invalid."""

    exit_code = 2


class DataError(ArtifishError):
    """A dataset or document does not satisfy its contract."""

    exit_code = 3


class MissingDependencyError(ArtifishError):
    """An optional extra is needed for the requested feature."""

    exit_code = 4


class EndpointError(ArtifishError):
    """A model server, vector store or search provider failed."""

    exit_code = 5

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class GateFailedError(ArtifishError):
    """A candidate did not clear its promotion gate."""

    exit_code = 10
