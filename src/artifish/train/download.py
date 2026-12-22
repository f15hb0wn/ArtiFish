"""Fetch a model snapshot, pinned to a commit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from artifish.deps import require
from artifish.errors import ConfigError, EndpointError
from artifish.train.loading import hub_errors


@dataclass(frozen=True)
class Snapshot:
    repo: str
    revision: str  # always a commit hash
    path: str


def download_model(
    repo: str,
    *,
    output: Path | None = None,
    revision: str | None = None,
    token: str | None = None,
    max_workers: int = 4,
) -> Snapshot:
    """Download ``repo`` to ``output``, or to the shared Hugging Face cache.

    The revision is resolved to a commit first, so every file comes from the
    same version and the caller can pin exactly what was fetched. Workers are
    few by default: each buffers what it downloads, and on a machine where CPU
    and GPU share memory many parallel transfers can exhaust it.
    """
    hub = require("huggingface_hub", extra="hub")
    errors = require("huggingface_hub.errors", extra="hub")
    try:
        commit = hub.HfApi(token=token).model_info(repo, revision=revision).sha
        path = hub.snapshot_download(
            repo_id=repo,
            revision=commit,
            local_dir=output,
            token=token,
            max_workers=max_workers,
        )
    except errors.HFValidationError as exc:
        raise ConfigError(f"'{repo}' is not a valid model id (expected org/name)") from exc
    except errors.GatedRepoError as exc:
        raise EndpointError(
            f"{repo} is gated: accept its terms on huggingface.co and set hub.token or HF_TOKEN",
            status=403,
        ) from exc
    except errors.RepositoryNotFoundError as exc:
        raise EndpointError(
            f"{repo} does not exist, or it is private and hub.token gives no access to it",
            status=404,
        ) from exc
    except errors.RevisionNotFoundError as exc:
        raise EndpointError(f"{repo} has no revision '{revision}'", status=404) from exc
    except hub_errors() as exc:
        raise EndpointError(
            f"cannot download {repo}: {type(exc).__name__}: {exc}. Files already fetched are "
            "kept; run the command again to continue"
        ) from exc
    return Snapshot(repo=repo, revision=commit, path=str(path))
