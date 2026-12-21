"""Model downloads, with the hub replaced: nothing here touches the network."""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import httpx
import pytest
from typer.testing import CliRunner

from artifish.cli import app
from artifish.errors import ConfigError, EndpointError
from artifish.train.download import download_model

hub = pytest.importorskip("huggingface_hub")
errors = pytest.importorskip("huggingface_hub.errors")

COMMIT = "0123456789abcdef0123456789abcdef01234567"
TOKEN = "hf_thisisnotarealtoken"


@pytest.fixture
def calls(monkeypatch):
    seen: dict = {}

    class Api:
        def __init__(self, token=None):
            seen["token"] = token

        def model_info(self, repo, revision=None):
            seen["asked"] = (repo, revision)
            return SimpleNamespace(sha=COMMIT)

    def snapshot_download(**kwargs):
        seen["download"] = kwargs
        return str(kwargs["local_dir"] or "/cache/x")

    monkeypatch.setattr(hub, "HfApi", Api)
    monkeypatch.setattr(hub, "snapshot_download", snapshot_download)
    return seen


def test_a_branch_is_pinned_to_its_commit(calls, tmp_path):
    result = download_model("org/m", output=tmp_path, revision="main", token=TOKEN)
    assert calls["asked"] == ("org/m", "main")
    assert calls["download"]["revision"] == result.revision == COMMIT
    assert calls["download"]["max_workers"] == 4
    assert calls["download"]["token"] == calls["token"] == TOKEN


def test_command_uses_settings_without_printing_the_token(calls, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    monkeypatch.setenv("ARTIFISH_MODEL__ID", "org/configured")
    monkeypatch.setenv("ARTIFISH_MODEL__PATH", str(tmp_path / "m"))
    result = CliRunner().invoke(app, ["train", "download", "--max-workers", "2"])
    assert result.exit_code == 0, result.output
    assert COMMIT in result.stdout
    assert TOKEN not in result.output
    assert calls["asked"][0] == "org/configured"
    assert calls["download"]["local_dir"] == tmp_path / "m"
    assert calls["download"]["max_workers"] == 2
    assert calls["download"]["token"] == TOKEN

    CliRunner().invoke(app, ["train", "download", "org/other"])
    assert calls["download"]["local_dir"] is None, "another model must not land in model.path"


def _connect_error() -> Exception:
    """The error of the HTTP library this version of the hub client uses."""
    library = errors.HfHubHTTPError.__bases__[0].__module__.partition(".")[0]
    return importlib.import_module(library).ConnectError("offline")


def _response(status: int) -> httpx.Response:
    return httpx.Response(status, request=httpx.Request("GET", "https://example.invalid"))


@pytest.mark.parametrize(
    ("error", "kind", "message"),
    [
        (errors.GatedRepoError("no", response=_response(403)), EndpointError, "gated"),
        (
            errors.RepositoryNotFoundError("no", response=_response(404)),
            EndpointError,
            "does not exist",
        ),
        (
            errors.RevisionNotFoundError("no", response=_response(404)),
            EndpointError,
            "no revision 'v9'",
        ),
        (_connect_error(), EndpointError, "again to continue"),
        (OSError("disk full"), EndpointError, "disk full"),
        (errors.HFValidationError("bad"), ConfigError, "org/name"),
    ],
)
def test_failures_say_what_to_do(calls, monkeypatch, error, kind, message):
    def fail(**_kwargs):
        raise error

    monkeypatch.setattr(hub, "snapshot_download", fail)
    with pytest.raises(kind, match=message):
        download_model("org/m", revision="v9")
