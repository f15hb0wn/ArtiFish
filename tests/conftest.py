from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

from fakes.openai_server import FakeOpenAI


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory):
    """Keep the developer's own settings, tokens and working directory out of tests."""
    for name in list(os.environ):
        if name.startswith("ARTIFISH_") or name in {"HF_TOKEN", "HUGGINGFACE_TOKEN"}:
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path_factory.mktemp("cwd"))


@pytest.fixture
def server() -> Iterator[FakeOpenAI]:
    with FakeOpenAI() as fake:
        yield fake
