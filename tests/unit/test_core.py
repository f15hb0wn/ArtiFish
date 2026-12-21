"""Settings, redaction, reasoning traces, file helpers and the chat client."""

from __future__ import annotations

import logging
import time

import pytest

from artifish.config import EndpointSettings, is_loopback, load_settings
from artifish.deps import require
from artifish.errors import ConfigError, DataError, EndpointError, MissingDependencyError
from artifish.fsio import atomic_write_text, read_jsonl, write_jsonl
from artifish.llm import ChatClient
from artifish.reasoning import ReasoningFilter, split_reasoning
from artifish.redact import MASK, RedactingFormatter, is_secret_key, redact, redact_mapping
from fakes.openai_server import FakeOpenAI


def client(server: FakeOpenAI, **kw) -> ChatClient:
    return ChatClient(EndpointSettings(base_url=server.base_url, **kw), backoff_s=0)


# --- settings ---------------------------------------------------------------


def test_defaults_need_no_file():
    settings = load_settings(env={})
    assert settings.chat.host == "127.0.0.1"
    assert settings.rag.top_k == 5


def test_explicit_missing_file_is_an_error(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_settings(tmp_path / "nope.yaml", env={})


def test_legacy_flat_keys_are_mapped(tmp_path):
    file = tmp_path / "s.yaml"
    file.write_text(
        'MODEL_ID: "org/model"\nSERPAPI_KEY: "abc123"\nCASSANDRA_CONTACT_POINTS: "a, b"\n'
        'HUGGINGFACE_TOKEN: "xxxxxxxx"\nCHROMA_DB_PATH: "/data/db"\n'
    )
    settings = load_settings(file, env={})
    assert settings.model.id == "org/model"
    assert settings.web.provider == "serpapi"
    assert settings.cassandra.hosts == ["a", "b"]
    assert settings.hub.token is None, "placeholder must not be treated as a token"
    assert str(settings.rag.chroma_path) == "/data/db"


def test_environment_overrides_file(tmp_path):
    file = tmp_path / "s.yaml"
    file.write_text("rag:\n  top_k: 3\n")
    env = {"ARTIFISH_RAG__TOP_K": "9", "ARTIFISH_CASSANDRA__HOSTS": '["x","y"]'}
    settings = load_settings(file, env=env)
    assert settings.rag.top_k == 9
    assert settings.cassandra.hosts == ["x", "y"]


@pytest.mark.parametrize("text", ["rag:\n  topk: 3\n", "nonsense: 1\n", "- a\n", "a: [\n"])
def test_bad_settings_are_reported(tmp_path, text):
    file = tmp_path / "s.yaml"
    file.write_text(text)
    with pytest.raises(ConfigError):
        load_settings(file, env={})


def test_validation_errors_do_not_echo_values(tmp_path):
    file = tmp_path / "s.yaml"
    file.write_text("chat:\n  password: [hunter2secret]\n")
    with pytest.raises(ConfigError) as caught:
        load_settings(file, env={})
    assert "hunter2secret" not in str(caught.value)


def test_empty_sections_use_defaults(tmp_path):
    file = tmp_path / "s.yaml"
    file.write_text("rag:\nhub:\n")
    assert load_settings(file, env={"HF_TOKEN": "t"}).hub.token.get_secret_value() == "t"


@pytest.mark.parametrize(
    ("host", "expected"),
    [("127.0.0.1", True), ("localhost", True), ("::1", True), ("0.0.0.0", False), ("a.b", False)],
)
def test_is_loopback(host, expected):
    assert is_loopback(host) is expected


# --- redaction --------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "token hf_abcdefghijklmnop",
        "Authorization: Bearer abcdef0123456789",
        "https://user:sup3rsecret@host/x",
        "password=sup3rsecret",
        '{"api_key": "sup3rsecret"}',
        "SERPAPI_KEY_api_key: sup3rsecret",
        "db_password_prod=sup3rsecret",
        "access-token: sup3rsecret",
        "-----BEGIN RSA PRIVATE KEY-----\nsup3rsecret\n-----END RSA PRIVATE KEY-----",
        "jwt eyJhbGciOiJIUzI1.eyJzdWIiOiIxMjM0.sup3rsecret",
        "AKIAABCDEFGHIJKLMNOP",
    ],
)
def test_redact_masks_credentials(text):
    result = redact(text)
    assert MASK in result
    for secret in ("sup3rsecret", "abcdefghijklmnop", "abcdef0123456789", "AKIAABCD"):
        assert secret not in result


@pytest.mark.parametrize(
    "text",
    [
        "max_new_tokens: 1536",
        "used 512 tokens",
        "monkey=banana",
        "Invalid password : local database",
        "Basic authentication failed",
    ],
)
def test_redact_leaves_ordinary_text(text):
    assert redact(text) == text


def test_redaction_is_linear_on_long_unbroken_text():
    started = time.perf_counter()
    for filler in ("a", "a-", "password", "Bearer ", "-----BEGIN PRIVATE KEY-----"):
        redact(filler * (200_000 // len(filler)))
    assert time.perf_counter() - started < 5


@pytest.mark.parametrize("name", ["api-key", "accessToken", "HF_TOKEN", "clientSecret", "auth"])
def test_secret_key_names(name):
    assert is_secret_key(name)


@pytest.mark.parametrize("name", ["max_new_tokens", "tokens", "author", "path"])
def test_ordinary_key_names(name):
    assert not is_secret_key(name)


def test_redact_mapping_masks_by_key():
    value = {"a": {"password": "p", "tokens": 5}, "list": ["hf_abcdefghijkl"]}
    assert redact_mapping(value) == {"a": {"password": MASK, "tokens": 5}, "list": [MASK]}


def test_log_tracebacks_are_redacted():
    try:
        raise RuntimeError("password=sup3rsecret")
    except RuntimeError:
        import sys

        record = logging.LogRecord("x", 40, "f", 1, "boom", (), sys.exc_info())
    assert "sup3rsecret" not in RedactingFormatter().format(record)


# --- reasoning --------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<think>a</think>b", ("a", "b")),
        ("a</think>b", ("a", "b")),
        ("b", ("", "b")),
        ("<think>never closed", ("never closed", "")),
        ("<think>a</think>b<think>c</think>d", ("a\nc", "bd")),
    ],
)
def test_split_reasoning(text, expected):
    assert split_reasoning(text) == expected


@pytest.mark.parametrize("size", [1, 2, 3, 7, 100])
def test_stream_filter_handles_split_tags(size):
    text = "x <think>secret</think>visible <b>"
    stream = ReasoningFilter()
    seen = "".join(stream.feed(text[i : i + size]) for i in range(0, len(text), size))
    assert seen + stream.flush() == "x visible <b>"
    assert stream.reasoning == "secret"


def test_primed_stream_filter_starts_inside():
    stream = ReasoningFilter(primed=True)
    assert stream.feed("secret</thi") + stream.feed("nk>ok") + stream.flush() == "ok"


# --- files and extras -------------------------------------------------------


def test_jsonl_round_trip_and_errors(tmp_path):
    path = tmp_path / "a" / "x.jsonl"
    assert write_jsonl(path, [{"a": "é"}, {"b": 2}]) == 2
    assert list(read_jsonl(path)) == [{"a": "é"}, {"b": 2}]
    path.write_text('{"a": 1}\n[1]\n')
    with pytest.raises(DataError, match=r"x\.jsonl:2"):
        list(read_jsonl(path))


def test_failed_atomic_write_keeps_the_original(tmp_path):
    path = tmp_path / "f"
    path.write_text("old")
    with pytest.raises(TypeError):
        atomic_write_text(path, 5)  # type: ignore[arg-type]
    assert path.read_text() == "old"
    assert list(tmp_path.iterdir()) == [path]


def test_require_names_the_extra():
    with pytest.raises(MissingDependencyError, match=r"artifish\[rag\]"):
        require("definitely_not_a_module", extra="rag")


# --- chat client ------------------------------------------------------------


def test_chat_strips_reasoning_and_reports_usage(server):
    server.reply = "plan</think>answer"
    with client(server) as llm:
        result = llm.chat([{"role": "user", "content": "q"}], max_tokens=9)
    assert (result.content, result.reasoning, result.finish_reason) == ("answer", "plan", "stop")
    assert server.bodies()[0]["max_tokens"] == 9
    assert server.bodies()[0]["model"] == "base-model"


def test_stream_hides_reasoning(server):
    server.reply = "<think>plan</think>the answer"
    with client(server) as llm:
        stream = llm.stream([{"role": "user", "content": "q"}])
        assert "".join(stream) == "the answer"
    assert stream.reasoning == "plan"
    assert stream.finish_reason == "stop"
    assert stream.ttft_s is not None
    assert stream.prompt_tokens == 7


def test_native_reasoning_field_is_used(server):
    server.reply = {"content": "a", "reasoning": "r"}
    with client(server) as llm:
        assert llm.chat([]).reasoning == "r"
        stream = llm.stream([])
        assert list(stream) == ["a"]
        assert stream.reasoning == "r"


def test_retries_then_succeeds(server):
    server.failures = [(503, {"error": "busy"}), (429, {"error": "slow down"})]
    with client(server) as llm:
        assert llm.chat([]).content == "ok"
    assert len(server.bodies()) == 3


def test_client_errors_are_relayed_not_retried(server):
    server.failures = [(400, {"error": {"message": "context too long api_key=sup3rsecret"}})]
    with client(server) as llm, pytest.raises(EndpointError, match="context too long") as caught:
        llm.chat([])
    assert caught.value.status == 400
    assert "sup3rsecret" not in str(caught.value)
    assert len(server.bodies()) == 1


def test_cut_stream_is_an_error(server):
    server.truncate_stream = True
    with client(server) as llm, pytest.raises(EndpointError, match="ended before"):
        list(llm.stream([]))


def test_ambiguous_model_must_be_chosen(server):
    server.models = ["a", "b"]
    with client(server) as llm, pytest.raises(EndpointError, match=r"endpoint\.model"):
        llm.chat([])


def test_unreachable_server():
    settings = EndpointSettings(base_url="http://127.0.0.1:9/v1", max_retries=0)
    with ChatClient(settings) as llm, pytest.raises(EndpointError, match="cannot reach"):
        llm.models()
