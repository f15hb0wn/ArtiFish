"""Liveness, readiness and the streamed tool-call probe."""

from __future__ import annotations

import json

import httpx
import pytest
from typer.testing import CliRunner

from artifish.cli import app
from artifish.config import EndpointSettings
from artifish.serve import health
from artifish.serve.endpoint import endpoint_settings, server_root


@pytest.fixture(autouse=True)
def _no_ambient_key(monkeypatch):
    monkeypatch.delenv("VLLM_API_KEY", raising=False)


def settings(server, **kw) -> EndpointSettings:
    return EndpointSettings(base_url=server.base_url, **kw)


def names(checks) -> list[tuple[str, bool]]:
    return [(check.name, check.ok) for check in checks]


# --- readiness --------------------------------------------------------------


def test_ready_server_passes_every_check(server):
    checks = health.readiness(settings(server), ["base-model"])
    assert names(checks) == [("live", True), ("models", True), ("completion:base-model", True)]
    assert all(check.elapsed_s > 0 for check in checks)


def test_a_dead_engine_stops_the_checks(server):
    server.healthy = False
    checks = health.readiness(settings(server), ["base-model"])
    assert names(checks) == [("live", False)]
    assert "503" in checks[0].detail


def test_a_live_server_that_cannot_generate_is_not_ready(server):
    server.failures = [(500, {"error": {"message": "engine stuck"}})]
    checks = health.readiness(settings(server), ["base-model"])
    assert names(checks)[:2] == [("live", True), ("models", True)]
    assert not checks[-1].ok
    assert "engine stuck" in checks[-1].detail
    assert len(server.bodies()) == 1, "a readiness failure must not be hidden by retries"


def test_a_missing_adapter_is_named(server):
    checks = health.readiness(settings(server), ["base-model", "soc"])
    assert names(checks)[-1] == ("models", False)
    assert "not served: soc" in checks[-1].detail


def test_every_expected_model_must_answer(server):
    server.models = ["base-model", "soc"]
    health.readiness(settings(server), ["base-model", "soc"])
    assert [body["model"] for body in server.bodies()] == ["base-model", "soc"]


def test_reasoning_only_output_counts_as_generation(server):
    server.reply = {"content": None, "reasoning": "hm", "finish_reason": "length"}
    assert health.check_completion(settings(server), "base-model").ok


def test_an_empty_completion_fails(server):
    server.reply = ""
    assert not health.check_completion(settings(server), "base-model").ok


def test_the_endpoint_key_falls_back_to_the_server_variable(server, monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", "k1")
    health.readiness(endpoint_settings(settings(server)), ["base-model"])
    assert server.headers[-1]["Authorization"] == "Bearer k1"


@pytest.mark.parametrize(
    ("url", "root"),
    [("http://h:1/v1", "http://h:1"), ("http://h/a/v1/", "http://h/a"), ("http://h", "http://h")],
)
def test_server_root(url, root):
    assert server_root(url) == root


# --- waiting ----------------------------------------------------------------


def test_wait_polls_until_ready():
    outcomes = [health.Check("live", False, "refused")] * 2 + [health.Check("live", True, "")]
    waited = []
    checks = health.wait_until_ready(
        lambda: [outcomes.pop(0)], 5, poll_s=0.001, on_wait=waited.append
    )
    assert checks[0].ok
    assert len(waited) == 2


def test_wait_gives_up_after_the_deadline():
    checks = health.wait_until_ready(
        lambda: [health.Check("live", False, "refused")], 0.05, poll_s=0.01
    )
    assert not checks[0].ok


def test_wait_stops_at_once_when_the_key_is_rejected():
    calls = []

    def probe():
        calls.append(1)
        return [health.Check("models", False, "no", status=401)]

    health.wait_until_ready(probe, 60, poll_s=0.01)
    assert len(calls) == 1


# --- streamed tool calls ----------------------------------------------------


def delta(finish: str | None = None, **value) -> dict:
    return {"choices": [{"delta": value, "finish_reason": finish}]}


def call(index: int = 0, **function) -> dict:
    return delta(tool_calls=[{"index": index, "function": function}])


@pytest.fixture
def streamed(monkeypatch):
    """Answer the tool probe with the given events; returns the captured requests."""
    requests = []

    def install(events, *, status: int = 200, done: bool = True):
        def respond(request: httpx.Request) -> httpx.Response:
            requests.append(json.loads(request.content))
            if status >= 400:
                return httpx.Response(status, json={"error": {"message": events}})
            lines = [f"data: {json.dumps(event)}\n\n" for event in events]
            return httpx.Response(200, text="".join(lines) + ("data: [DONE]\n\n" if done else ""))

        monkeypatch.setattr(
            health,
            "http_client",
            lambda _: httpx.Client(transport=httpx.MockTransport(respond)),
        )
        return requests

    return install


def probe() -> health.Check:
    return health.check_tools(EndpointSettings(), "m")


def test_a_fragmented_tool_call_is_assembled(streamed):
    requests = streamed(
        [
            delta(role="assistant", content=""),
            call(name="lookup_host", arguments=""),
            call(arguments='{"host'),
            call(arguments='name": "mail.example.com"}'),
            delta("tool_calls"),
            {"choices": [], "usage": {}},
        ]
    )
    assert probe().ok
    assert requests[0]["stream"] is True
    assert requests[0]["tool_choice"] == "auto", "forcing a call would bypass the parser"


def test_parallel_calls_are_kept_apart():
    result = health.assemble_tool_stream(
        [call(0, name="a"), call(1, name="b"), call(1, arguments="{}"), call(0, arguments="[]")]
    )
    assert {i: (c.name, c.arguments) for i, c in result.calls.items()} == {
        0: ("a", "[]"),
        1: ("b", "{}"),
    }


@pytest.mark.parametrize(
    ("events", "message"),
    [
        ([call(arguments=""), delta("tool_calls")], "has no name"),
        ([delta(content="<tool_"), delta(content='call>{"name": 1}')], "does not match"),
        ([delta(content="I cannot do that."), delta("stop")], "no tool call"),
        ([delta(content="Thinking"), delta("length")], "token limit"),
        ([call(name="lookup_host", arguments='{"hostname": ')], "not valid JSON"),
        ([call(name="lookup_host", arguments="{}")], "lack the required"),
        ([call(name="other", arguments="{}")], "not offered"),
        ([{"error": {"message": "engine died"}}], "engine died"),
    ],
)
def test_broken_tool_streams_are_explained(streamed, events, message):
    streamed(events)
    check = probe()
    assert not check.ok
    assert message in check.detail


def test_a_cut_tool_stream_fails(streamed):
    streamed([call(name="lookup_host", arguments='{"hostname": "x"}')], done=False)
    assert "ended before" in probe().detail


def test_the_servers_own_explanation_is_relayed(streamed):
    streamed('"auto" tool choice requires --enable-auto-tool-choice', status=400)
    assert "--enable-auto-tool-choice" in probe().detail


# --- command ----------------------------------------------------------------


def check_command(*args: str):
    return CliRunner().invoke(app, ["serve", "check", *args])


def test_check_command_reports_and_exits(server):
    result = check_command("--url", server.base_url, "--json")
    assert result.exit_code == 0
    report = json.loads(result.stdout)
    assert report["ready"] is True
    assert [check["name"] for check in report["checks"]][-1] == "completion:base-model"

    failed = check_command("--url", server.base_url, "--model", "nope")
    assert failed.exit_code == 5
    assert "FAIL" in failed.stdout


def test_check_command_takes_names_from_a_recipe(server, tmp_path):
    port = server.root.rsplit(":", 1)[1]
    recipe = tmp_path / "serve.yaml"
    recipe.write_text(f"model: org/base\nserved_model_name: soc\nport: {port}\n")
    result = check_command("--recipe", str(recipe))
    assert result.exit_code == 5
    assert "not served: soc" in result.stdout


def test_tools_option_fails_when_the_model_does_not_call(server):
    server.reply = "I would rather not."
    result = check_command("--url", server.base_url, "--tools")
    assert result.exit_code == 5
    assert "no tool call" in result.stdout
