"""``artifish eval`` as a user runs it, and the reports it prints."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from artifish.cli import app
from artifish.errors import ConfigError, DataError, EndpointError, GateFailedError
from artifish.eval.report import comparison_report, reliability, run_report
from artifish.eval.results import load_run
from artifish.fsio import read_jsonl, write_jsonl
from fakes.openai_server import FakeOpenAI

runner = CliRunner()


def invoke(*args, code=None):
    """Run a command; ``code`` is the expected ArtifishError class, if any."""
    result = runner.invoke(app, ["eval", *map(str, args)])
    if code is None:
        assert result.exception is None, result.output
    else:
        assert isinstance(result.exception, code), result.output
    return result


@pytest.fixture
def prompts(tmp_path):
    file = tmp_path / "prompts.jsonl"
    write_jsonl(
        file,
        (
            {
                "id": f"{category}-{i}",
                "category": category,
                "messages": [{"role": "user", "content": f"{category} {i}"}],
                "checks": [{"type": "contains", "value": "good", "name": "says good"}],
            }
            for category in ("alpha", "beta")
            for i in range(8)
        ),
    )
    return file


@pytest.fixture
def endpoint(server, monkeypatch):
    """Two models: ``old`` fails half the prompts, ``new`` fails only beta-0."""
    server.models = ["old", "new"]

    def reply(body):
        question = body["messages"][-1]["content"]
        index = int(question.split()[-1])
        bad = question == "beta 0" if body["model"] == "new" else index % 2
        return "bad" if bad else "good"

    server.reply = reply
    monkeypatch.setenv("ARTIFISH_ENDPOINT__BASE_URL", server.base_url)
    monkeypatch.setenv("ARTIFISH_ENDPOINT__MAX_RETRIES", "0")
    return server


def test_run_gate_report_reliability(prompts, endpoint, tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    result = invoke("run", prompts, "--model", "old", "-o", old, "--samples", 2)
    assert "old: score 0.500" in result.stdout
    result = invoke("run", prompts, "--model", "new", "-o", new, "--samples", 2, "--json")
    summary = json.loads(result.stdout)
    assert summary["status"] == "completed"
    assert summary["score"] == pytest.approx(15 / 16)

    result = invoke("gate", old, new)
    assert "verdict: promoted" in result.stdout
    gate = json.loads((new / "gate.json").read_text())
    assert gate["promoted"] is True
    assert gate["candidate"] == "new"

    result = invoke("report", new, "--baseline", old)
    assert "| beta-0 | beta | 1.000 | 0.000 | -1.000 | says good (2 of 2) |" in result.stdout
    assert "+0.438" in result.stdout

    invoke("report", new, "-o", tmp_path / "r.md")
    assert "# Evaluation of new" in (tmp_path / "r.md").read_text()

    table = json.loads(invoke("reliability", new, "--json").stdout)
    assert table["alpha"] == {"1": 1.0, "2": 1.0}
    assert table["beta"]["2"] == pytest.approx(7 / 8)
    assert "pass^2" in invoke("reliability", new, "-k", 2).stdout


def test_failed_gate_exits_and_replaces_an_old_approval(prompts, endpoint, tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    invoke("run", prompts, "--model", "old", "-o", old, "--samples", 1)
    invoke("run", prompts, "--model", "new", "-o", new, "--samples", 1)
    file = tmp_path / "gate.json"
    file.write_text('{"promoted": true}')
    result = invoke("gate", new, old, "-o", file, "--json", code=GateFailedError)
    assert "worse" in str(result.exception)
    assert json.loads(result.stdout)["verdict"] == "worse"
    assert json.loads(file.read_text())["promoted"] is False
    file.write_text('{"promoted": true}')
    invoke("gate", new, tmp_path / "nowhere", "-o", file, code=DataError)
    assert not file.exists(), "a stale approval must not survive a gate that could not run"
    invoke("gate", old, new, "-o", tmp_path, code=ConfigError)


def test_incomplete_run_exits_with_an_error_until_repeated(prompts, endpoint, tmp_path):
    endpoint.failures = [(500, "busy")]
    args = ("run", prompts, "--model", "new", "-o", tmp_path / "r", "--samples", 1)
    result = invoke(*args, code=EndpointError)
    assert "1 request error(s)" in str(result.exception)
    with pytest.raises(DataError, match="finish the run first"):
        reliability(load_run(tmp_path / "r"), [1])
    assert "INCOMPLETE" in run_report(load_run(tmp_path / "r"))
    invoke(*args)


def test_repeating_a_command_says_what_was_reused(prompts, endpoint, tmp_path):
    args = ("run", prompts, "--model", "new", "-o", tmp_path / "r")
    assert "reused" not in invoke(*args, "--samples", 1).stderr
    more = " ".join(invoke(*args, "--samples", 2).stderr.split())
    assert "reused 16 of 32 answers" in more
    assert "--adapter" in more
    again = invoke(*args, "--samples", 2, "--json")
    assert "nothing was asked" in " ".join(again.stderr.split())
    assert "new --out" in " ".join(again.stderr.split())
    assert json.loads(again.stdout)["reused"] == 32
    assert len(endpoint.bodies()) == 32


def test_url_change_is_an_option(prompts, endpoint, tmp_path, monkeypatch):
    args = ("run", prompts, "--model", "new", "-o", tmp_path / "r", "--samples", 1)
    invoke(*args)
    with FakeOpenAI("good", models=["new"]) as other:
        monkeypatch.setenv("ARTIFISH_ENDPOINT__BASE_URL", other.base_url)
        result = invoke(*args, code=ConfigError)
        assert "--allow-url-change" in str(result.exception)
        invoke(*args, "--allow-url-change")


def test_limit_and_overrides_reach_the_server(prompts, endpoint, tmp_path):
    invoke(
        "run", prompts, "--model", "new", "-o", tmp_path / "r", "--samples", 1, "--limit", 4,
        "--max-tokens", 99, "--temperature", 0,
    )  # fmt: skip
    bodies = endpoint.bodies()
    assert len(bodies) == 4
    assert {b["messages"][-1]["content"].split()[0] for b in bodies} == {"alpha", "beta"}
    assert {(b["max_tokens"], b["temperature"]) for b in bodies} == {(99, 0.0)}


def test_judge_comes_from_settings(prompts, endpoint, tmp_path, monkeypatch):
    write_jsonl(
        prompts, [{"id": "o", "category": "c", "messages": [{"role": "user", "content": "x 1"}]}]
    )
    args = ("run", prompts, "--model", "new", "-o", tmp_path / "r", "--samples", 1)
    invoke(*args, code=ConfigError)
    monkeypatch.setenv("ARTIFISH_JUDGE__BASE_URL", endpoint.base_url)
    monkeypatch.setenv("ARTIFISH_JUDGE__MODEL", "new")
    result = invoke(*args, code=ConfigError)
    assert "--allow-self-judge" in str(result.exception)
    monkeypatch.setenv("ARTIFISH_JUDGE__MODEL", "old")
    endpoint.reply = lambda b: '{"score": 5}' if b["model"] == "old" else "an answer"
    assert "score 1.000" in invoke(*args).stdout
    invoke(*args[:4], "-o", tmp_path / "other", "--no-judge", code=ConfigError)


def test_reliability_rejects_a_k_without_enough_samples(prompts, endpoint, tmp_path):
    invoke("run", prompts, "--model", "new", "-o", tmp_path / "r", "--samples", 2)
    result = invoke("reliability", tmp_path / "r", "-k", 3, code=DataError)
    assert "--samples" in str(result.exception)


def test_model_output_cannot_inject_markup_into_a_report(prompts, endpoint, tmp_path):
    for name in ("old", "new"):
        invoke("run", prompts, "--model", name, "-o", tmp_path / name, "--samples", 1)
    file = tmp_path / "new/scores.jsonl"
    rows = list(read_jsonl(file))
    evil = "x | y\n# Heading ![](http://evil/a.png) <script>"
    for row in rows:
        row |= {"score": 0.25, "passed": False, "detail": {"judge": {"score": 2, "reason": evil}}}
    write_jsonl(file, rows)
    new = load_run(tmp_path / "new")
    for text in (run_report(new), comparison_report(load_run(tmp_path / "old"), new)):
        assert r"x \| y # Heading \!\[\](http://evil/a.png) \<script\>" in text


def test_help_needs_no_settings(tmp_path, monkeypatch):
    (tmp_path / "settings.yaml").write_text("nonsense: 1\n")
    monkeypatch.chdir(tmp_path)
    assert "gate" in invoke("--help").stdout
