"""Running an evaluation end to end against a fake server."""

from __future__ import annotations

import json
import logging

import pytest

from artifish.config import EndpointSettings
from artifish.errors import ConfigError, DataError
from artifish.eval.judge import Judge, load_rubric
from artifish.eval.prompts import EvalPrompt
from artifish.eval.results import SamplingSettings, load_run
from artifish.eval.run import run_eval
from artifish.fsio import read_jsonl
from artifish.llm import ChatClient
from fakes.openai_server import FakeOpenAI

SETTINGS = SamplingSettings(max_tokens=64, temperature=0.7, top_p=0.9, seed=100)


def prompt(id_: str, category: str = "c", **extra) -> EvalPrompt:
    row = {
        "id": id_,
        "category": category,
        "messages": [{"role": "user", "content": f"question {id_}"}],
    }
    return EvalPrompt.model_validate(row | extra)


def checked(id_: str, value: str = "good") -> EvalPrompt:
    return prompt(id_, checks=[{"type": "contains", "value": value}])


def client(server: FakeOpenAI, model: str = "base-model") -> ChatClient:
    settings = EndpointSettings(base_url=server.base_url, model=model, max_retries=0)
    return ChatClient(settings, backoff_s=0)


def evaluate(server, prompts, out, *, settings=SETTINGS, **kw):
    kw.setdefault("samples", 3)
    with client(server) as c:
        return run_eval(prompts, out, c, settings, **kw)


@pytest.fixture
def grader():
    with FakeOpenAI('{"score": 4, "reason": "fine"}', models=["judge"]) as fake:
        yield fake


@pytest.fixture
def judge(grader):
    with client(grader, "judge") as c:
        yield Judge(c, load_rubric())


def test_scores_every_sample_with_its_own_seed(server, tmp_path):
    server.reply = lambda body: "good" if body["seed"] == 100 else "<think>good</think>bad"
    run = evaluate(server, [checked("a"), checked("b")], tmp_path / "run")
    assert run.problems() == []
    assert run.manifest.status == "completed"
    assert run.prompt_means() == pytest.approx({"a": 1 / 3, "b": 1 / 3})
    rows = list(read_jsonl(tmp_path / "run/scores.jsonl"))
    assert [(r["id"], r["sample"], r["score"]) for r in rows] == [
        ("a", 0, 1.0),
        ("a", 1, 0.0),
        ("a", 2, 0.0),
        ("b", 0, 1.0),
        ("b", 1, 0.0),
        ("b", 2, 0.0),
    ]
    assert set(rows[0]) == {"model", "id", "category", "sample", "score", "passed", "detail"}
    body = server.bodies()[0]
    assert (body["max_tokens"], body["temperature"], body["top_p"]) == (64, 0.7, 0.9)
    assert sorted(b["seed"] for b in server.bodies()) == [100, 100, 101, 101, 102, 102]
    answers = list(read_jsonl(tmp_path / "run/answers.jsonl"))
    assert [a["answer"] for a in answers] == ["good", "bad", "bad"] * 2
    assert answers[1]["reasoning"] == "good"


def test_finished_work_is_not_repeated_and_a_run_can_grow(server, tmp_path):
    server.reply = "good"
    evaluate(server, [checked("a")], tmp_path)
    evaluate(server, [checked("a")], tmp_path)
    assert len(server.bodies()) == 3
    run = evaluate(server, [checked("a"), checked("b")], tmp_path, samples=4)
    assert len(server.bodies()) == 8
    assert run.problems() == []


def test_request_failures_leave_gaps_that_a_rerun_fills(server, tmp_path, caplog):
    server.reply = "good"
    server.failures = [(500, {"error": {"message": "out of memory"}})] * 2
    run = evaluate(server, [checked("a"), checked("b")], tmp_path, concurrency=1)
    assert run.manifest.status == "incomplete"
    assert run.problems() == ["2 request error(s)"]
    assert run.prompt_means() == {"a": 1.0, "b": 1.0}, "a failed request is not a zero"
    failed = [r for r in read_jsonl(tmp_path / "scores.jsonl") if r["score"] is None]
    assert len(failed) == 2
    assert "out of memory" in failed[0]["detail"]["error"]["message"]
    before = len(server.bodies())
    run = evaluate(server, [checked("a"), checked("b")], tmp_path)
    assert len(server.bodies()) - before == 2
    assert run.problems() == []
    assert len(list(read_jsonl(tmp_path / "scores.jsonl"))) == 6, "errors were superseded"


def test_answers_aborted_by_the_server_are_asked_again(server, tmp_path):
    server.reply = {"content": "Let me", "finish_reason": "abort"}
    run = evaluate(server, [checked("a")], tmp_path)
    assert run.problems() == ["3 request error(s)"]
    assert list(read_jsonl(tmp_path / "answers.jsonl")) == []
    server.reply = "good"
    run = evaluate(server, [checked("a")], tmp_path)
    assert run.problems() == []
    assert run.prompt_means() == {"a": 1.0}


def test_an_aborted_judge_reply_only_repeats_the_judge(server, tmp_path, judge, grader):
    server.reply = "good"
    grader.reply = {"content": '{"score": 1}', "finish_reason": "abort"}
    run = evaluate(server, [prompt("open")], tmp_path, judge=judge)
    assert run.problems() == ["3 judge error(s)"]


def test_another_server_is_refused_unless_allowed(server, tmp_path):
    server.reply = "bad"
    evaluate(server, [checked("a")], tmp_path, samples=2)
    with FakeOpenAI("good") as other:
        with pytest.raises(ConfigError, match=r"base_url.*--allow-url-change"):
            evaluate(other, [checked("a")], tmp_path)
        assert other.bodies() == []
        run = evaluate(other, [checked("a")], tmp_path, allow_url_change=True)
        assert len(other.bodies()) == 1
    assert run.manifest.base_url == other.base_url


def test_the_same_server_under_another_name_is_not_a_change(server, tmp_path):
    evaluate(server, [checked("a")], tmp_path)
    settings = EndpointSettings(
        base_url=server.base_url.replace("127.0.0.1", "localhost"), model="base-model"
    )
    with ChatClient(settings) as c:
        assert run_eval([checked("a")], tmp_path, c, SETTINGS, samples=3).reused == 3


def test_a_run_behind_basic_auth_can_be_resumed(server, tmp_path):
    server.reply = "good"
    url = server.base_url.replace("://", "://user:hunter22pass@")
    with ChatClient(EndpointSettings(base_url=url, model="base-model")) as c:
        run_eval([checked("a")], tmp_path, c, SETTINGS, samples=1)
        run = run_eval([checked("a")], tmp_path, c, SETTINGS, samples=2)
    assert run.reused == 1
    assert run.problems() == []
    assert "hunter22pass" not in (tmp_path / "run.json").read_text()


def test_reused_answers_are_counted(server, tmp_path, judge, grader):
    server.reply = "good"
    grader.reply = "hmm"
    assert evaluate(server, [prompt("open")], tmp_path, samples=2, judge=judge).reused == 0
    grader.reply = '{"score": 5}'
    assert evaluate(server, [prompt("open")], tmp_path, judge=judge).reused == 2
    assert evaluate(server, [prompt("open")], tmp_path, judge=judge).reused == 3


def test_a_dead_server_stops_the_run_early(server, tmp_path):
    server.failures = [(500, "down")] * 1000
    prompts = [checked(f"p{i}") for i in range(50)]
    run = evaluate(server, prompts, tmp_path, concurrency=2)
    assert len(server.bodies()) < 30
    assert any("missing" in p for p in run.problems())


def test_torn_last_lines_are_repaired(server, tmp_path):
    server.reply = "good"
    evaluate(server, [checked("a"), checked("b")], tmp_path)
    for name in ("scores.jsonl", "answers.jsonl"):
        data = (tmp_path / name).read_bytes()
        (tmp_path / name).write_bytes(data[:-10])
    with client(server) as c:
        assert load_run_problem(tmp_path) == "invalid JSON"
        run = run_eval([checked("a"), checked("b")], tmp_path, c, SETTINGS, samples=3)
    assert len(server.bodies()) == 7
    assert run.problems() == []


def load_run_problem(path) -> str:
    with pytest.raises(DataError) as info:
        load_run(path)
    return "invalid JSON" if "invalid JSON" in str(info.value) else str(info.value)


def test_crash_between_answer_and_score_reuses_the_answer(server, tmp_path):
    server.reply = "good"
    evaluate(server, [checked("a")], tmp_path)
    lines = (tmp_path / "scores.jsonl").read_text().splitlines(keepends=True)
    (tmp_path / "scores.jsonl").write_text("".join(lines[:1]))
    run = evaluate(server, [checked("a")], tmp_path)
    assert run.problems() == []
    assert len(server.bodies()) == 3


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ({"settings": SETTINGS.model_copy(update={"max_tokens": 65})}, "settings"),
        ({"samples": 2}, "samples"),
        ({"prompts": [checked("a", "other")]}, "prompts"),
        ({"prompts": [checked("b")]}, "prompts"),
    ],
)
def test_a_directory_never_mixes_two_setups(server, tmp_path, change, named):
    server.reply = "good"
    evaluate(server, [checked("a")], tmp_path)
    prompts = change.pop("prompts", [checked("a")])
    with pytest.raises(ConfigError, match=named):
        evaluate(server, prompts, tmp_path, **change)


def test_results_without_a_manifest_are_not_overwritten(server, tmp_path):
    (tmp_path / "scores.jsonl").write_text("{}\n")
    with pytest.raises(ConfigError, match=r"no run\.json"):
        evaluate(server, [checked("a")], tmp_path)


def test_empty_answer_scores_zero_even_if_checks_would_pass(server, tmp_path):
    server.reply = "<think>never finished"
    lenient = prompt("a", checks=[{"type": "not_contains", "value": "x"}])
    run = evaluate(server, [lenient], tmp_path)
    assert run.prompt_means() == {"a": 0.0}
    assert not run.rows[0].passed


def test_truncation_is_recorded_and_warned_about(server, tmp_path, caplog, monkeypatch):
    monkeypatch.setattr(logging.getLogger("artifish"), "propagate", True)
    server.reply = lambda body: {
        "content": "good",
        "finish_reason": "length" if body["seed"] == 100 else "stop",
    }
    run = evaluate(server, [checked("a")], tmp_path)
    assert run.truncated_share() == pytest.approx(1 / 3)
    assert "33% of the answers hit the 64-token limit" in caplog.text


# --- judge --------------------------------------------------------------------


def test_judge_scores_open_prompts_only(server, tmp_path, judge, grader):
    server.reply = "good"
    prompts = [
        checked("checks"),
        prompt("open"),
        prompt("both", checks=[{"type": "exact", "value": "bad"}], reference="r"),
    ]
    run = evaluate(server, prompts, tmp_path, samples=1, judge=judge)
    assert run.prompt_means() == {"checks": 1.0, "open": 0.75, "both": 0.375}
    assert len(grader.bodies()) == 2
    assert run.manifest.judge is not None
    assert run.manifest.judge.model == "judge"
    assert run.scored["open"][0].detail["judge"] == {"score": 4.0, "reason": "fine"}


def test_judge_failure_keeps_the_answer_and_only_regrades(server, tmp_path, judge, grader):
    server.reply = "good"
    grader.reply = "hmm"
    run = evaluate(server, [prompt("open")], tmp_path, judge=judge)
    assert run.problems() == ["3 judge error(s)"]
    assert run.prompt_means() == {}
    grader.reply = '{"score": 5}'
    run = evaluate(server, [prompt("open")], tmp_path, judge=judge)
    assert run.prompt_means() == {"open": 1.0}
    assert len(server.bodies()) == 3, "the model under test was not asked again"


def test_open_prompts_without_a_judge_are_refused_before_any_request(server, tmp_path):
    with pytest.raises(ConfigError, match=r"need a judge \(open\)"):
        evaluate(server, [checked("a"), prompt("open")], tmp_path)
    assert server.bodies() == []


def test_self_judging_needs_an_explicit_flag(server, tmp_path):
    server.reply = '{"score": 5}'
    with client(server) as c:
        me = Judge(c, load_rubric())
        with pytest.raises(ConfigError, match="allow-self-judge"):
            evaluate(server, [prompt("open")], tmp_path, judge=me)
        # Irrelevant when nothing is judged.
        evaluate(server, [checked("a")], tmp_path / "checks", judge=me)
        run = evaluate(server, [prompt("open")], tmp_path / "self", judge=me, allow_self_judge=True)
    assert run.problems() == []


def test_errors_never_store_credentials(server, tmp_path):
    server.failures = [(401, {"error": {"message": "bad key sk-abcdefgh12345678"}})]
    evaluate(server, [checked("a")], tmp_path, samples=1)
    assert "sk-abcdefgh" not in (tmp_path / "scores.jsonl").read_text()
    assert json.loads((tmp_path / "run.json").read_text())["status"] == "incomplete"


def test_broken_unicode_from_a_server_does_not_stop_the_run(server, tmp_path, judge, grader):
    server.reply = "half an emoji \ud83d"
    grader.reply = '{"score": 4, "reason": "saw \\ud83d"}'
    run = evaluate(server, [prompt("open")], tmp_path, judge=judge)
    assert run.prompt_means() == {"open": 0.75}
