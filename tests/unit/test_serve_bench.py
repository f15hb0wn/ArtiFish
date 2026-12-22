"""The streaming benchmark."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from artifish.cli import app
from artifish.config import EndpointSettings
from artifish.errors import EndpointError
from artifish.serve.bench import (
    BenchConfig,
    Sample,
    percentile,
    run_bench,
    summarize,
    to_markdown,
)

SMALL = {"concurrency": (1, 3), "requests_per_level": 4, "prompt_tokens": 20, "max_tokens": 5}


def run(server, **changes):
    config = BenchConfig(model="base-model", **{**SMALL, **changes})
    return run_bench(EndpointSettings(base_url=server.base_url), config)


def prompts(server) -> list[str]:
    return [body["messages"][0]["content"] for body in server.bodies()]


def test_percentile_is_an_observed_value():
    values = [5.0, 1.0, 4.0, 2.0, 3.0]
    assert percentile(values, 50) == 3.0
    assert percentile(values, 95) == 5.0
    assert percentile([7.0], 50) == 7.0
    assert percentile([], 50) is None


def test_summary_arithmetic():
    samples = [
        Sample(ttft_s=1.0, latency_s=3.0, prompt_tokens=10, completion_tokens=21),
        Sample(ttft_s=2.0, latency_s=4.0, prompt_tokens=20, completion_tokens=41),
        Sample(error="boom"),
    ]
    level = summarize(2, samples, wall_s=4.0)
    assert (level.requests, level.errors, level.error_samples) == (3, 1, ("boom",))
    # The first token belongs to the TTFT, so 20 tokens in 2 seconds.
    assert level.decode_tokens_per_s_p50 == 10.0
    assert level.output_tokens_per_s == 62 / 4
    assert level.requests_per_s == 0.5
    assert level.mean_prompt_tokens == 15


def test_single_token_answers_have_no_decode_speed():
    assert Sample(ttft_s=1, latency_s=1.1, completion_tokens=1).decode_tokens_per_s is None


def test_tokens_come_from_server_usage_not_chunks(server):
    # Eleven characters stream as four chunks; the server reports two tokens.
    server.reply = "hello world"
    report = run(server)
    assert [level.mean_completion_tokens for level in report.levels] == [2, 2]
    assert [level.mean_prompt_tokens for level in report.levels] == [7, 7]


def test_warm_up_is_sent_but_not_counted(server):
    report = run(server, warmup_requests=3)
    assert len(server.bodies()) == 3 + 4 + 4
    assert [level.requests for level in report.levels] == [4, 4]


def test_prompts_differ_from_the_first_characters(server):
    run(server)
    assert len({text[:16] for text in prompts(server)}) == len(prompts(server))


def test_cached_mode_repeats_one_prompt(server):
    run(server, cached=True)
    assert len(set(prompts(server))) == 1


def test_requested_load_is_reached(server):
    report = run(server, concurrency=(6,), requests_per_level=1)
    assert report.levels[0].requests == 6


def test_output_length_is_fixed_by_default(server):
    run(server)
    assert server.bodies()[0]["ignore_eos"] is True
    assert server.bodies()[0]["max_tokens"] == 5


def test_failures_are_counted_not_averaged(server):
    server.failures = [(500, {"error": "x"})]
    report = run(server, warmup_requests=0, concurrency=(1,))
    level = report.levels[0]
    assert (level.requests, level.errors) == (4, 1)
    assert "500" in to_markdown(report)


def test_a_server_that_rejects_the_warm_up_stops_the_run(server):
    server.models = []
    with pytest.raises(EndpointError, match="warm-up"):
        run(server)
    assert len(server.bodies()) == 2


def test_bench_command_writes_both_formats(server, tmp_path):
    out = tmp_path / "runs" / "bench.v1"
    args = ["serve", "bench", "--url", server.base_url, "--concurrency", "1,2"]
    args += ["--requests", "2", "--prompt-tokens", "10", "--max-tokens", "4", "-o", str(out)]
    result = CliRunner().invoke(app, [*args, "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads((tmp_path / "runs" / "bench.v1.json").read_text())
    assert report == json.loads(result.stdout)
    assert report["config"]["model"] == "base-model"
    assert report["config"]["concurrency"] == [1, 2]
    markdown = (tmp_path / "runs" / "bench.v1.md").read_text()
    assert "unique prefixes" in markdown
    assert markdown.count("\n| ") == 3


def test_bench_command_exits_non_zero_on_errors(server):
    server.truncate_stream = True
    args = ["serve", "bench", "--url", server.base_url, "--concurrency", "1", "--warmup", "0"]
    result = CliRunner().invoke(app, [*args, "--requests", "1"])
    assert result.exit_code == 5
    assert "ended before" in result.stdout


def test_reported_errors_mask_a_password_in_the_url(server):
    server.failures = [(500, {"error": "x"})]
    config = BenchConfig(model="base-model", **{**SMALL, "concurrency": (1,)}, warmup_requests=0)
    url = server.base_url.replace("://", "://ops:hunter2pw@")
    report = run_bench(EndpointSettings(base_url=url, max_retries=0), config)
    assert report.errors == 1
    assert "hunter2pw" not in json.dumps(report.to_dict()) + to_markdown(report)


def test_the_recorded_server_command_masks_passwords_in_urls(server, tmp_path):
    recipe = tmp_path / "serve.yaml"
    recipe.write_text(
        f"model: org/base\nserved_model_name: base-model\nport: {server.root.rsplit(':', 1)[1]}\n"
        'extra_args: ["--otlp-traces-endpoint=http://ops:hunter2pw@traces:4317"]\n'
    )
    args = ["serve", "bench", "--recipe", str(recipe), "--concurrency", "1", "--requests", "1"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "@traces:4317" in result.stdout
    assert "hunter2pw" not in result.output


@pytest.mark.parametrize("value", ["", "0", "a", "1,,2"])
def test_bad_concurrency_is_refused(server, value):
    args = ["serve", "bench", "--url", server.base_url, "--concurrency", value]
    assert CliRunner().invoke(app, args).exit_code != 0
    assert server.bodies() == []
