"""``artifish eval``: score models and decide promotions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.markup import escape
from rich.progress import Progress
from rich.table import Table

from artifish.cliutil import err, out, settings_from
from artifish.config import Settings
from artifish.errors import ConfigError, EndpointError, GateFailedError
from artifish.eval.gate import evaluate_gate
from artifish.eval.judge import Judge, load_rubric
from artifish.eval.prompts import EvalPrompt, load_prompts, stratified_subset
from artifish.eval.report import comparison_report, reliability, run_report
from artifish.eval.results import SamplingSettings, ScoredRun, load_run
from artifish.eval.run import run_eval
from artifish.eval.stats import bootstrap_ci
from artifish.fsio import atomic_write_text, write_json
from artifish.llm import ChatClient
from artifish.serve.adapter_files import adapter_digest, read_adapter

app = typer.Typer(no_args_is_help=True)

RunDir = Annotated[Path, typer.Argument(help="Directory written by 'artifish eval run'.")]
JsonFlag = Annotated[bool, typer.Option("--json", help="Machine-readable output on stdout.")]


@app.command()
def run(
    ctx: typer.Context,
    *,
    prompts: Annotated[Path, typer.Argument(help="Prompt file (JSONL).")],
    output: Annotated[
        Path, typer.Option("--out", "-o", help="Run directory. Reuse it to resume or extend.")
    ],
    model: Annotated[
        str | None, typer.Option(help="Served model or adapter name (default: endpoint.model).")
    ] = None,
    adapter: Annotated[
        Path | None,
        typer.Option(help="Adapter directory being served; ties the gate to exactly these files."),
    ] = None,
    samples: Annotated[int, typer.Option(min=1, help="Answers per prompt.")] = 5,
    limit: Annotated[
        int | None, typer.Option(min=1, help="Use this many prompts, spread over the categories.")
    ] = None,
    concurrency: Annotated[int, typer.Option(min=1, max=100, help="Parallel requests.")] = 8,
    max_tokens: Annotated[
        int | None, typer.Option(min=1, help="Token limit (default: model.max_new_tokens).")
    ] = None,
    temperature: Annotated[
        float | None, typer.Option(min=0, max=2, help="Default: model.temperature.")
    ] = None,
    seed: Annotated[int, typer.Option(min=0, help="Seed of the first sample.")] = 0,
    no_judge: Annotated[
        bool, typer.Option("--no-judge", help="Score with checks only, even if a judge is set.")
    ] = False,
    allow_self_judge: Annotated[
        bool, typer.Option("--allow-self-judge", help="Let a model grade its own answers.")
    ] = False,
    allow_url_change: Annotated[
        bool,
        typer.Option(
            "--allow-url-change", help="Resume although the same model now has another address."
        ),
    ] = False,
    rubric: Annotated[
        Path | None, typer.Option(help="Your own judge rubric (Markdown, 1 to 5 scale).")
    ] = None,
    as_json: JsonFlag = False,
) -> None:
    """Ask a model every prompt and score the answers.

    Interrupted or partly failed runs continue where they stopped when the same
    command is repeated. Exits with an error until every answer has a score.
    """
    settings = settings_from(ctx)
    chosen = load_prompts(prompts)
    digest = adapter_digest(read_adapter(adapter).path) if adapter else None
    if limit is not None:
        chosen = stratified_subset(chosen, limit)
    sampling = SamplingSettings(
        max_tokens=max_tokens or settings.model.max_new_tokens,
        temperature=settings.model.temperature if temperature is None else temperature,
        top_p=settings.model.top_p,
        seed=seed,
    )
    if sampling.temperature == 0 and samples > 1:
        err.print("note: at temperature 0 repeated samples are nearly identical")
    endpoint = settings.endpoint
    if model:
        endpoint = endpoint.model_copy(update={"model": model})
    judge = None if no_judge else _judge(settings, rubric)
    try:
        with ChatClient(endpoint) as client, Progress(console=err) as bar:
            task = bar.add_task("Evaluating", total=None)
            result = run_eval(
                chosen,
                output,
                client,
                sampling,
                samples=samples,
                concurrency=concurrency,
                judge=judge,
                allow_self_judge=allow_self_judge,
                allow_url_change=allow_url_change,
                prompts_file=str(prompts),
                adapter_sha256=digest,
                progress=lambda done, total: bar.update(task, completed=done, total=total),
            )
    finally:
        if judge is not None:
            judge.client.close()
    _show_reuse(result, output, adapter_known=digest is not None)
    _show_run(result, chosen, as_json=as_json)
    if problems := result.problems():
        raise EndpointError(
            f"the run is incomplete: {', '.join(problems)}. Details are in {output}/scores.jsonl; "
            "repeat the same command to retry only those"
        )


@app.command()
def gate(
    *,
    baseline: Annotated[Path, typer.Argument(help="Run directory of the model in use now.")],
    candidate: Annotated[Path, typer.Argument(help="Run directory of the model to promote.")],
    output: Annotated[
        Path | None, typer.Option("--out", "-o", help="Default: gate.json in the candidate run.")
    ] = None,
    min_uplift: Annotated[
        float, typer.Option(min=0, max=1, help="Smallest mean improvement worth promoting.")
    ] = 0.05,
    max_regression: Annotated[
        float, typer.Option(min=0, max=1, help="Largest drop allowed in any category.")
    ] = 0.05,
    as_json: JsonFlag = False,
) -> None:
    """Decide whether the candidate may replace the baseline.

    Writes the decision for 'artifish adapter promote' and exits with code 10
    unless every condition holds.
    """
    file = output or candidate / "gate.json"
    if file.is_dir():
        raise ConfigError(f"{file} is a directory; --out must name a file")
    # If anything below fails, an earlier "promoted" must not be left behind.
    file.unlink(missing_ok=True)
    result = evaluate_gate(
        load_run(baseline),
        load_run(candidate),
        min_uplift=min_uplift,
        max_regression=max_regression,
    )
    write_json(file, result.to_json())
    if as_json:
        typer.echo(json.dumps(result.to_json(), indent=2))
    else:
        for line in result.reasons:
            typer.echo(line)
        for warning in result.warnings:
            typer.echo(f"warning: {warning}")
        typer.echo(f"verdict: {result.verdict}")
    err.print(f"wrote {file}", markup=False)
    if not result.promoted:
        failed = ", ".join(c.name for c in result.conditions if not c.passed)
        raise GateFailedError(
            f"{result.candidate} is not promoted (verdict: {result.verdict}; not met: {failed})"
        )


@app.command()
def report(
    run_dir: RunDir,
    baseline: Annotated[
        Path | None, typer.Option(help="Compare with this run instead of describing one model.")
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--out", "-o", help="Write to a file instead of stdout.")
    ] = None,
) -> None:
    """Markdown report: categories, and the prompts that did worst or moved most."""
    result = load_run(run_dir)
    text = comparison_report(load_run(baseline), result) if baseline else run_report(result)
    if output is None:
        typer.echo(text, nl=False)
    else:
        atomic_write_text(output, text)
        err.print(f"wrote {output}", markup=False)


@app.command(name="reliability")
def reliability_command(
    run_dir: RunDir,
    k: Annotated[
        list[int] | None,
        typer.Option("--k", "-k", min=1, help="Repeatable. Default: 1 up to the sample count."),
    ] = None,
    as_json: JsonFlag = False,
) -> None:
    """pass^k: the chance that k independent attempts at a prompt all pass."""
    result = load_run(run_dir)
    ks = sorted(set(k)) if k else list(range(1, result.manifest.samples + 1))
    table = reliability(result, ks)
    if as_json:
        typer.echo(json.dumps(table, indent=2))
        return
    view = Table("Category", *(f"pass^{i}" for i in ks))
    for name, values in table.items():
        view.add_row(escape(name), *(f"{values[i]:.3f}" for i in ks))
    out.print(view)


def _judge(settings: Settings, rubric: Path | None) -> Judge | None:
    text = load_rubric(rubric)  # a bad --rubric is an error even without a judge
    return Judge(ChatClient(settings.judge), text) if settings.judge else None


def _show_reuse(result: ScoredRun, output: Path, *, adapter_known: bool) -> None:
    """A run knows its model by name only, so the user has to notice a replaced one."""
    if not result.reused:
        return
    total = len(result.manifest.expected())
    if result.reused == total:
        text = f"nothing was asked: {output} already held all {total} answers"
    else:
        text = f"reused {result.reused} of {total} answers from {output}"
    text += ". If the served model has changed since, use a new --out"
    if not adapter_known:
        text += "; with --adapter, changed adapter files are detected"
    err.print(f"note: {text}", markup=False)


def _show_run(result: ScoredRun, prompts: list[EvalPrompt], *, as_json: bool) -> None:
    means = result.prompt_means()
    rows = [row for scored in result.scored.values() for row in scored]
    mean = sum(means.values()) / len(means) if means else None
    interval = bootstrap_ci(list(means.values())) if means else None
    passed = sum(r.passed for r in rows) / len(rows) if rows else None
    if as_json:
        summary = {
            "model": result.manifest.model,
            "status": result.manifest.status,
            "prompts": len(prompts),
            "samples": result.manifest.samples,
            "score": mean,
            "score_ci": interval,
            "pass_rate": passed,
            "reused": result.reused,
            "truncated": result.truncated_share(),
            "problems": result.problems(),
        }
        typer.echo(json.dumps(summary, indent=2))
    elif mean is not None and interval is not None and passed is not None:
        typer.echo(
            f"{result.manifest.model}: score {mean:.3f} "
            f"(95% interval {interval[0]:.3f} to {interval[1]:.3f}), "
            f"{passed:.0%} passed, {len(rows)} answers to {len(means)} prompts"
        )
