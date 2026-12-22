"""``artifish serve`` and ``artifish adapter``."""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

import typer

from artifish.cliutil import err, settings_from
from artifish.config import EndpointSettings
from artifish.errors import ConfigError, EndpointError
from artifish.fsio import atomic_write_text, write_json
from artifish.llm import ChatClient
from artifish.redact import redact
from artifish.serve import adapters, bench, deploy, health, kv
from artifish.serve.endpoint import API_KEY_ENV, endpoint_settings
from artifish.serve.plan import ServePlan, load_plan

app = typer.Typer(no_args_is_help=True)
adapter_app = typer.Typer(
    no_args_is_help=True,
    epilog="Clients pick an adapter by name: ARTIFISH_ENDPOINT__MODEL=$(artifish adapter active)",
)

RecipeArg = Annotated[
    Path | None,
    typer.Argument(metavar="[RECIPE]", help="Serve recipe (YAML). Options override it."),
]
ModelOpt = Annotated[
    str | None, typer.Option(help="Base model: hub id or directory (default: settings).")
]
HostOpt = Annotated[str | None, typer.Option(help="Bind address (default 127.0.0.1).")]
PortOpt = Annotated[int | None, typer.Option(help="Port (default 8000).")]
NameOpt = Annotated[
    str | None, typer.Option("--served-model-name", help="Name clients use for the base model.")
]
LengthOpt = Annotated[
    int | None, typer.Option("--max-model-len", help="Longest prompt plus answer, in tokens.")
]
UtilOpt = Annotated[
    float | None,
    typer.Option("--gpu-memory-utilization", help="Share of GPU memory (vLLM decides if unset)."),
]
QuantOpt = Annotated[str | None, typer.Option(help="Quantization, for example fp8 or awq.")]
GpusOpt = Annotated[
    int | None, typer.Option("--tensor-parallel-size", help="GPUs to split the model over.")
]
CacheOpt = Annotated[
    bool | None, typer.Option("--prefix-caching/--no-prefix-caching", help="Default on.")
]
LoraOpt = Annotated[
    list[str] | None, typer.Option("--lora", metavar="NAME=PATH", help="Adapter; repeatable.")
]
MaxLorasOpt = Annotated[int | None, typer.Option(help="Adapters in one batch (default 2).")]
RankOpt = Annotated[
    int | None, typer.Option(help="Largest adapter rank (default: fits the given adapters).")
]
ReasonOpt = Annotated[str | None, typer.Option("--reasoning-parser", help="For example qwen3.")]
ToolOpt = Annotated[
    str | None,
    typer.Option("--tool-call-parser", help="Turns tool calling on; must match the model."),
]
RuntimeOpt = Annotated[
    bool | None,
    typer.Option("--runtime-lora/--no-runtime-lora", help="Allow 'artifish adapter promote'."),
]
MismatchOpt = Annotated[
    bool,
    typer.Option("--allow-base-mismatch", help="Same base weights under another name or format."),
]
UrlOpt = Annotated[str | None, typer.Option("--url", help="Endpoint ending in /v1.")]
JsonOpt = Annotated[bool, typer.Option("--json", help="Machine-readable output.")]
StateOpt = Annotated[
    Path,
    typer.Option("--state", envvar="ARTIFISH_ADAPTER_STATE", help="Adapter registry file."),
]


@app.command("plan")
def plan_command(
    ctx: typer.Context,
    *,
    recipe: RecipeArg = None,
    model: ModelOpt = None,
    host: HostOpt = None,
    port: PortOpt = None,
    served_model_name: NameOpt = None,
    max_model_len: LengthOpt = None,
    gpu_memory_utilization: UtilOpt = None,
    quantization: QuantOpt = None,
    tensor_parallel_size: GpusOpt = None,
    prefix_caching: CacheOpt = None,
    lora: LoraOpt = None,
    max_loras: MaxLorasOpt = None,
    max_lora_rank: RankOpt = None,
    reasoning_parser: ReasonOpt = None,
    tool_call_parser: ToolOpt = None,
    runtime_lora: RuntimeOpt = None,
    allow_base_mismatch: MismatchOpt = False,
    output_format: Annotated[
        str | None, typer.Option("--format", help="Deployment files: shell, systemd or compose.")
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Directory for --format files.")
    ] = None,
    force: Annotated[bool, typer.Option(help="Replace existing --output files.")] = False,
    vllm_bin: Annotated[
        str, typer.Option(help="vllm path on the target machine (systemd).")
    ] = "/opt/vllm/bin/vllm",
    artifish_bin: Annotated[
        str, typer.Option(help="artifish path on the target machine (systemd).")
    ] = "/opt/artifish/bin/artifish",
) -> None:
    """Print the vLLM command, or write files that deploy it."""
    plan = _plan(ctx, recipe, _overrides(ctx.params))
    if output_format is None:
        if output is not None:
            raise ConfigError("--output needs --format shell, systemd or compose")
        plan.require_key(key_present=_api_key(ctx) is not None)
        _print_notes(plan)
        typer.echo(plan.command())
        return
    # The files enforce the key themselves, on the machine that will have it.
    files = deploy.render(plan, output_format, vllm=vllm_bin, artifish=artifish_bin)
    _print_notes(plan)
    if output is None:
        for name, text in files.items():
            typer.echo(f"# ----- {name}\n{text}")
        return
    for path in deploy.write_files(output, files, force=force):
        typer.echo(str(path))


@app.command("run")
def run_command(
    ctx: typer.Context,
    *,
    recipe: RecipeArg = None,
    model: ModelOpt = None,
    host: HostOpt = None,
    port: PortOpt = None,
    served_model_name: NameOpt = None,
    max_model_len: LengthOpt = None,
    gpu_memory_utilization: UtilOpt = None,
    quantization: QuantOpt = None,
    tensor_parallel_size: GpusOpt = None,
    prefix_caching: CacheOpt = None,
    lora: LoraOpt = None,
    max_loras: MaxLorasOpt = None,
    max_lora_rank: RankOpt = None,
    reasoning_parser: ReasonOpt = None,
    tool_call_parser: ToolOpt = None,
    runtime_lora: RuntimeOpt = None,
    allow_base_mismatch: MismatchOpt = False,
) -> None:
    """Replace this process with the planned vLLM server."""
    plan = _plan(ctx, recipe, _overrides(ctx.params))
    key = _api_key(ctx)
    plan.require_key(key_present=key is not None)
    vllm = shutil.which("vllm")
    if vllm is None:
        raise ConfigError(
            "vllm is not on PATH. Install it in its own virtual environment, because it pins an "
            "exact torch build that conflicts with the training extras: python -m venv vllm-env "
            "&& vllm-env/bin/pip install vllm, then add vllm-env/bin to PATH"
        )
    _print_notes(plan)
    err.print(plan.command(), markup=False, highlight=False)
    env = {**os.environ, **plan.env()}
    if key is not None:
        env[API_KEY_ENV] = key
    if token := settings_from(ctx).hub.token:
        env.setdefault("HF_TOKEN", token.get_secret_value())
    sys.stdout.flush()
    os.execvpe(vllm, plan.argv(), env)  # noqa: S606 - no shell, and argv is validated


@app.command("estimate")
def estimate_command(
    ctx: typer.Context,
    *,
    recipe: RecipeArg = None,
    model: ModelOpt = None,
    max_model_len: LengthOpt = None,
    gpu_memory_utilization: UtilOpt = None,
    tensor_parallel_size: GpusOpt = None,
    gpu_memory_gib: Annotated[
        float | None, typer.Option(help="Memory of one GPU, to estimate how many requests fit.")
    ] = None,
    weights_gib: Annotated[
        float | None, typer.Option(help="Loaded weight size (default: from the local files).")
    ] = None,
    as_json: JsonOpt = False,
) -> None:
    """Estimate KV cache memory per full-length request from config.json."""
    plan = _plan(ctx, recipe, _overrides(ctx.params))
    config = kv.find_model_config(plan.model)
    if config is None:
        raise ConfigError(
            f"config.json for '{plan.model}' is not on this machine; download the model or pass "
            "--model with its directory"
        )
    estimate = kv.estimate(config, plan.max_model_len, full_precision=plan.full_precision)
    if estimate.unsupported:
        raise ConfigError(
            f"cannot estimate: {estimate.unsupported}. Start the server and read the KV cache "
            "size it logs"
        )
    weights = weights_gib
    if weights is None:
        weights = kv.weights_gib(plan.model, full_precision=plan.full_precision)
    result: dict[str, Any] = {
        "estimate": True,
        "model": plan.model,
        "max_model_len": estimate.max_model_len,
        "kv_bytes_per_token": estimate.bytes_per_token,
        "kv_gib_per_full_request": round(estimate.gib_per_request, 3),
        "weights_gib": None if weights is None else round(weights, 2),
        "kv_cache_gib": None,
        "full_length_requests": None,
    }
    if gpu_memory_gib is not None and weights is not None:
        cache = kv.cache_budget_gib(
            gpu_memory_gib, weights, plan.gpu_memory_utilization, gpus=plan.tensor_parallel_size
        )
        result["kv_cache_gib"] = round(max(0.0, cache), 2)
        result["full_length_requests"] = round(estimate.requests_that_fit(cache), 1)
    if as_json:
        typer.echo(json.dumps(result, indent=2))
        return
    typer.echo("Estimate only; vLLM logs the real figures when it starts.")
    for key, value in list(result.items())[1:]:
        typer.echo(f"{key:24} {'unknown' if value is None else value}")
    if result["full_length_requests"] is None:
        typer.echo("Pass --gpu-memory-gib (and --weights-gib if unknown) to see how many fit.")


@app.command("check")
def check_command(
    ctx: typer.Context,
    *,
    recipe: Annotated[
        Path | None,
        typer.Option("--recipe", help="Take the URL and expected names from a serve recipe."),
    ] = None,
    url: UrlOpt = None,
    model: Annotated[
        list[str] | None, typer.Option("--model", help="Name that must be served; repeatable.")
    ] = None,
    tools: Annotated[
        bool, typer.Option("--tools", help="Also make a streamed tool call with the last model.")
    ] = False,
    wait: Annotated[
        float, typer.Option("--wait", min=0, help="Keep trying for this many seconds.")
    ] = 0.0,
    pid: Annotated[
        int | None,
        typer.Option(min=1, max=2**31 - 1, help="Fail once this server process has exited."),
    ] = None,
    port_free: Annotated[
        bool,
        typer.Option("--port-free", help="Only check that nothing uses the port, before a start."),
    ] = False,
    timeout: Annotated[float, typer.Option(min=0.1, help="Seconds allowed per request.")] = 60.0,
    as_json: JsonOpt = False,
) -> None:
    """Check that the server is alive and ready. Exits non-zero if any check fails."""
    if pid is not None and os.name == "nt":
        raise ConfigError("--pid is not available on Windows; use --wait on its own")
    if port_free and (model or tools or wait or pid is not None):
        raise ConfigError(
            "--port-free is for the moment before a server starts; use it without --model, "
            "--tools, --wait and --pid"
        )
    settings, plan = _endpoint(ctx, recipe, url, timeout)
    expected = list(model or (plan.served_names if plan else ()))
    if not expected and settings.model:
        expected = [settings.model]

    def probe() -> list[health.Check]:
        if port_free:
            return [health.check_port_free(settings)]
        return health.readiness(settings, expected, tools=tools)

    checks = health.wait_until_ready(
        probe,
        wait,
        on_wait=lambda check: err.print(
            f"waiting: {check.name}: {check.detail}", markup=False, highlight=False
        ),
        alive=lambda: pid is None or health.process_alive(pid),
    )
    ready = all(check.ok for check in checks)
    if as_json:
        report = {"ready": ready, "url": redact(settings.base_url)}
        typer.echo(json.dumps({**report, "checks": [asdict(c) for c in checks]}, indent=2))
    else:
        for check in checks:
            state = "ok  " if check.ok else "FAIL"
            typer.echo(f"{state} {check.elapsed_s:7.2f}s  {check.name}: {check.detail}")
    if not ready:
        raise typer.Exit(EndpointError.exit_code)


@app.command("bench")
def bench_command(
    ctx: typer.Context,
    *,
    recipe: Annotated[
        Path | None,
        typer.Option("--recipe", help="Benchmark this recipe's server and record its command."),
    ] = None,
    url: UrlOpt = None,
    model: Annotated[str | None, typer.Option(help="Model or adapter name.")] = None,
    concurrency: Annotated[
        str, typer.Option(help="Comma-separated numbers of requests in flight.")
    ] = "1,4,16",
    requests: Annotated[int, typer.Option(min=1, help="Requests per concurrency level.")] = 32,
    prompt_tokens: Annotated[int, typer.Option(min=1, help="Approximate prompt size.")] = 512,
    max_tokens: Annotated[int, typer.Option(min=1, help="Tokens to generate.")] = 128,
    warmup: Annotated[int, typer.Option(min=0, help="Requests sent first and not counted.")] = 2,
    cached: Annotated[
        bool, typer.Option("--cached", help="Repeat one prompt to measure prefix-cache hits.")
    ] = False,
    ignore_eos: Annotated[
        bool, typer.Option(help="Always generate --max-tokens (a vLLM extension).")
    ] = True,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Write PATH.json and PATH.md.")
    ] = None,
    as_json: JsonOpt = False,
) -> None:
    """Measure latency and throughput. Exits non-zero if any request failed."""
    settings, plan = _endpoint(ctx, recipe, url, None)
    levels = _levels(concurrency)
    with ChatClient(settings) as client:
        name = model or (plan.served_name if plan else client.model)
    config = bench.BenchConfig(
        model=name,
        concurrency=levels,
        requests_per_level=requests,
        prompt_tokens=prompt_tokens,
        max_tokens=max_tokens,
        cached=cached,
        ignore_eos=ignore_eos,
        warmup_requests=warmup,
    )
    report = bench.run_bench(
        settings,
        config,
        on_level=lambda level: err.print(
            f"concurrency {level.concurrency}: {level.output_tokens_per_s:.1f} tokens/s, "
            f"{level.errors} errors"
        ),
    )
    if plan:
        # Reports get shared. Only URLs are masked: model names must stay readable.
        report.server_command = [redact(arg) if "://" in arg else arg for arg in plan.argv()]
    markdown = bench.to_markdown(report)
    if output is not None:
        write_json(output.with_name(f"{output.name}.json"), report.to_dict())
        atomic_write_text(output.with_name(f"{output.name}.md"), markdown)
    typer.echo(json.dumps(report.to_dict(), indent=2) if as_json else markdown)
    if report.errors:
        raise typer.Exit(EndpointError.exit_code)


@adapter_app.command("promote")
def promote_command(
    ctx: typer.Context,
    *,
    path: Annotated[Path, typer.Argument(help="Adapter directory; the server must see it too.")],
    name: Annotated[str, typer.Option("--name", help="Adapter name used in the evaluation.")],
    gate_report: Annotated[
        Path | None, typer.Option("--gate-report", help="Report from 'artifish eval gate'.")
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Promote without a passing gate; needs --reason.")
    ] = False,
    reason: Annotated[str | None, typer.Option(help="Recorded in the history.")] = None,
    allow_base_mismatch: MismatchOpt = False,
    url: UrlOpt = None,
    state: StateOpt = adapters.DEFAULT_STATE_FILE,
    as_json: JsonOpt = False,
) -> None:
    """Load an adapter that passed its gate, verify it and make it active.

    The server must run with runtime_lora: true. vLLM intends that for trusted
    clients only, so this refuses an unauthenticated server that is not local.
    """
    candidate = adapters.Candidate(
        path=path,
        name=name,
        gate_report=gate_report,
        force=force,
        reason=reason,
        allow_base_mismatch=allow_base_mismatch,
    )
    registry = adapters.promote(_endpoint(ctx, None, url, None)[0], state, candidate, note=_note)
    _print_switch(registry, as_json)


@adapter_app.command("rollback")
def rollback_command(
    ctx: typer.Context,
    *,
    reason: Annotated[str | None, typer.Option(help="Recorded in the history.")] = None,
    url: UrlOpt = None,
    state: StateOpt = adapters.DEFAULT_STATE_FILE,
    as_json: JsonOpt = False,
) -> None:
    """Go back to the previous adapter, or to the base model if there was none."""
    registry = adapters.rollback(_endpoint(ctx, None, url, None)[0], state, reason=reason)
    _print_switch(registry, as_json)


@adapter_app.command("reload")
def reload_command(
    ctx: typer.Context, url: UrlOpt = None, state: StateOpt = adapters.DEFAULT_STATE_FILE
) -> None:
    """Load the active and previous adapters again after a server restart."""
    loaded = adapters.reload(_endpoint(ctx, None, url, None)[0], state)
    typer.echo("\n".join(loaded) if loaded else "nothing to load")


@adapter_app.command("active")
def active_command(state: StateOpt = adapters.DEFAULT_STATE_FILE) -> None:
    """Print the name clients should send as the model, and nothing else."""
    typer.echo(adapters.active_name(state))


@adapter_app.command("status")
def status_command(
    ctx: typer.Context,
    *,
    url: UrlOpt = None,
    state: StateOpt = adapters.DEFAULT_STATE_FILE,
    as_json: JsonOpt = False,
) -> None:
    """Show the registry and whether the server is actually serving it."""
    registry = adapters.load_registry(state)
    status = adapters.status(_endpoint(ctx, None, url, 5.0)[0], registry)
    if as_json:
        typer.echo(json.dumps(status, indent=2))
        return
    if not registry.active_name:
        typer.echo("no adapter has been promoted")
        return
    for role in ("active", "previous"):
        entry = status[role]
        if entry is not None:
            typer.echo(f"{role:9} {entry['name']}{_served_text(entry['served'])}")
    typer.echo("history:")
    for event in registry.history[-10:]:
        forced = " FORCED" if event.forced else ""
        why = f"  ({event.reason})" if event.reason else ""
        typer.echo(f"  {event.at}  {event.action}{forced}  {event.replaced} -> {event.active}{why}")


def _plan(ctx: typer.Context, recipe: Path | None, overrides: Mapping[str, Any]) -> ServePlan:
    model = settings_from(ctx).model
    return load_plan(recipe, overrides, model=str(model.path) if model.path else model.id)


def _overrides(params: Mapping[str, Any]) -> dict[str, Any]:
    """The command line options that are plan fields; the option names match them."""
    values = {key: params[key] for key in ServePlan.model_fields if key in params}
    # A plain flag is False when absent, which must not override the recipe.
    if not values.get("allow_base_mismatch"):
        values.pop("allow_base_mismatch", None)
    if lora := params.get("lora"):
        values["lora_modules"] = dict(_split_lora(item) for item in lora)
    return values


def _split_lora(item: str) -> tuple[str, str]:
    name, separator, path = item.partition("=")
    if not (separator and name and path):
        raise ConfigError(f"--lora expects NAME=PATH, got '{item}'")
    return name, path


def _api_key(ctx: typer.Context) -> str | None:
    """The key vLLM should require: its own variable first, then the client setting."""
    if key := os.environ.get(API_KEY_ENV):
        return key
    configured = settings_from(ctx).endpoint.api_key
    return configured.get_secret_value() or None if configured else None


def _endpoint(
    ctx: typer.Context, recipe: Path | None, url: str | None, timeout: float | None
) -> tuple[EndpointSettings, ServePlan | None]:
    plan = _plan(ctx, recipe, {}) if recipe else None
    base_url = url or (plan.client_url if plan else None)
    return (
        endpoint_settings(settings_from(ctx).endpoint, base_url=base_url, timeout_s=timeout),
        plan,
    )


def _levels(text: str) -> tuple[int, ...]:
    try:
        levels = tuple(int(part) for part in text.split(","))
    except ValueError:
        levels = ()
    if not levels or min(levels) < 1:
        raise ConfigError("--concurrency expects positive numbers such as 1,4,16")
    return levels


def _print_notes(plan: ServePlan) -> None:
    for text in plan.warnings():
        _note(text)


def _note(text: str) -> None:
    err.print(f"note: {redact(text)}", markup=False, highlight=False)


def _print_switch(registry: adapters.Registry, as_json: bool) -> None:
    if as_json:
        typer.echo(registry.model_dump_json(indent=2))
        return
    typer.echo(f"active: {registry.active_name}")
    previous = registry.previous.served_name if registry.previous else "the base model"
    err.print(
        f"Rollback target: {previous}. Clients keep the name they were started with; point them "
        "at the new one with ARTIFISH_ENDPOINT__MODEL=$(artifish adapter active).",
        markup=False,
        highlight=False,
    )


def _served_text(served: bool | None) -> str:
    if served is None:
        return "  (server not reachable)"
    return "  (served)" if served else "  (NOT served: run 'artifish adapter reload')"
