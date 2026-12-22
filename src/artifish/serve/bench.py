"""Measure a server the way its users experience it.

Three things commonly make such numbers wrong, and this module avoids them:
counting stream chunks as tokens (servers pack several tokens into a chunk),
sending one prompt repeatedly (the prefix cache then skips the prompt work),
and including the first requests after start-up.
"""

from __future__ import annotations

import math
import queue
import random
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from artifish import __version__
from artifish.config import EndpointSettings
from artifish.errors import EndpointError
from artifish.llm import ChatClient
from artifish.redact import redact

_VOCABULARY = """
alert host login denied packet source beacon kernel process registry service token query domain
port session payload cluster policy scan module driver record trace audit socket
"""

# Common English words take a little over one token each in current tokenizers.
# Only the target depends on this; results report what the server counted.
_TOKENS_PER_WORD = 1.1


@dataclass(frozen=True, slots=True)
class BenchConfig:
    """What to send. Stored with the results, which mean nothing without it."""

    model: str
    concurrency: tuple[int, ...] = (1, 4, 16)
    requests_per_level: int = 32
    prompt_tokens: int = 512
    max_tokens: int = 128
    #: Send one identical prompt, to measure prefix-cache hits on purpose.
    cached: bool = False
    #: Always generate max_tokens (vLLM extension), so runs are comparable.
    ignore_eos: bool = True
    warmup_requests: int = 2
    seed: int = 0


@dataclass(frozen=True, slots=True)
class Sample:
    """One request. ``error`` is set instead of the measurements when it failed."""

    ttft_s: float = 0.0
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None

    @property
    def decode_tokens_per_s(self) -> float | None:
        """Speed after the first token, or None when there is nothing to time."""
        decoding = self.latency_s - self.ttft_s
        if self.completion_tokens < 2 or decoding <= 0:
            return None
        return (self.completion_tokens - 1) / decoding


@dataclass(frozen=True, slots=True)
class LevelResult:
    """Aggregates for one concurrency level. Times are seconds, speeds tokens/s."""

    concurrency: int
    requests: int
    errors: int
    wall_s: float
    mean_prompt_tokens: float
    mean_completion_tokens: float
    ttft_p50_s: float | None
    ttft_p95_s: float | None
    latency_p50_s: float | None
    latency_p95_s: float | None
    decode_tokens_per_s_p50: float | None
    output_tokens_per_s: float
    requests_per_s: float
    error_samples: tuple[str, ...] = ()


@dataclass(slots=True)
class BenchReport:
    base_url: str
    config: BenchConfig
    started_at: str
    levels: list[LevelResult] = field(default_factory=list)
    server_command: list[str] | None = None

    @property
    def errors(self) -> int:
        return sum(level.errors for level in self.levels)

    def to_dict(self) -> dict[str, Any]:
        return {"artifish_version": __version__, **asdict(self)}


def run_bench(
    settings: EndpointSettings,
    config: BenchConfig,
    *,
    on_level: Callable[[LevelResult], None] = lambda _: None,
) -> BenchReport:
    """Warm the server up, then measure each concurrency level in turn."""
    report = BenchReport(
        redact(settings.base_url), config, datetime.now(UTC).isoformat(timespec="seconds")
    )
    prompts = _Prompts(config)
    warmup = _run(settings, config, prompts, min(config.concurrency), config.warmup_requests)[0]
    if warmup and all(sample.error for sample in warmup):
        hint = ""
        if "ignore_eos" in str(warmup[0].error):
            hint = "; this server does not support ignore_eos, so add --no-ignore-eos"
        raise EndpointError(f"the warm-up requests failed: {warmup[0].error}{hint}")
    for concurrency in config.concurrency:
        # Fewer requests than workers would never reach the requested load.
        count = max(config.requests_per_level, concurrency)
        samples, wall = _run(settings, config, prompts, concurrency, count)
        level = summarize(concurrency, samples, wall)
        report.levels.append(level)
        on_level(level)
    return report


def summarize(concurrency: int, samples: Sequence[Sample], wall_s: float) -> LevelResult:
    """Aggregate one level; failed requests count as errors and nothing else."""
    good = [sample for sample in samples if sample.error is None]
    errors = [sample.error for sample in samples if sample.error is not None]
    decode = [speed for s in good if (speed := s.decode_tokens_per_s) is not None]
    output = sum(sample.completion_tokens for sample in good)
    return LevelResult(
        concurrency=concurrency,
        requests=len(samples),
        errors=len(errors),
        wall_s=wall_s,
        mean_prompt_tokens=_mean([s.prompt_tokens for s in good]),
        mean_completion_tokens=_mean([s.completion_tokens for s in good]),
        ttft_p50_s=percentile([s.ttft_s for s in good], 50),
        ttft_p95_s=percentile([s.ttft_s for s in good], 95),
        latency_p50_s=percentile([s.latency_s for s in good], 50),
        latency_p95_s=percentile([s.latency_s for s in good], 95),
        decode_tokens_per_s_p50=percentile(decode, 50),
        output_tokens_per_s=output / wall_s if wall_s > 0 else 0.0,
        requests_per_s=len(good) / wall_s if wall_s > 0 else 0.0,
        error_samples=tuple(dict.fromkeys(errors))[:3],
    )


def percentile(values: Sequence[float], percent: float) -> float | None:
    """Nearest-rank percentile: always a value that was actually observed."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percent / 100 * len(ordered)) - 1)]


def to_markdown(report: BenchReport) -> str:
    """A report that still makes sense when it is pasted somewhere else."""
    config = report.config
    prompts = "one repeated prompt (prefix cache hits)" if config.cached else "unique prefixes"
    lines = [
        f"# Benchmark: {config.model}",
        "",
        f"- Server: {report.base_url}",
        f"- Started: {report.started_at} (ArtiFish {__version__})",
        f"- Prompts: about {config.prompt_tokens} tokens, {prompts}",
        f"- Output: up to {config.max_tokens} tokens"
        + (", end-of-text ignored" if config.ignore_eos else ""),
        f"- Warm-up: {config.warmup_requests} requests, excluded",
    ]
    if report.server_command:
        lines.append(f"- Server command (from the recipe): `{' '.join(report.server_command)}`")
    lines += [
        "",
        "| Concurrency | Requests | Errors | Prompt tok | Output tok | TTFT p50 / p95 (s) "
        "| Latency p50 / p95 (s) | Decode tok/s p50 | Output tok/s total | Req/s |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for level in report.levels:
        lines.append(
            f"| {level.concurrency} | {level.requests} | {level.errors} "
            f"| {level.mean_prompt_tokens:.0f} | {level.mean_completion_tokens:.0f} "
            f"| {_num(level.ttft_p50_s, 3)} / {_num(level.ttft_p95_s, 3)} "
            f"| {_num(level.latency_p50_s, 2)} / {_num(level.latency_p95_s, 2)} "
            f"| {_num(level.decode_tokens_per_s_p50, 1)} | {level.output_tokens_per_s:.1f} "
            f"| {level.requests_per_s:.2f} |"
        )
    samples = dict.fromkeys(text for level in report.levels for text in level.error_samples)
    if samples:
        lines += ["", "Errors seen:", "", *(f"- {text}" for text in samples)]
    return "\n".join(lines) + "\n"


class _Prompts:
    """Hands out prompts of the configured length."""

    def __init__(self, config: BenchConfig) -> None:
        self._random = random.Random(config.seed)  # noqa: S311 - not a secret
        self._words = max(1, round(config.prompt_tokens / _TOKENS_PER_WORD))
        self._fixed = self._make() if config.cached else None

    def next(self) -> str:
        return self._fixed or self._make()

    def _make(self) -> str:
        words = self._random.choices(_VOCABULARY.split(), k=self._words)
        # The unique part comes first: a prefix cache matches from the start, so
        # a nonce at the end would still let nearly the whole prompt hit.
        return f"{uuid4().hex} Summarise these events: {' '.join(words)}"


def _run(
    settings: EndpointSettings, config: BenchConfig, prompts: _Prompts, concurrency: int, count: int
) -> tuple[list[Sample], float]:
    """Send ``count`` requests, keeping ``concurrency`` of them in flight."""
    if count == 0:
        return [], 0.0
    todo: queue.SimpleQueue[str] = queue.SimpleQueue()
    for _ in range(count):
        todo.put(prompts.next())

    def worker() -> list[Sample]:
        samples: list[Sample] = []
        # A client each: a shared pool caps connections and would queue
        # requests here while the clock is running.
        with ChatClient(settings) as client:
            while True:
                try:
                    prompt = todo.get_nowait()
                except queue.Empty:
                    return samples
                samples.append(_measure(client, config, prompt))

    workers = min(concurrency, count)
    with ThreadPoolExecutor(workers) as pool:
        started = time.perf_counter()
        futures = [pool.submit(worker) for _ in range(workers)]
        samples = [sample for future in futures for sample in future.result()]
        return samples, time.perf_counter() - started


def _measure(client: ChatClient, config: BenchConfig, prompt: str) -> Sample:
    options: dict[str, Any] = {"max_tokens": config.max_tokens, "temperature": 0}
    if config.ignore_eos:
        options["ignore_eos"] = True
    stream = client.stream([{"role": "user", "content": prompt}], model=config.model, **options)
    try:
        for _ in stream:
            pass
    except EndpointError as exc:
        return Sample(error=redact(str(exc)))
    if stream.completion_tokens is None:
        return Sample(error="the server did not report token usage for a streamed answer")
    if stream.ttft_s is None:
        return Sample(error="the server returned no text")
    return Sample(
        ttft_s=stream.ttft_s,
        latency_s=stream.latency_s,
        prompt_tokens=stream.prompt_tokens or 0,
        completion_tokens=stream.completion_tokens,
    )


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _num(value: float | None, digits: int) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"
