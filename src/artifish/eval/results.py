"""The files of one evaluation run.

``<run>/run.json``       what was asked, how, and whether it finished
``<run>/scores.jsonl``   one row per (prompt, sample)
``<run>/answers.jsonl``  what the model said, so scores can be audited

Rows are appended and synced as they arrive, so an interrupted run loses at most
the requests in flight. A failed row has ``score: null`` and is retried on the
next run; it is never a zero.
"""

from __future__ import annotations

import json
import os
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from artifish.errors import ConfigError, DataError
from artifish.fsio import read_jsonl, write_jsonl

MANIFEST = "run.json"
SCORES = "scores.jsonl"
ANSWERS = "answers.jsonl"

#: Above this share of answers cut off by the token limit, scores mostly
#: measure the limit: the conclusion comes last and is what gets lost.
TRUNCATION_WARNING = 0.03

Key = tuple[str, int]


class ScoreRow(BaseModel):
    model: str
    id: str
    category: str
    sample: int = Field(ge=0)
    score: float | None = Field(ge=0, le=1, allow_inf_nan=False)
    passed: bool
    detail: dict[str, Any] = Field(default_factory=dict)

    @property
    def key(self) -> Key:
        return self.id, self.sample

    @property
    def error(self) -> str | None:
        """``request`` or ``judge`` when this row has no score."""
        if self.score is not None:
            return None
        return str((self.detail.get("error") or {}).get("kind", "unknown"))

    @property
    def truncated(self) -> bool:
        return bool(self.detail.get("truncated"))


class SamplingSettings(BaseModel):
    """Generation settings. Two runs are comparable only when these match."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_tokens: int = Field(ge=1)
    temperature: float = Field(ge=0)
    top_p: float = Field(gt=0, le=1)
    seed: int = 0


class JudgeIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    rubric: str
    rubric_sha256: str


class RunManifest(BaseModel):
    model: str
    base_url: str
    status: Literal["running", "completed", "incomplete"]
    prompts_file: str
    prompts: dict[str, str]  # id -> digest of the question and its scoring
    samples: int = Field(ge=1)
    settings: SamplingSettings
    judge: JudgeIdentity | None
    adapter_sha256: str | None = None  # which files were served, if the operator said so
    artifish_version: str
    started_at: str
    finished_at: str | None = None

    def expected(self) -> set[Key]:
        return {(id_, sample) for id_ in self.prompts for sample in range(self.samples)}


@dataclass(frozen=True)
class ScoredRun:
    """A run directory loaded for analysis."""

    path: Path
    manifest: RunManifest
    rows: list[ScoreRow]
    reused: int = 0  # answers that an earlier invocation had already collected
    _scored: dict[str, list[ScoreRow]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        scored: dict[str, list[ScoreRow]] = defaultdict(list)
        for row in self.rows:
            if row.score is not None:
                scored[row.id].append(row)
        object.__setattr__(self, "_scored", dict(scored))

    @property
    def scored(self) -> dict[str, list[ScoreRow]]:
        """Rows that have a score, by prompt id."""
        return self._scored

    def prompt_means(self) -> dict[str, float]:
        return {id_: fmean(r.score or 0.0 for r in rows) for id_, rows in self._scored.items()}

    def categories(self) -> dict[str, str]:
        return {row.id: row.category for row in self.rows}

    def truncated_share(self) -> float:
        scored = [r for rows in self._scored.values() for r in rows]
        return sum(r.truncated for r in scored) / len(scored) if scored else 0.0

    def problems(self) -> list[str]:
        """Why this run is incomplete; empty when every expected row has a score.

        Counted from the rows, not taken from the manifest's status.
        """
        by_key = {row.key: row for row in self.rows}
        errors: dict[str, int] = defaultdict(int)
        for row in by_key.values():
            if row.error:
                errors[row.error] += 1
        out = [f"{count} {kind} error(s)" for kind, count in sorted(errors.items())]
        expected = self.manifest.expected()
        if missing := len(expected - by_key.keys()):
            out.append(f"{missing} missing sample(s)")
        if extra := len(by_key.keys() - expected):
            out.append(f"{extra} sample(s) that are not part of the run")
        if foreign := {r.model for r in self.rows} - {self.manifest.model}:
            out.append(f"rows from another model ({', '.join(sorted(foreign))})")
        return out


def load_run(path: Path | str) -> ScoredRun:
    path = Path(path)
    if not path.is_dir():
        raise DataError(f"{path}: not a run directory; create one with 'artifish eval run'")
    manifest = load_manifest(path)
    if manifest is None:
        raise DataError(f"{path}: no {MANIFEST}; create the run with 'artifish eval run'")
    return ScoredRun(path=path, manifest=manifest, rows=load_scores(path / SCORES))


def load_manifest(path: Path) -> RunManifest | None:
    file = path / MANIFEST
    if not file.is_file():
        return None
    try:
        return RunManifest.model_validate_json(file.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise DataError(f"{file}: not a run manifest: {_first_problem(exc)}") from None


def load_scores(path: Path) -> list[ScoreRow]:
    """Latest row for each sample; a retry supersedes the error before it."""
    rows: dict[Key, ScoreRow] = {}
    for number, raw in enumerate(read_jsonl(path) if path.exists() else (), start=1):
        try:
            row = ScoreRow.model_validate(raw)
        except ValidationError as exc:
            raise DataError(f"{path}: row {number}: {_first_problem(exc)}") from None
        rows[row.key] = row
    return list(rows.values())


class JsonlLog:
    """Append-only JSONL that survives crashes. Safe to use from threads."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        repair_tail(path)
        self._file = path.open("ab")

    def append(self, row: dict[str, Any]) -> None:
        data = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
        with self._lock:
            self._file.write(data)
            self._file.flush()
            os.fsync(self._file.fileno())

    def close(self) -> None:
        self._file.close()


def repair_tail(path: Path) -> None:
    """Drop a half-written last line, which would otherwise swallow the next row."""
    if not path.exists():
        return
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return
    with path.open("r+b") as handle:
        handle.truncate(data.rfind(b"\n") + 1)


def compact(path: Path, order: dict[Key, int]) -> None:
    """Keep the latest row per sample, in prompt order, once a run is over."""
    rows = {(row["id"], row["sample"]): row for row in read_jsonl(path)}
    write_jsonl(path, [rows[key] for key in sorted(rows, key=lambda k: order.get(k, len(order)))])


def check_resumable(old: RunManifest, new: RunManifest, path: Path) -> None:
    """A directory may be continued or extended, never mixed with another setup."""
    changed = [
        name
        for name in ("model", "settings", "judge", "adapter_sha256")
        if getattr(old, name) != getattr(new, name)
    ]
    if any(new.prompts.get(id_) != digest for id_, digest in old.prompts.items()):
        changed.append("prompts")
    if new.samples < old.samples:
        changed.append("samples")
    if changed:
        raise ConfigError(
            f"{path} already holds a run with different {', '.join(changed)}; "
            "use another output directory (more prompts or samples can be added in place)"
        )


def storable(text: str) -> str:
    """Replace lone surrogates, which a server can send but UTF-8 cannot carry."""
    return text.encode("utf-8", "replace").decode("utf-8")


def _first_problem(exc: ValidationError) -> str:
    error = exc.errors(include_input=False, include_url=False)[0]
    return ": ".join([*(str(part) for part in error["loc"]), error["msg"]])
