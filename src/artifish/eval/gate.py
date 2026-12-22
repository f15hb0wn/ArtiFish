"""Decide whether a candidate model may replace the baseline.

Every condition must hold. The verdict separates "the candidate is worse" from
"this evaluation cannot tell", because the next step differs: drop the candidate,
or add prompts.

An unchanged model still passes by luck in roughly 3 of 100 attempts, so trying
candidate after candidate against one prompt set will eventually promote noise.
Confirm a promotion that matters on prompts no candidate was selected with.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from statistics import fmean
from typing import Any, Literal

from artifish.errors import ConfigError, DataError
from artifish.eval.results import SCORES, TRUNCATION_WARNING, ScoredRun
from artifish.eval.stats import RESAMPLES, bootstrap_ci, minimum_detectable_effect
from artifish.fsio import sha256_file

# Percentile intervals are too narrow below roughly this many prompts, which
# would let noise through.
MIN_PROMPTS = 10
MIN_CATEGORY_PROMPTS = 5

# Scores are sums of decimals; 0.05 must still count as reaching 0.05.
_EPSILON = 1e-9

Verdict = Literal["promoted", "worse", "insufficient", "inconclusive", "invalid"]


@dataclass(frozen=True, slots=True)
class Condition:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True, slots=True)
class CategoryResult:
    prompts: int
    baseline: float
    candidate: float
    uplift: float
    uplift_ci: tuple[float, float]
    too_small: bool
    regressed: bool


@dataclass(frozen=True, slots=True)
class Comparison:
    """Paired statistics over the prompts both runs have scores for."""

    baseline: float
    candidate: float
    uplift: float
    uplift_ci: tuple[float, float]
    minimum_detectable: float | None
    differences: dict[str, float]
    categories: dict[str, CategoryResult]


@dataclass(frozen=True, slots=True)
class GateResult:
    promoted: bool
    verdict: Verdict
    baseline: str
    candidate: str
    comparison: Comparison
    conditions: tuple[Condition, ...]
    warnings: tuple[str, ...]
    samples: int
    thresholds: dict[str, float]
    scores_sha256: dict[str, str]
    candidate_adapter_sha256: str | None = None

    @property
    def reasons(self) -> list[str]:
        return [f"{'pass' if c.passed else 'FAIL'}: {c.name}: {c.detail}" for c in self.conditions]

    def to_json(self) -> dict[str, Any]:
        stats = self.comparison
        return {
            "promoted": self.promoted,
            "verdict": self.verdict,
            "baseline": self.baseline,
            "candidate": self.candidate,
            "candidate_adapter_sha256": self.candidate_adapter_sha256,
            "uplift": stats.uplift,
            "uplift_ci": list(stats.uplift_ci),
            "minimum_detectable_effect": stats.minimum_detectable,
            "reasons": self.reasons,
            "conditions": [asdict(c) for c in self.conditions],
            "warnings": list(self.warnings),
            "categories": {
                name: {**asdict(c), "uplift_ci": list(c.uplift_ci)}
                for name, c in stats.categories.items()
            },
            "prompts": len(stats.differences),
            "samples": self.samples,
            "thresholds": self.thresholds,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "scores_sha256": self.scores_sha256,
        }


def compare(
    baseline: ScoredRun,
    candidate: ScoredRun,
    *,
    max_regression: float = 0.05,
    resamples: int = RESAMPLES,
) -> Comparison:
    base, cand = baseline.prompt_means(), candidate.prompt_means()
    shared = [id_ for id_ in base if id_ in cand]
    if not shared:
        raise DataError(f"{baseline.path} and {candidate.path} have no scored prompt in common")
    differences = {id_: cand[id_] - base[id_] for id_ in shared}
    category_of = baseline.categories()
    groups: dict[str, list[str]] = defaultdict(list)
    for id_ in shared:
        groups[category_of[id_]].append(id_)

    def category(ids: list[str]) -> CategoryResult:
        values = [differences[i] for i in ids]
        uplift = fmean(values)
        return CategoryResult(
            prompts=len(ids),
            baseline=fmean(base[i] for i in ids),
            candidate=fmean(cand[i] for i in ids),
            uplift=uplift,
            uplift_ci=bootstrap_ci(values, resamples=resamples),
            too_small=len(ids) < MIN_CATEGORY_PROMPTS,
            regressed=uplift < -max_regression - _EPSILON,
        )

    values = list(differences.values())
    return Comparison(
        baseline=fmean(base[i] for i in shared),
        candidate=fmean(cand[i] for i in shared),
        uplift=fmean(values),
        uplift_ci=bootstrap_ci(values, resamples=resamples),
        minimum_detectable=minimum_detectable_effect(values),
        differences=differences,
        categories={name: category(ids) for name, ids in sorted(groups.items())},
    )


def evaluate_gate(
    baseline: ScoredRun,
    candidate: ScoredRun,
    *,
    min_uplift: float = 0.05,
    max_regression: float = 0.05,
    resamples: int = RESAMPLES,
) -> GateResult:
    """Check every promotion condition; never stops at the first failure."""
    if baseline.path.resolve() == candidate.path.resolve():
        raise ConfigError("baseline and candidate are the same run directory")
    if min_uplift < 0 or max_regression < 0:
        raise ConfigError("min_uplift and max_regression must not be negative")
    stats = compare(baseline, candidate, max_regression=max_regression, resamples=resamples)
    validity = (
        _complete(baseline, candidate),
        _same_questions(baseline, candidate),
        _same_conditions(baseline, candidate),
    )
    evidence = (
        _enough_prompts(stats),
        _significant(stats, min_uplift),
        _large_enough(stats, min_uplift),
        _no_regression(stats, max_regression),
    )
    conditions = validity + evidence
    promoted = all(c.passed for c in conditions)
    valid = all(c.passed for c in validity)
    return GateResult(
        promoted=promoted,
        verdict="promoted" if promoted else _verdict(stats, evidence) if valid else "invalid",
        baseline=baseline.manifest.model,
        candidate=candidate.manifest.model,
        comparison=stats,
        conditions=conditions,
        warnings=_warnings(baseline, candidate, stats),
        samples=min(baseline.manifest.samples, candidate.manifest.samples),
        thresholds={"min_uplift": min_uplift, "max_regression": max_regression},
        scores_sha256={
            "baseline": sha256_file(baseline.path / SCORES),
            "candidate": sha256_file(candidate.path / SCORES),
        },
        candidate_adapter_sha256=candidate.manifest.adapter_sha256,
    )


def _verdict(stats: Comparison, evidence: tuple[Condition, ...]) -> Verdict:
    """Why a valid comparison did not promote."""
    enough, significant, large, no_regression = (c.passed for c in evidence)
    if not enough:
        return "inconclusive"
    # Only call it worse when the interval says so, not on a point estimate.
    if stats.uplift_ci[1] < -_EPSILON or any(
        c.regressed and not c.too_small and c.uplift_ci[1] < -_EPSILON
        for c in stats.categories.values()
    ):
        return "worse"
    if significant and no_regression and not large:
        return "insufficient"
    return "inconclusive"


def _complete(baseline: ScoredRun, candidate: ScoredRun) -> Condition:
    problems = [
        f"{role}: {', '.join(found)}"
        for role, run in (("baseline", baseline), ("candidate", candidate))
        if (found := run.problems())
    ]
    if problems:
        detail = "; ".join(problems) + ". Repeat the same 'artifish eval run' command to fill gaps"
    else:
        rows = len(baseline.rows), len(candidate.rows)
        detail = f"all {rows[0]} baseline and {rows[1]} candidate samples have a score"
    return Condition("complete runs", not problems, detail)


def _same_questions(baseline: ScoredRun, candidate: ScoredRun) -> Condition:
    a, b = baseline.manifest, candidate.manifest
    problems = []
    if only := len(a.prompts.keys() - b.prompts.keys()):
        problems.append(f"{only} prompt(s) only in the baseline")
    if only := len(b.prompts.keys() - a.prompts.keys()):
        problems.append(f"{only} prompt(s) only in the candidate")
    if edited := sum(b.prompts.get(i, digest) != digest for i, digest in a.prompts.items()):
        problems.append(f"{edited} prompt(s) differ in wording, checks or reference")
    if a.samples != b.samples:
        problems.append(f"{a.samples} samples per prompt against {b.samples}")
    detail = "; ".join(problems) or f"{len(a.prompts)} prompts, {a.samples} samples each"
    return Condition("same prompts and samples", not problems, detail)


def _same_conditions(baseline: ScoredRun, candidate: ScoredRun) -> Condition:
    a, b = baseline.manifest, candidate.manifest
    # Seeds may differ: they change which samples are drawn, not their quality.
    problems = [
        f"{name} {getattr(a.settings, name)} against {getattr(b.settings, name)}"
        for name in ("max_tokens", "temperature", "top_p")
        if getattr(a.settings, name) != getattr(b.settings, name)
    ]
    if a.judge != b.judge:
        problems.append(f"judge {_judge_name(a.judge)} against {_judge_name(b.judge)}")
    detail = "; ".join(problems) or f"same generation settings, judge {_judge_name(a.judge)}"
    return Condition("same scoring conditions", not problems, detail)


def _judge_name(judge: Any) -> str:
    if judge is None:
        return "none"
    return f"{judge.model} with rubric {judge.rubric}@{judge.rubric_sha256[:8]}"


def _enough_prompts(stats: Comparison) -> Condition:
    n = len(stats.differences)
    return Condition("enough prompts", n >= MIN_PROMPTS, f"{n} compared, {MIN_PROMPTS} needed")


def _significant(stats: Comparison, min_uplift: float) -> Condition:
    low, high = stats.uplift_ci
    detail = f"95% interval of the paired uplift is [{low:+.3f}, {high:+.3f}]; it must be above 0"
    passed = low > _EPSILON
    mde = stats.minimum_detectable
    if not passed and high > 0 and mde:
        detail += f". This set usually detects a change of {mde:.3f} or more"
        if 0 < min_uplift < mde:
            needed = round(len(stats.differences) * (mde / min_uplift) ** 2)
            detail += (
                f"; showing that an uplift of {min_uplift:.3f} is above 0 would take about "
                f"{needed} prompts"
            )
    return Condition("uplift is real", passed, detail)


def _large_enough(stats: Comparison, min_uplift: float) -> Condition:
    return Condition(
        "uplift is large enough",
        stats.uplift >= min_uplift - _EPSILON,
        f"{stats.baseline:.3f} to {stats.candidate:.3f} is {stats.uplift:+.3f}; "
        f"at least {min_uplift:+.3f} is required",
    )


def _no_regression(stats: Comparison, max_regression: float) -> Condition:
    """A small category still blocks; it is only labelled as weak evidence.

    Wrongly holding a model back costs a few more prompts; wrongly promoting one
    puts the regression in front of users.
    """
    dropped = [
        f"{name} {c.uplift:+.3f} over {c.prompts} prompt(s)"
        + (", too few to tell from noise" if c.too_small else "")
        for name, c in stats.categories.items()
        if c.regressed
    ]
    if dropped:
        detail = f"dropped by more than {max_regression:.3f}: " + "; ".join(dropped)
    else:
        name, worst = min(stats.categories.items(), key=lambda item: item[1].uplift)
        detail = f"lowest is {name} at {worst.uplift:+.3f}; {-max_regression:+.3f} is the limit"
    return Condition("no category regresses", not dropped, detail)


def _warnings(baseline: ScoredRun, candidate: ScoredRun, stats: Comparison) -> tuple[str, ...]:
    out = [
        f"category {name} has only {c.prompts} prompt(s); "
        f"{MIN_CATEGORY_PROMPTS} or more are needed to judge it"
        for name, c in stats.categories.items()
        if c.too_small
    ]
    for role, run in (("baseline", baseline), ("candidate", candidate)):
        if (share := run.truncated_share()) > TRUNCATION_WARNING:
            out.append(
                f"{share:.0%} of the {role} answers hit the token limit "
                f"({run.manifest.settings.max_tokens}), which can look like a quality difference"
            )
    return tuple(out)
