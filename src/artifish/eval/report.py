"""Markdown reports for people.

An average can hide that a model got much better at one kind of question and
broke on another, so every report lists the individual prompts that moved most.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from statistics import fmean

from artifish.errors import DataError
from artifish.eval.gate import MIN_PROMPTS, compare
from artifish.eval.results import TRUNCATION_WARNING, ScoredRun, ScoreRow
from artifish.eval.stats import bootstrap_ci, pass_hat_k

_LISTED = 10
_MAX_CELL = 160


def run_report(run: ScoredRun) -> str:
    """One model: scores by category and the prompts it did worst on."""
    means = run.prompt_means()
    if not means:
        raise DataError(f"{run.path}: no scored answers to report")
    manifest = run.manifest
    judge = manifest.judge
    lines = [
        f"# Evaluation of {_cell(manifest.model)}",
        "",
        f"- Prompts: {len(means)} of {len(manifest.prompts)}, {manifest.samples} samples each",
        f"- Mean score: {fmean(means.values()):.3f} (95% interval {_interval(means.values())})",
        f"- Judge: {_cell(judge.model) + ', rubric ' + _cell(judge.rubric) if judge else 'none'}",
        f"- Answers cut off by the token limit: {run.truncated_share():.1%}",
        *_caveats([("This run", run)], len(means)),
        "",
        "## Categories",
        "",
        *_table(
            ("Category", "Prompts", "Score", "95% interval", "Passed"),
            (
                (
                    name,
                    str(len(ids)),
                    f"{fmean(means[i] for i in ids):.3f}",
                    _interval(means[i] for i in ids),
                    f"{fmean(r.passed for i in ids for r in run.scored[i]):.0%}",
                )
                for name, ids in _by_category(run, means).items()
            ),
        ),
    ]
    worst = [i for i in sorted(means, key=lambda i: (means[i], i)) if means[i] < 1][:_LISTED]
    if worst:
        category = run.categories()
        lines += [
            "",
            "## Lowest-scoring prompts",
            "",
            *_table(
                ("Prompt", "Category", "Score", "Usual problem"),
                ((i, category[i], f"{means[i]:.3f}", _problem(run.scored[i])) for i in worst),
            ),
        ]
    return "\n".join(lines) + "\n"


def comparison_report(baseline: ScoredRun, candidate: ScoredRun) -> str:
    """Two models on the same prompts. Statistics only; the gate gives the verdict."""
    stats = compare(baseline, candidate)
    category = baseline.categories()
    before, after = baseline.prompt_means(), candidate.prompt_means()
    low, high = stats.uplift_ci

    def movers(ids: Sequence[str]) -> list[str]:
        if not ids:
            return ["None."]
        return _table(
            ("Prompt", "Category", "Baseline", "Candidate", "Change", "Candidate's usual problem"),
            (
                (
                    i,
                    category[i],
                    f"{before[i]:.3f}",
                    f"{after[i]:.3f}",
                    f"{stats.differences[i]:+.3f}",
                    _problem(candidate.scored[i]),
                )
                for i in ids
            ),
        )

    ranked = sorted(stats.differences, key=lambda i: (stats.differences[i], i))
    losses = [i for i in ranked if stats.differences[i] < 0][:_LISTED]
    wins = [i for i in reversed(ranked) if stats.differences[i] > 0][:_LISTED]
    return (
        "\n".join(
            [
                f"# {_cell(candidate.manifest.model)} compared with "
                f"{_cell(baseline.manifest.model)}",
                "",
                f"- Prompts compared: {len(stats.differences)}",
                f"- Mean score: {stats.baseline:.3f} before, {stats.candidate:.3f} after",
                f"- Paired uplift: {stats.uplift:+.3f} (95% interval {low:+.3f} to {high:+.3f})",
                *_caveats(
                    [("Baseline", baseline), ("Candidate", candidate)], len(stats.differences)
                ),
                "",
                "## Categories",
                "",
                *_table(
                    ("Category", "Prompts", "Baseline", "Candidate", "Uplift", "95% interval"),
                    (
                        (
                            name + (" (too few to judge)" if c.too_small else ""),
                            str(c.prompts),
                            f"{c.baseline:.3f}",
                            f"{c.candidate:.3f}",
                            f"{c.uplift:+.3f}",
                            f"{c.uplift_ci[0]:+.3f} to {c.uplift_ci[1]:+.3f}",
                        )
                        for name, c in stats.categories.items()
                    ),
                ),
                "",
                "## Biggest losses",
                "",
                *movers(losses),
                "",
                "## Biggest wins",
                "",
                *movers(wins),
            ]
        )
        + "\n"
    )


def reliability(run: ScoredRun, ks: Sequence[int]) -> dict[str, dict[int, float]]:
    """pass^k per category plus ``overall``: the chance that k tries all pass.

    An assistant that is right four times out of five looks fine on average and
    still fails most users who rely on it five times in a row.
    """
    if problems := run.problems():
        # Failed requests are not random, so estimating around them is misleading.
        raise DataError(f"{run.path} is incomplete ({', '.join(problems)}); finish the run first")
    samples = run.manifest.samples
    if bad := [k for k in ks if not 1 <= k <= samples]:
        raise DataError(
            f"k={bad[0]} needs between 1 and {samples} samples per prompt; "
            "evaluate with more --samples for a larger k"
        )
    table: dict[str, dict[int, float]] = {}
    groups = {"overall": list(run.scored), **_by_category(run, run.scored)}
    for name, ids in groups.items():
        counts = [(sum(r.passed for r in run.scored[i]), len(run.scored[i])) for i in ids]
        table[name] = {k: fmean(pass_hat_k(c, n, k) for c, n in counts) for k in ks}
    return table


def _by_category(run: ScoredRun, ids: Iterable[str]) -> dict[str, list[str]]:
    category = run.categories()
    groups: dict[str, list[str]] = defaultdict(list)
    for id_ in ids:
        groups[category[id_]].append(id_)
    return dict(sorted(groups.items()))


def _caveats(runs: Sequence[tuple[str, ScoredRun]], prompts: int) -> list[str]:
    notes = [
        f"{role} is INCOMPLETE: {', '.join(problems)}"
        for role, run in runs
        if (problems := run.problems())
    ]
    notes += [
        f"{role}: {share:.0%} of answers were cut off, which lowers scores for reasons "
        "other than quality"
        for role, run in runs
        if (share := run.truncated_share()) > TRUNCATION_WARNING
    ]
    if prompts < MIN_PROMPTS:
        notes.append(f"Only {prompts} prompt(s); intervals are narrower than they should be")
    return [f"- **Note:** {note}" for note in notes]


def _problem(rows: Sequence[ScoreRow]) -> str:
    """The most frequent failing check, else what the judge said about the worst sample."""
    if sum(row.truncated for row in rows) * 2 > len(rows):
        return "cut off by the token limit"
    failed = Counter(
        str(check.get("check"))
        for row in rows
        for check in row.detail.get("checks", ())
        if not check.get("passed")
    )
    if failed:
        label, count = failed.most_common(1)[0]
        return f"{label} ({count} of {len(rows)})"
    worst = min(rows, key=lambda row: math.inf if row.score is None else row.score)
    if worst.detail.get("empty"):
        return "empty answer"
    if not worst.passed or (worst.score or 0) < 1:
        return str((worst.detail.get("judge") or {}).get("reason", ""))
    return ""


def _interval(values: Iterable[float]) -> str:
    low, high = bootstrap_ci(list(values))
    return f"{low:.3f} to {high:.3f}"


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    def line(cells: Sequence[str]) -> str:
        return "| " + " | ".join(_cell(c) for c in cells) + " |"

    return [line(header), "|" + " --- |" * len(header), *(line(r) for r in rows)]


def _cell(text: str) -> str:
    """Judge reasons quote model output, so nothing in them may act as markup."""
    text = " ".join(text.split())
    if len(text) > _MAX_CELL:
        text = text[: _MAX_CELL - 3] + "..."
    return re.sub(r"([\\`*\[\]<>|!])", r"\\\1", text)
