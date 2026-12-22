"""Preflight and the commands around it, as on a machine without a GPU stack."""

from __future__ import annotations

import json
from collections import namedtuple
from pathlib import Path

import pytest
from typer.testing import CliRunner

from artifish.cli import app
from artifish.errors import ConfigError
from artifish.fsio import write_json, write_jsonl
from artifish.train import preflight
from artifish.train.preflight import inspect_recipe, training_steps
from artifish.train.recipe import load_recipe


@pytest.fixture(autouse=True)
def _light_install(monkeypatch):
    monkeypatch.setattr(preflight, "_missing", lambda _module: True)


def example(question: str, answer: str = "yes") -> dict:
    return {
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
        "meta": {"family": "t"},
    }


@pytest.fixture
def recipe(tmp_path):
    write_jsonl(tmp_path / "train.jsonl", [example(f"question {i}") for i in range(100)])
    write_jsonl(tmp_path / "eval.jsonl", [example("something else")])
    file = tmp_path / "recipe.yaml"
    file.write_text(
        f"base_model: org/m\ndataset: {tmp_path}/train.jsonl\n"
        f"eval_dataset: {tmp_path}/eval.jsonl\noutput_dir: {tmp_path}/out\n"
    )

    def load(*overrides: str):
        return load_recipe(file, overrides)

    load.file = file
    return load


def test_a_sound_recipe_passes_and_says_what_it_estimated(recipe):
    report = inspect_recipe(recipe())
    assert report.errors == []
    assert [w for w in report.warnings if "estimates" not in w and "GiB" not in w] == []
    assert any("estimates" in w for w in report.warnings)
    assert report.stats["steps_per_epoch"] == 13  # 100 rows, batches of 2, 4 accumulated
    assert report.stats["steps_total"] == 39


def test_steps_with_a_fraction_of_an_epoch(recipe):
    assert training_steps(recipe("training.epochs=0.5"), rows=100) == (13, 7)
    assert training_steps(recipe("training.epochs=1"), rows=1) == (1, 1)


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ("lora.target_modules=[q_proj, v_proj]", "leaves out k_proj"),
        ("lora.rank=128", "forgets more"),
        ("training.learning_rate=1e-5", "ten times more"),
        ("training.learning_rate=1e-2", "high even for LoRA"),
        ("training.packing=true", "memory peak"),
        ("training.train_on=all", "user and system"),
        ("eval_dataset=null", "overfitting"),
        ("quantization=4bit", "bitsandbytes"),
        ("training.batch_size=64", "optimizer steps"),
    ],
)
def test_warnings(recipe, override, expected):
    assert any(expected in w for w in inspect_recipe(recipe(override)).warnings)


def test_four_bit_explains_gpu_pinning(recipe):
    assert any("pinned to one GPU" in n for n in inspect_recipe(recipe("quantization=4bit")).notes)


def test_overlap_ignores_case_spacing_and_answers(recipe, tmp_path):
    rows = [example("Question  7", "other answer"), example("new")]
    write_jsonl(tmp_path / "eval.jsonl", rows)
    report = inspect_recipe(recipe())
    assert report.stats["eval_overlap"] == 1
    assert any("1 of 2 eval examples" in w for w in report.warnings)


def test_all_dataset_problems_are_reported_together(recipe, tmp_path):
    (tmp_path / "train.jsonl").write_text('{"messages": []}\n')
    report = inspect_recipe(recipe(f"eval_dataset={tmp_path}/gone.jsonl"))
    assert len(report.errors) == 2
    assert report.errors[0].startswith("dataset:")
    assert "gone.jsonl" in report.errors[1]


def test_long_examples_are_estimated(recipe, tmp_path):
    rows = [example("q"), example("q " * 300), example("q", "a" * 600)]
    write_jsonl(tmp_path / "train.jsonl", rows)
    warnings = inspect_recipe(recipe("training.max_length=100")).warnings
    assert any("example 2 has a prompt longer" in w and "estimate" in w for w in warnings)
    assert any("example 3 has text beyond" in w and "estimate" in w for w in warnings)


def test_finished_and_unfinished_output_directories(recipe):
    loaded = recipe()
    write_json(loaded.manifest_path, {"status": "failed"})
    assert inspect_recipe(loaded).errors == []
    (loaded.checkpoint_dir / "checkpoint-5").mkdir(parents=True)
    assert any("--resume" in e for e in inspect_recipe(loaded).errors)
    assert inspect_recipe(loaded, resume=True).errors == []
    write_json(loaded.manifest_path, {"status": "completed"})
    assert any("completed run" in e for e in inspect_recipe(loaded, resume=True).errors)


def test_full_disk(recipe, monkeypatch):
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(preflight.shutil, "disk_usage", lambda _p: usage(1, 1, 1000))
    assert any("free at" in e for e in inspect_recipe(recipe()).errors)


def test_check_command_exit_codes_and_json(recipe):
    runner = CliRunner()
    ok = runner.invoke(app, ["train", "check", str(recipe.file), "--json"])
    assert ok.exit_code == 0, ok.output
    assert json.loads(ok.stdout)["ok"] is True
    bad = runner.invoke(
        app, ["train", "check", str(recipe.file), "--set", "dataset=gone.jsonl", "--json"]
    )
    assert bad.exit_code == ConfigError.exit_code
    assert json.loads(bad.stdout)["errors"]


def test_run_command_stops_before_training(recipe, monkeypatch):
    from artifish.train import trainer

    monkeypatch.setattr(trainer, "import_backend", lambda _recipe: None)
    monkeypatch.setattr(trainer, "run", lambda *_a, **_k: pytest.fail("training started"))
    args = ["train", "run", str(recipe.file), "--set", "dataset=gone.jsonl"]
    result = CliRunner().invoke(app, args)
    assert isinstance(result.exception, ConfigError)
    assert "gone.jsonl" in result.stderr
    assert not Path(recipe().output_dir).exists()
