"""Recipes: strictness, inheritance, overrides and the shipped files."""

from __future__ import annotations

from pathlib import Path

import pytest

from artifish.errors import ConfigError
from artifish.train.recipe import ALL_PROJECTIONS, load_recipe

SHIPPED = sorted((Path(__file__).parents[2] / "recipes").glob("*.yaml"))
MINIMAL = "base_model: org/m\ndataset: d.jsonl\noutput_dir: out\n"


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_defaults_follow_the_lora_guidance(tmp_path):
    recipe = load_recipe(write(tmp_path / "r.yaml", MINIMAL))
    assert set(recipe.lora.target_modules) == set(ALL_PROJECTIONS)
    assert 16 <= recipe.lora.rank <= 32
    assert recipe.training.learning_rate == pytest.approx(1.5e-4)
    assert recipe.training.scheduler == "cosine"
    assert recipe.training.packing is False
    assert recipe.training.train_on == "assistant"
    assert recipe.adapter_dir == Path("out/adapter")


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("learning_rate: 1e-4\n", "learning_rate"),
        ("training: {epoch: 3}\n", r"training\.epoch"),
        ("training: {epochs: 0}\n", r"training\.epochs"),
        ("lora: {target_modules: []}\n", r"lora\.target_modules"),
        ("quantization: 8bit\n", "quantization"),
        ("backend: unsloth\ntraining: {packing: true}\n", "packing"),
    ],
)
def test_mistakes_are_named(tmp_path, extra, message):
    with pytest.raises(ConfigError, match=message):
        load_recipe(write(tmp_path / "r.yaml", MINIMAL + extra))


def test_extends_merges_nested_keys_relative_to_the_file(tmp_path):
    write(tmp_path / "base/b.yaml", MINIMAL + "training: {epochs: 5, batch_size: 7}\n")
    child = write(tmp_path / "c.yaml", "extends: base/b.yaml\ntraining: {epochs: 1}\n")
    recipe = load_recipe(child)
    assert (recipe.training.epochs, recipe.training.batch_size) == (1, 7)


def test_extends_cycle_and_missing_parent(tmp_path):
    write(tmp_path / "a.yaml", "extends: b.yaml\n")
    write(tmp_path / "b.yaml", "extends: a.yaml\n")
    with pytest.raises(ConfigError, match="cycle"):
        load_recipe(tmp_path / "a.yaml")
    write(tmp_path / "c.yaml", "extends: gone.yaml\n")
    with pytest.raises(ConfigError, match=r"gone\.yaml.*extended by"):
        load_recipe(tmp_path / "c.yaml")


@pytest.mark.parametrize("text", ["a: [\n", "- a\n", "", "extends: 5\n"])
def test_unreadable_recipes(tmp_path, text):
    with pytest.raises(ConfigError):
        load_recipe(write(tmp_path / "r.yaml", text))


def test_overrides(tmp_path):
    file = write(tmp_path / "r.yaml", MINIMAL)
    recipe = load_recipe(file, ["training.learning_rate=2e-4", "lora.rank=8", "dataset=x=y.jsonl"])
    assert recipe.training.learning_rate == pytest.approx(2e-4)
    assert recipe.lora.rank == 8
    assert recipe.dataset == "x=y.jsonl"
    for bad in ("nope", "=1", "lora.=1"):
        with pytest.raises(ConfigError, match="key=value"):
            load_recipe(file, [bad])
    with pytest.raises(ConfigError, match=r"lora\.rnk"):
        load_recipe(file, ["lora.rnk=8"])


def test_hash_tracks_meaning_not_formatting(tmp_path):
    a = load_recipe(write(tmp_path / "a.yaml", MINIMAL))
    b = load_recipe(write(tmp_path / "b.yaml", "# note\n" + MINIMAL + "training: {epochs: 3}\n"))
    c = load_recipe(write(tmp_path / "c.yaml", MINIMAL + "training: {epochs: 4}\n"))
    assert a.sha256() == b.sha256() != c.sha256()


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: p.stem)
def test_shipped_recipes_load(path):
    recipe = load_recipe(path)
    assert recipe.base_model == "Qwen/Qwen3-1.7B"
    assert set(recipe.lora.target_modules) == set(ALL_PROJECTIONS)


def test_shipped_recipes_exist():
    assert {p.stem for p in SHIPPED} >= {"small-qlora", "standard-lora", "smoke-cpu"}
