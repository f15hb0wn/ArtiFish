"""Really train, resume, merge and generate with a tiny model on the CPU."""

from __future__ import annotations

import json
import math

import pytest
from typer.testing import CliRunner

from artifish.cli import app
from artifish.errors import ConfigError, DataError
from artifish.fsio import write_jsonl
from artifish.train import masking, trainer
from artifish.train.datasource import load_dataset
from artifish.train.masking import IGNORE_INDEX, encode_examples
from artifish.train.merge import merge_adapter
from artifish.train.preflight import inspect_recipe
from artifish.train.recipe import Recipe
from fakes.tiny_model import (
    CHATML,
    IM_END,
    PRIMES_THINKING,
    REWRITES_HISTORY,
    build_tiny_model,
    build_tokenizer,
)

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

pytestmark = pytest.mark.integration

ANSWER = '{"action": "blocked"}'


def example(index: int, answer: str = ANSWER) -> dict:
    return {
        "messages": [
            {"role": "system", "content": "You are a careful cybersecurity assistant."},
            {"role": "user", "content": f"Read line {index}: sshd Failed password é 🐟"},
            {"role": "assistant", "content": answer},
        ],
        "meta": {"family": "syslog"},
    }


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return build_tiny_model(tmp_path_factory.mktemp("model") / "tiny")


@pytest.fixture
def make_recipe(tiny, tmp_path):
    write_jsonl(tmp_path / "train.jsonl", [example(i) for i in range(16)])
    write_jsonl(tmp_path / "eval.jsonl", [example(i) for i in range(100, 104)])

    def make(**changes) -> Recipe:
        training = {
            "epochs": 2,
            "learning_rate": 5e-3,
            "batch_size": 2,
            "grad_accum": 2,
            "max_length": 256,
            **changes.pop("training", {}),
        }
        values = {
            "base_model": str(tiny),
            "dataset": str(tmp_path / "train.jsonl"),
            "eval_dataset": str(tmp_path / "eval.jsonl"),
            "output_dir": tmp_path / "out",
            "lora": {"rank": 4, "alpha": 8},
            "training": training,
            **changes,
        }
        return Recipe.model_validate(values)

    return make


# --- labels ---------------------------------------------------------------


def runs_of_labels(row, tokenizer) -> list[str]:
    """Decode each unbroken stretch of labelled tokens."""
    out, current = [], []
    for token, label in zip(row.input_ids, row.labels, strict=True):
        if label == IGNORE_INDEX:
            if current:
                out.append(tokenizer.decode(current))
            current = []
        else:
            assert label == token
            current.append(token)
    return out + ([tokenizer.decode(current)] if current else [])


def test_only_answers_and_their_stop_token_are_labelled():
    tokenizer = build_tokenizer()
    conversation = [
        *example(1)["messages"],
        {"role": "user", "content": ANSWER},
        {"role": "assistant", "content": "naïve 🐟 answer"},
    ]
    encoded = encode_examples(
        [{"messages": conversation}], tokenizer, max_length=512, train_on="assistant"
    )
    [row] = encoded.rows
    assert runs_of_labels(row, tokenizer) == [ANSWER + IM_END, "naïve 🐟 answer" + IM_END]
    # The ids are exactly what the template gives a server for this conversation.
    assert row.input_ids == tokenizer.apply_chat_template(conversation)["input_ids"]


def test_rewritten_history_becomes_one_faithful_row_per_answer():
    tokenizer = build_tokenizer(REWRITES_HISTORY)
    messages = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "<think>r1</think>a1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
    ]
    encoded = encode_examples(
        [{"messages": messages}], tokenizer, max_length=512, train_on="assistant"
    )
    assert encoded.split == 1
    assert encoded.skips_reasoning == 1
    assert [runs_of_labels(r, tokenizer) for r in encoded.rows] == [
        [f"<think>\nr1\n</think>\n\na1{IM_END}"],
        [f"<think>\n\n</think>\n\na2{IM_END}"],
    ]
    for row, turn in zip(encoded.rows, (1, 3), strict=True):
        served = tokenizer.apply_chat_template(messages[:turn], add_generation_prompt=True)
        prompt = served["input_ids"]
        assert row.input_ids[: len(prompt)] == prompt
        assert row.labels[len(prompt)] != IGNORE_INDEX
        assert set(row.labels[: len(prompt)]) == {IGNORE_INDEX}


def test_primed_reasoning_continues_the_served_prompt():
    tokenizer = build_tokenizer(PRIMES_THINKING)
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "<think>r</think>a"},
    ]
    encoded = encode_examples(
        [{"messages": messages}], tokenizer, max_length=512, train_on="assistant"
    )
    [row] = encoded.rows
    prompt = tokenizer.apply_chat_template(messages[:1], add_generation_prompt=True)["input_ids"]
    assert row.input_ids[: len(prompt)] == prompt
    assert runs_of_labels(row, tokenizer) == [f"r\n</think>\n\na{IM_END}"]


def test_reasoning_goes_where_the_template_wants_it():
    separate = CHATML.replace(
        "{{ m.content or '' }}",
        "{% if m.role == 'assistant' %}[{{ m.reasoning_content }}]{% endif %}{{ m.content }}",
    )
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "<think>r</think>a"},
    ]
    tokenizer = build_tokenizer(separate)
    encoded = encode_examples(
        [{"messages": messages}], tokenizer, max_length=512, train_on="assistant"
    )
    assert runs_of_labels(encoded.rows[0], tokenizer) == [f"[r]a{IM_END}"]
    assert encoded.loses_reasoning == 0

    # A template that throws reasoning away without saying so is reported.
    drops = CHATML.replace("m.content or ''", "m.content.split('</think>')[-1]")
    encoded = encode_examples(
        [{"messages": messages}], build_tokenizer(drops), max_length=512, train_on="assistant"
    )
    assert encoded.loses_reasoning == 1


def test_tool_arguments_reach_the_template_as_objects():
    tokenizer = build_tokenizer()
    call = {"type": "function", "function": {"name": "f", "arguments": '{"ip": "10.0.0.5"}'}}
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "content": "ok"},
        {"role": "assistant", "content": "done"},
    ]
    [row] = encode_examples(
        [{"messages": messages}], tokenizer, max_length=512, train_on="assistant"
    ).rows
    first, second = runs_of_labels(row, tokenizer)
    assert '"arguments": {"ip": "10.0.0.5"}' in first
    assert second == f"done{IM_END}"


def test_cutting_only_unlearned_text_is_not_reported():
    tokenizer = build_tokenizer()
    size = encode_examples([example(1)], tokenizer, max_length=512, train_on="assistant").longest
    # The template ends with a newline after the stop token.
    fits = encode_examples([example(1)], tokenizer, max_length=size - 1, train_on="assistant")
    cut = encode_examples([example(1)], tokenizer, max_length=size - 2, train_on="assistant")
    assert (fits.truncated, cut.truncated) == ([], [0])


def test_train_on_all_labels_everything():
    encoded = encode_examples([example(1)], build_tokenizer(), max_length=512, train_on="all")
    assert encoded.rows[0].labels == encoded.rows[0].input_ids


@pytest.mark.parametrize(
    "name", ["qwen2_5", "qwen3", "llama3_1", "gemma3", "phi4", "gptoss", "deepseek_r1_distill"]
)
def test_published_templates(name):
    """What is learned continues exactly the prompt a server would send."""
    from importlib.resources import files

    pytest.importorskip("trl")
    source = files("trl") / "chat_templates" / f"{name}.jinja"
    if not source.is_file():
        pytest.skip(f"this trl version does not ship {name}")
    tokenizer = build_tokenizer(source.read_text(encoding="utf-8"))
    messages = [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "second question"},
        {"role": "assistant", "content": "second answer"},
    ]
    encoded = encode_examples(
        [{"messages": messages}], tokenizer, max_length=2048, train_on="assistant"
    )
    spoken = [text for row in encoded.rows for text in runs_of_labels(row, tokenizer)]
    assert len(spoken) == 2
    assert "first answer" in spoken[0]
    assert "second answer" in spoken[1]
    assert not any("question" in text for text in spoken)
    prompt = tokenizer.apply_chat_template(messages[:3], tokenize=False, add_generation_prompt=True)
    whole = tokenizer.decode(encoded.rows[-1].input_ids)
    assert whole.startswith(prompt)
    assert whole.removeprefix(prompt).startswith(spoken[1])


def test_a_template_error_names_the_example():
    template = "{% if messages[0].role == 'system' %}{{ raise_exception('no system') }}{% endif %}"
    with pytest.raises(DataError, match=r"example 1:.*no system"):
        encode_examples(
            [example(1)], build_tokenizer(template), max_length=64, train_on="assistant"
        )


def test_missing_chat_template_is_refused():
    with pytest.raises(ConfigError, match="no chat template"):
        encode_examples([example(1)], build_tokenizer(None), max_length=64, train_on="assistant")


# --- preflight with a tokenizer -------------------------------------------


def test_preflight_counts_exactly(make_recipe, tmp_path):
    report = inspect_recipe(make_recipe())
    assert report.errors == []
    assert not any("estimate" in w for w in report.warnings)
    assert (report.stats["steps_per_epoch"], report.stats["steps_total"]) == (4, 8)

    rows = [example(0), example(1, "word " * 400), example(2)]
    rows[2]["messages"][1]["content"] = "word " * 400
    write_jsonl(tmp_path / "train.jsonl", rows)
    report = inspect_recipe(make_recipe())
    assert any("example 2 has assistant text beyond" in w for w in report.warnings)
    assert any("example 3 has no assistant text" in e for e in report.errors)


# --- training -------------------------------------------------------------


def adapter_weights(directory) -> dict:
    from safetensors.torch import load_file

    return load_file(directory / "adapter_model.safetensors")


def test_train_reload_merge_and_generate(make_recipe, tiny, tmp_path):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    recipe = make_recipe()
    manifest = trainer.run(recipe)

    assert manifest == json.loads(recipe.manifest_path.read_text())
    assert manifest["status"] == "completed"
    assert manifest["finished_at"]
    assert manifest["recipe_sha256"] == recipe.sha256()
    assert manifest["dataset"]["examples"] == 16
    metrics = manifest["metrics"]
    assert metrics["steps"] == inspect_recipe(make_recipe()).stats["steps_total"]
    assert math.isfinite(metrics["train_loss"])
    assert math.isfinite(metrics["eval_loss"])

    # B starts at zero, so any non-zero value was learned.
    weights = adapter_weights(recipe.adapter_dir)
    learned = {name for name, value in weights.items() if "lora_B" in name and value.any()}
    for projection in recipe.lora.target_modules:
        assert sum(projection in name for name in learned) == 2, projection
    assert not list(recipe.output_dir.rglob("model.safetensors")), "no merged weights by default"

    tokenizer = AutoTokenizer.from_pretrained(recipe.adapter_dir)
    assert tokenizer.chat_template == CHATML
    ids = torch.tensor(
        [
            masking.encode_examples([example(3)], tokenizer, max_length=256, train_on="all")
            .rows[0]
            .input_ids
        ]
    )
    base = AutoModelForCausalLM.from_pretrained(tiny)
    with torch.no_grad():
        plain = base(ids).logits
        adapted = PeftModel.from_pretrained(base, str(recipe.adapter_dir)).eval()(ids).logits
        merged_dir = merge_adapter(recipe.output_dir, tmp_path / "merged")
        merged = AutoModelForCausalLM.from_pretrained(merged_dir)
        assert not torch.allclose(plain, adapted, atol=1e-3)
        assert torch.allclose(merged(ids).logits, adapted, atol=1e-3)
        out = merged.generate(ids, max_new_tokens=4, do_sample=False)
    assert out.shape[1] > ids.shape[1]
    assert AutoTokenizer.from_pretrained(merged_dir).chat_template == CHATML
    (tmp_path / "new").touch()
    for file in (*recipe.adapter_dir.iterdir(), *merged_dir.iterdir()):
        assert file.stat().st_mode == (tmp_path / "new").stat().st_mode, file

    with pytest.raises(ConfigError, match="not an empty directory"):
        merge_adapter(recipe.output_dir, merged_dir)
    with pytest.raises(ConfigError, match="already exists"):
        trainer.run(recipe)


def test_the_model_learns_the_answer_and_when_to_stop(make_recipe, tiny):
    """The labels are only right if training on them produces the trained behaviour."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    recipe = make_recipe(
        eval_dataset=None,
        lora={"rank": 32, "alpha": 64},
        training={"epochs": 40, "learning_rate": 1e-2, "grad_accum": 1, "batch_size": 8},
    )
    trainer.run(recipe)
    tokenizer = AutoTokenizer.from_pretrained(recipe.adapter_dir)
    model = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(tiny), str(recipe.adapter_dir)
    )
    prompt = tokenizer.apply_chat_template(
        example(3)["messages"][:2], add_generation_prompt=True, return_tensors="pt"
    )
    out = model.generate(**prompt, max_new_tokens=60, do_sample=False)
    said = tokenizer.decode(out[0, prompt["input_ids"].shape[1] :])
    assert said == ANSWER + IM_END


def test_checkpointing_and_packing_train(make_recipe):
    manifest = trainer.run(
        make_recipe(training={"packing": True, "gradient_checkpointing": True, "epochs": 1})
    )
    assert manifest["metrics"]["rows"] == 16
    assert manifest["metrics"]["steps"] < 4, "packed rows need fewer steps"
    assert math.isfinite(manifest["metrics"]["train_loss"])


def test_packed_rows_do_not_see_each_other(make_recipe):
    # As loaded for training: rows would leak into each other with the cache on.
    model = trainer._load_peft(make_recipe(), None).eval()
    rows = encode_examples(
        [example(1), example(2, "other")], build_tokenizer(), max_length=256, train_on="assistant"
    ).rows
    with torch.no_grad():
        packed = model(**trainer.collate_packed(rows)).logits[0]
        alone = [model(torch.tensor([row.input_ids])).logits[0] for row in rows]
        padded = model(**trainer.collate_padded(rows, 0)).logits
    assert torch.allclose(packed, torch.cat(alone), atol=1e-4)
    for number, logits in enumerate(alone):
        assert torch.allclose(padded[number, : len(logits)], logits, atol=1e-4)


def test_interrupted_run_is_recorded_and_resumes_to_the_same_result(
    make_recipe, tmp_path, monkeypatch
):
    straight = make_recipe(output_dir=tmp_path / "straight")
    trainer.run(straight)

    recipe = make_recipe()
    with monkeypatch.context() as patch:
        progress = trainer._progress_callback()

        class Interrupt(type(progress)):
            def on_step_end(self, args, state, control, **_):
                if state.global_step == 5:
                    raise KeyboardInterrupt

        patch.setattr(trainer, "_progress_callback", Interrupt)
        with pytest.raises(KeyboardInterrupt):
            trainer.run(recipe)
    manifest = json.loads(recipe.manifest_path.read_text())
    assert (manifest["status"], manifest["error"]) == ("failed", "KeyboardInterrupt")
    assert not recipe.adapter_dir.exists()

    with pytest.raises(ConfigError, match="--resume"):
        trainer.run(recipe)
    with pytest.raises(ConfigError, match="lora changed"):
        trainer.run(make_recipe(lora={"rank": 8, "alpha": 8}), resume=True)

    manifest = trainer.run(recipe, resume=True)
    assert manifest["status"] == "completed"
    assert "error" not in manifest
    assert manifest["metrics"]["steps"] == 8
    expected = adapter_weights(straight.adapter_dir)
    for name, value in adapter_weights(recipe.adapter_dir).items():
        assert torch.allclose(value, expected[name], atol=1e-5), name


def test_nothing_to_resume(make_recipe):
    with pytest.raises(ConfigError, match="nothing to resume"):
        trainer.run(make_recipe(), resume=True)


def test_untrainable_rows_stop_the_run(make_recipe, tmp_path):
    rows = [example(0), example(1)]
    rows[1]["messages"][1]["content"] = "word " * 400
    write_jsonl(tmp_path / "train.jsonl", rows)
    recipe = make_recipe()
    with pytest.raises(DataError, match=r"max_length 256 \(first: 2\)"):
        trainer.run(recipe)
    assert json.loads(recipe.manifest_path.read_text())["status"] == "failed"


def test_a_diverging_loss_stops_the_run(make_recipe):
    recipe = make_recipe(training={"learning_rate": 1e30, "warmup": 0, "epochs": 20})
    with pytest.raises(Exception, match="learning_rate"):
        trainer.run(recipe)
    assert not recipe.adapter_dir.exists()


def test_unknown_target_module_lists_the_real_ones(make_recipe):
    with pytest.raises(ConfigError, match=r"no module named fc1.*q_proj"):
        trainer.run(make_recipe(lora={"target_modules": ["q_proj", "fc1"]}))


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the message without a GPU")
def test_four_bit_without_a_gpu(make_recipe, monkeypatch):
    monkeypatch.setattr(trainer, "import_backend", lambda _recipe: None)
    with pytest.raises(ConfigError, match="CUDA GPU"):
        trainer.run(make_recipe(quantization="4bit"))


def test_quantized_base_is_not_merged(make_recipe, tiny, tmp_path):
    recipe = make_recipe(eval_dataset=None, training={"epochs": 0.25})
    planned = inspect_recipe(recipe).stats["steps_total"]
    assert trainer.run(recipe)["metrics"]["steps"] == planned == 1
    quantized = tmp_path / "quantized"
    quantized.mkdir()
    config = json.loads((tiny / "config.json").read_text())
    config["quantization_config"] = {"quant_method": "bitsandbytes", "load_in_4bit": True}
    (quantized / "config.json").write_text(json.dumps(config))
    with pytest.raises(ConfigError, match="is quantized"):
        merge_adapter(recipe.adapter_dir, tmp_path / "m", base=str(quantized))
    with pytest.raises(ConfigError, match=r"adapter_config\.json"):
        merge_adapter(tmp_path, tmp_path / "m")


def test_adapter_for_another_architecture_is_not_merged(make_recipe, tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    recipe = make_recipe(eval_dataset=None, training={"epochs": 0.25})
    trainer.run(recipe)
    other = LlamaConfig(
        vocab_size=400,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    LlamaForCausalLM(other).save_pretrained(tmp_path / "other")
    with pytest.raises(ConfigError, match="does not fit"):
        merge_adapter(recipe.adapter_dir, tmp_path / "m", base=str(tmp_path / "other"))
    assert not (tmp_path / "m").exists()


def test_run_command_keeps_stdout_machine_readable(make_recipe, tmp_path):
    import yaml

    file = tmp_path / "recipe.yaml"
    file.write_text(yaml.safe_dump(make_recipe(training={"epochs": 1}).resolved()))
    result = CliRunner().invoke(app, ["train", "run", str(file), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["status"] == "completed"


# --- hub datasets ---------------------------------------------------------


@pytest.mark.parametrize(
    "rows",
    [
        [{"instruction": "do", "input_text": "x", "output_text": "y"}],
        [
            {
                "messages": [
                    {"role": "user", "content": "do\n\nx"},
                    {"role": "assistant", "content": "y"},
                ]
            }
        ],
    ],
)
def test_hub_dataset_columns_are_converted(monkeypatch, rows):
    datasets = pytest.importorskip("datasets")
    asked = {}

    def fake(name, **kwargs):
        asked.update(name=name, **kwargs)
        return datasets.Dataset.from_list(rows)

    monkeypatch.setattr(datasets, "load_dataset", fake)
    loaded = load_dataset("hub:org/data@v1", token="t")
    assert asked == {"name": "org/data", "split": "train", "revision": "v1", "token": "t"}
    contents = [m["content"] for m in loaded.examples[0]["messages"]]
    assert contents == ["do\n\nx", "y"]
    assert len(loaded.sha256) == 64


def tool_row(name: str, argument: str) -> dict:
    parameters = {"type": "object", "properties": {argument: {"type": "string"}}}
    call = {"type": "function", "function": {"name": name, "arguments": {argument: "x"}}}
    return {
        "tools": [{"type": "function", "function": {"name": name, "parameters": parameters}}],
        "messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
        ],
    }


@pytest.mark.parametrize("as_text", [False, True])
def test_hub_dataset_keeps_tool_definitions(monkeypatch, as_text):
    datasets = pytest.importorskip("datasets")
    rows = [tool_row("block_ip", "ip"), tool_row("lock_user", "user")]
    stored = [{**r, "tools": json.dumps(r["tools"])} for r in rows] if as_text else rows
    table = datasets.Dataset.from_list(stored)
    monkeypatch.setattr(datasets, "load_dataset", lambda *_a, **_k: table)
    examples = load_dataset("hub:org/data").examples
    assert [{k: e[k] for k in ("tools", "messages")} for e in examples] == rows


def test_hub_dataset_with_unreadable_tools(monkeypatch):
    datasets = pytest.importorskip("datasets")
    table = datasets.Dataset.from_list([{**tool_row("f", "x"), "tools": "f(x)"}])
    monkeypatch.setattr(datasets, "load_dataset", lambda *_a, **_k: table)
    with pytest.raises(DataError, match="row 1: 'tools' must be"):
        load_dataset("hub:org/data")


def test_unreachable_hub_is_a_readable_error(monkeypatch):
    import importlib

    datasets = pytest.importorskip("datasets")
    # Whichever HTTP library this version of the hub client is built on.
    base = importlib.import_module("huggingface_hub.errors").HfHubHTTPError.__bases__[0]
    library = importlib.import_module(base.__module__.partition(".")[0])

    def fail(*_args, **_kwargs):
        raise library.ConnectError("offline")

    monkeypatch.setattr(datasets, "load_dataset", fail)
    with pytest.raises(DataError, match="offline"):
        load_dataset("hub:org/data")


def test_hub_dataset_with_other_columns(monkeypatch):
    datasets = pytest.importorskip("datasets")
    table = datasets.Dataset.from_list([{"text": "x"}])
    monkeypatch.setattr(datasets, "load_dataset", lambda *_a, **_k: table)
    with pytest.raises(DataError, match="found text"):
        load_dataset("hub:org/data")
