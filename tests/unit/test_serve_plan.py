"""Serve plans, KV cache estimates and deployment files."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from artifish.cli import app
from artifish.errors import ArtifishError, ConfigError
from artifish.serve import deploy, kv
from artifish.serve.adapter_files import read_adapter, same_base_model
from artifish.serve.plan import ServePlan, load_plan, smallest_rank

BASE = "org/base"
EXAMPLE = Path(__file__).parents[2] / "examples" / "deploy" / "serve.yaml"


@pytest.fixture(autouse=True)
def _no_ambient_state(monkeypatch, tmp_path):
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))


def make_adapter(folder: Path, *, base: str | None = BASE, **config) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    values = {"peft_type": "LORA", "r": 16, "base_model_name_or_path": base, **config}
    (folder / "adapter_config.json").write_text(json.dumps(values))
    (folder / "adapter_model.safetensors").write_bytes(b"weights")
    return folder


def plan(**values) -> ServePlan:
    return load_plan(None, values, model=BASE)


def cli(*args: str, env: dict[str, str] | None = None):
    return CliRunner().invoke(app, ["serve", *args], env=env)


# --- argv -------------------------------------------------------------------


def test_minimal_plan_is_private_and_caches_prefixes():
    assert plan().argv() == [
        *("vllm", "serve", BASE, "--host", "127.0.0.1", "--port", "8000"),
        *("--served-model-name", BASE, "--enable-prefix-caching"),
    ]


def test_full_plan_golden_argv(tmp_path):
    adapter = make_adapter(tmp_path / "a", r=24)
    full = plan(
        served_model_name="base",
        port=9000,
        max_model_len=8192,
        gpu_memory_utilization=0.85,
        quantization="fp8",
        tensor_parallel_size=2,
        prefix_caching=False,
        lora_modules={"soc": adapter},
        reasoning_parser="qwen3",
        tool_call_parser="hermes",
        extra_args=["--seed", "1"],
    )
    assert full.argv() == [
        *("vllm", "serve", BASE, "--host", "127.0.0.1", "--port", "9000"),
        *("--served-model-name", "base", "--max-model-len", "8192"),
        *("--gpu-memory-utilization", "0.85", "--quantization", "fp8"),
        *("--tensor-parallel-size", "2", "--no-enable-prefix-caching"),
        *("--reasoning-parser", "qwen3"),
        *("--enable-auto-tool-choice", "--tool-call-parser", "hermes"),
        *("--enable-lora", "--max-loras", "2", "--max-lora-rank", "32"),
        *("--lora-modules", f"soc={adapter}", "--seed", "1"),
    ]
    assert full.env() == {}


def test_tool_flags_are_emitted_together_or_not_at_all():
    flags = {"--enable-auto-tool-choice", "--tool-call-parser"}
    assert flags <= set(plan(tool_call_parser="hermes").argv())
    assert not flags & set(plan().argv())


def test_runtime_lora_enables_lora_and_sets_its_variable():
    runtime = plan(runtime_lora=True)
    assert "--enable-lora" in runtime.argv()
    assert runtime.env() == {"VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True"}
    assert any("exposed" in note for note in runtime.warnings())


def test_a_local_model_is_absolute_and_served_under_a_short_name(tmp_path, monkeypatch):
    (tmp_path / "models" / "tiny").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    local = plan(model="models/tiny")
    assert local.argv()[2] == str(tmp_path / "models" / "tiny")
    assert local.served_name == "tiny"


@pytest.mark.parametrize(
    ("host", "url"),
    [
        ("127.0.0.1", "http://127.0.0.1:8000/v1"),
        ("0.0.0.0", "http://127.0.0.1:8000/v1"),
        ("::", "http://[::1]:8000/v1"),
        ("[::1]", "http://[::1]:8000/v1"),
        ("10.0.0.5", "http://10.0.0.5:8000/v1"),
    ],
)
def test_client_url_is_reachable_locally(host, url):
    assert plan(host=host).client_url == url


# --- refused plans ----------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"max_lora_rank": 24}, "accepts only"),
        ({"model": "--host"}, "hub id"),
        ({"prot": 1}, "prot"),
        ({"quantization": "fp8 --host 0.0.0.0"}, "quantization"),
        ({"extra_args": ["--api-key", "x"]}, "VLLM_API_KEY"),
        ({"extra_args": ["--hf-token", "x"]}, "HF_TOKEN"),
        ({"extra_args": ["--tool_call_parser=x"]}, "controlled by the plan"),
        ({"extra_args": ["--ho=0.0.0.0"]}, "controlled by the plan"),
        ({"extra_args": ["--disable-prefix-caching"]}, "controlled by the plan"),
        ({"extra_args": ["x"]}, "must start with an option"),
    ],
)
def test_invalid_plans_are_refused(values, message):
    with pytest.raises(ConfigError, match=message):
        plan(**values)


def test_unrelated_extra_args_are_allowed():
    extra = ["--seed", "1", "--disable-log-stats", "--quantization-config", "{}"]
    assert plan(extra_args=extra).argv()[-5:] == extra


def test_rank_limit_must_fit_the_adapter(tmp_path):
    adapter = make_adapter(tmp_path / "a", r=8, rank_pattern={"q_proj": 64})
    with pytest.raises(ConfigError, match="raise it to 64"):
        plan(lora_modules={"soc": adapter}, max_lora_rank=32)
    assert plan(lora_modules={"soc": adapter}).lora_rank == 64


def test_smallest_rank_bounds():
    assert [smallest_rank(r) for r in (1, 2, 16, 257, 512)] == [1, 8, 16, 320, 512]
    with pytest.raises(ConfigError, match="exceeds"):
        smallest_rank(513)


def test_adapter_for_another_base_is_an_error_unless_allowed(tmp_path):
    adapter = make_adapter(tmp_path / "a", base="org/other")
    with pytest.raises(ConfigError, match=r"trained on 'org/other'"):
        plan(lora_modules={"soc": adapter})
    allowed = plan(lora_modules={"soc": adapter}, allow_base_mismatch=True)
    assert any("org/other" in note for note in allowed.warnings())


def test_adapter_cannot_take_the_base_name(tmp_path):
    with pytest.raises(ConfigError, match="base model's name"):
        plan(lora_modules={"base": make_adapter(tmp_path / "a")}, served_model_name="base")


def test_public_bind_needs_a_key():
    public = plan(host="0.0.0.0")
    with pytest.raises(ConfigError, match="VLLM_API_KEY"):
        public.require_key(key_present=False)
    public.require_key(key_present=True)
    plan().require_key(key_present=False)


# --- adapter files ----------------------------------------------------------


@pytest.mark.parametrize("name", ["model-00001-of-00002.safetensors", "model.safetensors"])
def test_merged_weights_are_not_an_adapter(tmp_path, name):
    adapter = make_adapter(tmp_path / "a")
    (adapter / name).write_bytes(b"x")
    with pytest.raises(ConfigError, match="full model weights"):
        read_adapter(adapter)


def test_run_directory_hints_at_the_adapter_inside(tmp_path):
    make_adapter(tmp_path / "run" / "adapter")
    with pytest.raises(ConfigError, match=r"did you mean .*run/adapter"):
        read_adapter(tmp_path / "run")


def test_pickle_weights_are_refused(tmp_path):
    adapter = make_adapter(tmp_path / "a")
    (adapter / "adapter_model.safetensors").rename(adapter / "adapter_model.bin")
    with pytest.raises(ConfigError, match="can run code"):
        read_adapter(adapter)


@pytest.mark.parametrize(
    "config",
    [
        {"use_dora": True},
        {"modules_to_save": ["lm_head"]},
        {"bias": "all"},
        {"peft_type": "IA3"},
        {"r": 0},
        {"r": None},
        {"rank_pattern": {"q": "8"}},
    ],
)
def test_adapters_vllm_cannot_serve_are_refused(tmp_path, config):
    with pytest.raises(ConfigError):
        read_adapter(make_adapter(tmp_path / "a", **config))


@pytest.mark.parametrize(
    ("trained", "served", "same"),
    [
        ("org/base", "Org/Base", True),
        ("/models/base", "org/base", True),
        ("org/base", "/srv/base/", True),
        ("/h/models--org--base/snapshots/abc123", "org/base", True),
        ("other/base", "org/base", False),
        ("/models/base-7b", "org/base", False),
        ("/h/models--org--a/snapshots/abc123", "/h/models--org--b/snapshots/abc123", False),
        (r"B:\models\base", "org/base", True),
    ],
)
def test_same_base_model(trained, served, same):
    assert same_base_model(trained, served) is same


# --- KV cache ---------------------------------------------------------------

LLAMA = {
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "hidden_size": 4096,
    "max_position_embeddings": 131072,
    "torch_dtype": "bfloat16",
}


def test_kv_estimate_matches_hand_arithmetic():
    estimate = kv.estimate(LLAMA, 8192)
    # 2 (key, value) x 32 layers x 8 heads x 128 dims x 2 bytes
    assert estimate.bytes_per_token == 131072
    assert estimate.gib_per_request == 1.0
    assert estimate.requests_that_fit(5.0) == 5.0


def test_kv_estimate_reads_nested_text_config_and_explicit_head_dim():
    nested = {"text_config": {**LLAMA, "head_dim": 64}, "dtype": "float32"}
    assert kv.estimate(nested, 1024).bytes_per_token == 65536
    assert kv.estimate(nested).max_model_len == 131072


@pytest.mark.parametrize(
    ("extra", "reason"),
    [
        ({"layer_types": ["full_attention", "sliding_attention"]}, "sliding_attention"),
        ({"layer_types": ["linear_attention", "full_attention"]}, "linear_attention"),
        ({"sliding_window": 4096}, "sliding window"),
        ({"kv_lora_rank": 512}, "latent"),
        ({"mamba_d_state": 16}, "hybrid"),
        ({"ssm_state_size": 128}, "hybrid"),
        ({"hybrid_override_pattern": "M-M*"}, "hybrid"),
        ({"linear_num_key_heads": 16}, "hybrid"),
        ({"layer_group_size": 4}, "hybrid"),
        ({"block_configs": [{"attention": {"no_op": True}}]}, "differ"),
        ({"num_hidden_layers": None}, "lacks"),
    ],
)
def test_kv_estimate_declines_what_it_cannot_model(extra, reason):
    assert reason in (kv.estimate({**LLAMA, **extra}, 8192).unsupported or "")


FALCON = {"num_hidden_layers": 32, "num_attention_heads": 71, "hidden_size": 4544}


@pytest.mark.parametrize(
    ("config", "kv_heads"),
    [
        ({"multi_query": True}, 1),
        ({"multi_query": True, "num_kv_heads": 71}, 1),
        # Saved configs leave out values equal to the default, which is multi-query.
        ({"model_type": "falcon", "num_kv_heads": 71}, 1),
        ({"multi_query": False}, 71),
        ({"multi_query": True, "new_decoder_architecture": True, "num_kv_heads": 8}, 8),
        ({"n_head_kv": 8}, 8),
        ({"num_attention_groups": 4}, 4),
        ({}, 71),
    ],
)
def test_kv_heads_under_other_names(config, kv_heads):
    estimate = kv.estimate({**FALCON, **config}, 1024)
    assert estimate.bytes_per_token == 2 * 32 * kv_heads * 64 * 2


@pytest.mark.parametrize(
    "extra",
    [
        {"sliding_window": 4096, "use_sliding_window": False},
        {"sliding_window": 4096, "layer_types": ["full_attention"] * 32},
        {"sliding_window": 32768},
        {"sliding_window": None},
    ],
)
def test_inactive_sliding_windows_do_not_block_the_estimate(extra):
    assert kv.estimate({**LLAMA, **extra}, 8192).unsupported is None


def cache_model(root: Path, config: dict) -> None:
    repo = root / "models--org--base"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text("abc")
    (repo / "snapshots" / "abc").mkdir(parents=True)
    (repo / "snapshots" / "abc" / "config.json").write_text(json.dumps(config))


def test_large_context_warning_uses_the_cached_config(tmp_path):
    cache_model(tmp_path / "hub", LLAMA)
    [note] = plan().warnings()
    assert "131072-token context" in note
    assert "16.0 GiB" in note
    assert plan(max_model_len=8192).warnings() == []
    assert any("exceeds the 131072" in n for n in plan(max_model_len=200000).warnings())


def test_estimate_command(tmp_path):
    cache_model(tmp_path / "hub", LLAMA)
    result = cli(
        *("estimate", "--model", BASE, "--max-model-len", "8192", "--json"),
        *("--gpu-memory-gib", "24", "--weights-gib", "16"),
    )
    report = json.loads(result.stdout)
    assert report["estimate"] is True
    assert report["kv_gib_per_full_request"] == 1.0
    assert report["full_length_requests"] == 6.0


def test_weights_shipped_twice_are_counted_once(tmp_path):
    (tmp_path / "model-00001-of-00001.safetensors").write_bytes(b"x" * 1024)
    (tmp_path / "consolidated.safetensors").write_bytes(b"x" * 1024)
    assert kv.weights_gib(str(tmp_path)) == 1024 / kv.GIB


def write_safetensors(path: Path, **tensors: tuple[str, int]) -> None:
    """Tensors as ``name=(dtype, bytes)``."""
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for name, (dtype, size) in tensors.items():
        header[name] = {"dtype": dtype, "shape": [], "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(header).encode()
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(offset))


def test_float32_weights_are_counted_as_the_16_bit_vllm_loads(tmp_path):
    file = tmp_path / "model.safetensors"
    write_safetensors(file, a=("F32", 1 << 20), b=("BF16", 1 << 20))
    assert kv.weights_gib(str(tmp_path)) == (file.stat().st_size - (1 << 19)) / kv.GIB


@pytest.mark.parametrize(
    ("extra", "full"),
    [
        (["--dtype", "float32"], True),
        (["--dtype=float"], True),
        (["--seed", "1", "--dt=float32"], True),
        (["--dtype", "float32", "--dtype=bfloat16"], False),
        (["--dtype", "auto"], False),
        (["--seed", "1"], False),
        ([], False),
    ],
)
def test_a_plan_knows_when_it_serves_in_float32(extra, full):
    assert plan(extra_args=extra).full_precision is full


def test_estimate_for_a_plan_that_serves_in_float32(tmp_path):
    """Asked for explicitly, vLLM keeps float32 and widens 16 bit weights to it."""
    (tmp_path / "config.json").write_text(json.dumps(LLAMA))
    size = 1 << 26
    write_safetensors(tmp_path / "model.safetensors", a=("F32", size), b=("BF16", size))
    recipe = tmp_path / "serve.yaml"

    def report(text: str) -> tuple[float, int]:
        recipe.write_text(f"model: {tmp_path}\nmax_model_len: 8192\n{text}")
        values = json.loads(cli("estimate", str(recipe), "--json").stdout)
        return values["weights_gib"], values["kv_bytes_per_token"]

    assert report("") == (round(1.5 * size / kv.GIB, 2), 131072)
    assert report('extra_args: ["--dtype", "float32"]') == (round(3 * size / kv.GIB, 2), 262144)


@pytest.mark.parametrize(
    "content", [b"xy", b"\xff" * 64, b"\2" + bytes(7) + b"[]", b"\2" + bytes(9)]
)
def test_an_unreadable_weight_header_falls_back_to_the_file_size(tmp_path, content):
    (tmp_path / "model.safetensors").write_bytes(content)
    assert kv.weights_gib(str(tmp_path)) == len(content) / kv.GIB


def test_estimate_command_says_when_it_cannot(tmp_path):
    cache_model(tmp_path / "hub", {**LLAMA, "sliding_window": 1024})
    result = cli("estimate", "--model", BASE)
    assert isinstance(result.exception, ConfigError)
    assert "cannot estimate" in str(result.exception)


# --- recipes and commands ---------------------------------------------------


def test_command_line_overrides_the_recipe(tmp_path):
    recipe = tmp_path / "serve.yaml"
    a, b = make_adapter(tmp_path / "a"), make_adapter(tmp_path / "b")
    recipe.write_text(
        f"model: org/base\nport: 9000\nprefix_caching: false\nquantization:\n"
        f"runtime_lora: true\nlora_modules: {{a: {a}}}\n"
    )
    result = cli("plan", str(recipe), "--port", "9001", "--lora", f"b={b}")
    argv = shlex.split(result.stdout)
    assert argv[0] == "VLLM_ALLOW_RUNTIME_LORA_UPDATING=True"
    assert argv[argv.index("--port") + 1] == "9001"
    assert "--no-enable-prefix-caching" in argv, "an omitted option must keep the recipe's value"
    assert argv[-2:] == [f"a={a}", f"b={b}"]


@pytest.mark.parametrize("text", ["- a\n", "a: [\n", "unknown_field: 1\n"])
def test_bad_recipes_are_reported(tmp_path, text):
    recipe = tmp_path / "serve.yaml"
    recipe.write_text(text)
    with pytest.raises(ConfigError):
        load_plan(recipe, {}, model=BASE)


def test_plan_command_never_prints_the_key():
    env = {"VLLM_API_KEY": "sup3rsecretkey"}
    result = cli("plan", "--model", BASE, "--host", "0.0.0.0", env=env)
    assert result.exit_code == 0
    assert "sup3rsecretkey" not in result.output


def test_a_pasted_public_command_fails_without_the_key():
    """The key may live only in settings.yaml, which vLLM never reads."""
    printed = cli(
        *("plan", "--model", BASE, "--host", "0.0.0.0"),
        env={"ARTIFISH_ENDPOINT__API_KEY": "sup3rsecretkey"},
    ).stdout.replace("vllm serve", "env echo serve")

    def paste(env: dict[str, str]):
        return subprocess.run(
            ["sh", "-c", printed], env=env, capture_output=True, text=True, check=False
        )

    path = {"PATH": "/usr/bin:/bin"}
    assert paste(path).returncode != 0
    assert paste({**path, "VLLM_API_KEY": "k"}).stdout.startswith("serve org/base")


def test_plan_command_refuses_a_public_bind_without_a_key():
    result = cli("plan", "--model", BASE, "--host", "0.0.0.0")
    assert isinstance(result.exception, ConfigError)


def test_the_example_recipe_is_valid():
    result = cli("plan", str(EXAMPLE))
    assert result.exit_code == 0, result.output
    assert "--max-lora-rank 32" in result.stdout


# --- run --------------------------------------------------------------------


def test_run_without_vllm_suggests_a_separate_environment(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    result = cli("run", "--model", BASE)
    assert "own virtual environment" in str(result.exception)


def test_run_passes_the_key_by_environment_only(monkeypatch):
    seen = {}
    monkeypatch.setattr(shutil, "which", lambda _: "/x/vllm")
    monkeypatch.setattr(
        os, "execvpe", lambda file, argv, env: seen.update(file=file, argv=argv, env=env)
    )
    result = cli(
        *("run", "--model", BASE, "--host", "0.0.0.0", "--runtime-lora"),
        env={"ARTIFISH_ENDPOINT__API_KEY": "sup3rsecretkey"},
    )
    assert result.exit_code == 0, result.output
    assert seen["file"] == "/x/vllm"
    assert seen["env"]["VLLM_API_KEY"] == "sup3rsecretkey"
    assert seen["env"]["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] == "True"
    assert "sup3rsecretkey" not in " ".join(seen["argv"]) + result.output


# --- deployment files -------------------------------------------------------


def render(kind: str, **values) -> dict[str, str]:
    return deploy.render(
        plan(**values), kind, vllm="/opt/v/bin/vllm", artifish="/opt/a/bin/artifish"
    )


def test_shell_script_stops_an_exposed_server_without_a_key(tmp_path):
    vllm = tmp_path / "vllm"
    vllm.write_text('#!/bin/sh\necho "$VLLM_API_KEY" "$@"\n')
    vllm.chmod(0o755)
    folder = tmp_path / "with space"
    deploy.write_files(folder, render("shell", host="0.0.0.0"), force=False)
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin"}

    def run():
        return subprocess.run(
            [folder / "serve.sh"], env=env, capture_output=True, text=True, check=False
        )

    refused = run()
    assert refused.returncode != 0
    assert "API key required" in refused.stderr
    (folder / "vllm.env").write_text("VLLM_API_KEY=k1\n")
    assert run().stdout.startswith("k1 serve org/base --host 0.0.0.0")


def test_systemd_unit_waits_for_readiness_and_keeps_secrets_out(tmp_path):
    adapter = make_adapter(tmp_path / "100% $done")
    files = render("systemd", host="0.0.0.0", lora_modules={"soc": adapter}, runtime_lora=True)
    unit = files["artifish-vllm.service"].splitlines()
    assert "EnvironmentFile=/etc/artifish/vllm.env" in unit
    assert "NoNewPrivileges=yes" in unit
    assert "Environment=VLLM_ALLOW_RUNTIME_LORA_UPDATING=True" in unit
    start = next(line for line in unit if line.startswith("ExecStart="))
    assert start.startswith("ExecStart=/opt/v/bin/vllm serve org/base")
    assert start.endswith(f'"soc={tmp_path}/100%% $$done"'), "systemd expands % and $"
    check = next(line for line in unit if line.startswith("ExecStartPost="))
    assert "--url http://127.0.0.1:8000/v1" in check
    assert "--model org/base --model soc --wait" in check
    assert check.endswith(" --pid $MAINPID"), "systemd must expand it, so it is not escaped"


def test_systemd_unit_refuses_a_port_that_is_already_in_use(server):
    """Otherwise the server already there passes the readiness check for this one."""
    port = int(server.root.rsplit(":", 1)[1])
    unit = render("systemd", port=port)["artifish-vllm.service"].splitlines()
    before = [line for line in unit if line.startswith("ExecStartPre=")]
    assert len(before) == 1
    program, *args = shlex.split(before[0].removeprefix("ExecStartPre="))
    assert program == "/opt/a/bin/artifish"
    result = CliRunner().invoke(app, args)
    assert result.exit_code != 0
    assert "already accepts connections" in result.stdout


def test_a_server_that_never_starts_reaches_the_systemd_start_limit():
    unit = render("systemd")["artifish-vllm.service"].splitlines()
    options = dict(line.split("=", 1) for line in unit if "=" in line)
    # The longest attempt: time out, wait to restart, and 90 s (the default) to stop.
    attempt = int(options["TimeoutStartSec"]) + int(options["RestartSec"]) + 90
    assert int(options["StartLimitBurst"]) * attempt < int(options["StartLimitIntervalSec"])


def test_compose_file_requires_a_key_and_probes_a_completion(tmp_path):
    adapter = make_adapter(tmp_path / "a")
    text = render("compose", lora_modules={"soc": adapter})["compose.yaml"]
    service = yaml.safe_load(text)["services"]["vllm"]
    command = service["command"]
    assert command[command.index("--host") + 1] == "0.0.0.0"
    assert service["ports"] == ["127.0.0.1:8000:8000"], "the plan's host limits what is published"
    assert service["environment"]["VLLM_API_KEY"].startswith("${VLLM_API_KEY:?")
    assert {"type": "bind", "source": str(adapter), "target": str(adapter), "read_only": True} in (
        service["volumes"]
    )
    # Adapters are often readable by their owner only, and root without
    # capabilities is an ordinary user to the kernel.
    assert service["cap_drop"] == ["ALL"]
    assert service["cap_add"] == ["DAC_READ_SEARCH"]
    probe = service["healthcheck"]["test"][-1]
    compile(probe, "probe", "exec")
    assert "/v1/chat/completions" in probe


@pytest.mark.parametrize(
    ("host", "published"),
    [("localhost", "127.0.0.1"), ("LOCALHOST", "127.0.0.1"), ("::1", "[::1]"), ("[::]", "[::]")],
)
def test_compose_publishes_on_an_ip_address(host, published):
    service = yaml.safe_load(render("compose", host=host)["compose.yaml"])["services"]["vllm"]
    assert service["ports"] == [f"{published}:8000:8000"]


def test_compose_refuses_a_host_name():
    with pytest.raises(ConfigError, match="needs an IP address"):
        render("compose", host="gpu1.example.com")


def test_compose_probe_detects_a_server_that_cannot_generate(server):
    import sys

    server.models = [BASE]
    port = int(server.root.rsplit(":", 1)[1])
    text = render("compose", port=port)["compose.yaml"]
    probe = yaml.safe_load(text)["services"]["vllm"]["healthcheck"]["test"][-1]

    def run() -> int:
        env = {"VLLM_API_KEY": "k"}
        return subprocess.run(
            [sys.executable, "-c", probe], env=env, capture_output=True, check=False
        ).returncode

    assert run() == 0
    server.models = []
    assert run() != 0


def test_files_are_not_overwritten_by_accident(tmp_path):
    files = render("compose")
    deploy.write_files(tmp_path, files, force=False)
    (tmp_path / "compose.yaml").write_text("edited")
    with pytest.raises(ConfigError, match="--force"):
        deploy.write_files(tmp_path, files, force=False)
    assert (tmp_path / "compose.yaml").read_text() == "edited"
    deploy.write_files(tmp_path, files, force=True)
    assert (tmp_path / "compose.yaml").read_text() != "edited"


def test_unknown_format_is_refused():
    with pytest.raises(ArtifishError, match="shell, systemd, compose"):
        render("helm")
