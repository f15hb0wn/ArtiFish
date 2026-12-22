"""Promotion, rollback and the adapter registry."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from artifish.cli import app
from artifish.config import EndpointSettings
from artifish.errors import ConfigError, EndpointError, GateFailedError
from artifish.fsio import sha256_file, write_jsonl
from artifish.serve import adapters
from artifish.serve.adapter_files import adapter_digest
from artifish.serve.adapters import Candidate, load_registry, promote, reload, rollback

LOAD, UNLOAD = "/v1/load_lora_adapter", "/v1/unload_lora_adapter"


@pytest.fixture(autouse=True)
def _no_ambient_key(monkeypatch):
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    monkeypatch.delenv("ARTIFISH_ADAPTER_STATE", raising=False)


@pytest.fixture
def state(tmp_path) -> Path:
    return tmp_path / "state" / "adapters.json"


@pytest.fixture
def endpoint(server) -> EndpointSettings:
    return EndpointSettings(base_url=server.base_url, max_retries=0)


@pytest.fixture
def adapter(tmp_path):
    def make(name: str, weights: bytes | None = None, base: str = "org/base") -> Path:
        folder = tmp_path / name
        folder.mkdir()
        config = {"peft_type": "LORA", "r": 16, "base_model_name_or_path": base}
        (folder / "adapter_config.json").write_text(json.dumps(config))
        (folder / "adapter_model.safetensors").write_bytes(weights or name.encode())
        return folder

    return make


@pytest.fixture
def gate(tmp_path):
    def make(path: Path, **changes) -> Path:
        """A passing report about the adapter in ``path``."""
        report = {
            "promoted": True,
            "baseline": "base",
            "candidate": "soc",
            "reasons": [],
            "candidate_adapter_sha256": adapter_digest(path),
        }
        file = tmp_path / f"gate-{len(list(tmp_path.glob('gate-*')))}.json"
        file.write_text(json.dumps({**report, **changes}))
        return file

    return make


def ready(path: Path, report: Path | None, **kw) -> Candidate:
    return Candidate(path=path, name="soc", gate_report=report, **kw)


@pytest.fixture
def approved(gate):
    def make(path: Path, **changes) -> Candidate:
        return ready(path, gate(path, **changes))

    return make


# --- promotion --------------------------------------------------------------


def test_first_promotion_loads_verifies_and_records(server, endpoint, state, adapter, gate):
    path = adapter("v1")
    report = gate(path)
    registry = promote(endpoint, state, ready(path, report))
    name = registry.active.served_name
    assert name.startswith("soc-")
    assert server.bodies(LOAD) == [{"lora_name": name, "lora_path": str(registry.active.path)}]
    assert server.bodies()[-1]["model"] == name, "verified with a real completion"
    assert load_registry(state) == registry
    [event] = registry.history
    assert (event.action, event.replaced, event.active) == ("promote", "base-model", name)
    assert event.gate_sha256 == sha256_file(report)


def test_the_previous_adapter_stays_loaded(server, endpoint, state, adapter, approved):
    first = promote(endpoint, state, approved(adapter("v1")))
    second = promote(endpoint, state, approved(adapter("v2")))
    assert second.previous == first.active
    assert first.active.served_name != second.active.served_name
    assert {first.active.served_name, second.active.served_name} < set(server.models)
    assert server.bodies(UNLOAD) == []


def test_the_name_depends_on_the_adapter_config_too(tmp_path, adapter):
    folder = adapter("v1")
    before = adapters.adapter_digest(folder)
    config = json.loads((folder / "adapter_config.json").read_text())
    (folder / "adapter_config.json").write_text(json.dumps({**config, "lora_alpha": 99}))
    assert adapters.adapter_digest(folder) != before


def test_repeating_a_promotion_changes_nothing(server, endpoint, state, adapter, approved):
    candidate = approved(adapter("v1"))
    first = promote(endpoint, state, candidate)
    notes = []
    assert promote(endpoint, state, candidate, note=notes.append) == first
    assert "already active" in notes[-1]
    assert len(server.bodies(LOAD)) == 1


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"promoted": False, "reasons": ["uplift too small"]}, "uplift too small"),
        ({"candidate": "other"}, "about 'other'"),
    ],
)
def test_the_gate_decides(server, endpoint, state, adapter, approved, changes, message):
    with pytest.raises(GateFailedError, match=message):
        promote(endpoint, state, approved(adapter("v1"), **changes))
    assert server.requests == []
    assert not state.exists()


def test_the_gate_must_be_about_these_files(server, endpoint, state, adapter, gate):
    scored, other = adapter("scored"), adapter("other")
    report = gate(scored)
    with pytest.raises(GateFailedError, match="not the adapter that was evaluated"):
        promote(endpoint, state, ready(other, report))
    assert server.bodies(LOAD) == []
    assert promote(endpoint, state, ready(scored, report)).active.path == scored


def test_a_report_that_does_not_identify_the_adapter_is_refused(
    server, endpoint, state, adapter, gate
):
    path = adapter("v1")
    report = gate(path, candidate_adapter_sha256=None)
    # A run directory cannot be continued with another adapter.
    with pytest.raises(GateFailedError, match=r"with --adapter and a new --out directory"):
        promote(endpoint, state, ready(path, report))
    assert server.requests == []
    assert not state.exists()

    notes: list[str] = []
    forced = ready(path, report, force=True, reason="scored before digests were recorded")
    registry = promote(endpoint, state, forced, note=notes.append)
    assert registry.history[-1].forced
    assert any("does not say which adapter files" in note for note in notes)


def test_evaluate_gate_and_promote_with_the_real_commands(server, state, adapter, tmp_path):
    """The whole chain: the report written by the gate is the one promotion trusts."""
    path = adapter("soc")
    server.models = ["base", "soc"]
    server.reply = lambda body: "yes" if body["model"] != "base" else "no"
    prompts = tmp_path / "prompts.jsonl"
    write_jsonl(
        prompts,
        (
            {
                "id": f"p{i}",
                "category": "c",
                "messages": [{"role": "user", "content": f"question {i}"}],
                "checks": [{"type": "exact", "value": "yes"}],
            }
            for i in range(12)
        ),
    )
    env = {"ARTIFISH_ENDPOINT__BASE_URL": server.base_url}

    def cli(*args: object):
        return CliRunner().invoke(app, [str(a) for a in args], env=env)

    base, cand = tmp_path / "base-run", tmp_path / "soc-run"
    run = ("eval", "run", prompts, "--samples", 2)
    promotion = ("adapter", "promote", path, "--name", "soc", "--gate-report", cand / "gate.json")
    for args in (
        (*run, "--model", "base", "--out", base),
        (*run, "--model", "soc", "--out", cand, "--adapter", path),
        ("eval", "gate", base, cand),
        (*promotion, "--state", state),
    ):
        result = cli(*args)
        assert result.exit_code == 0, (args, result.output, result.exception)
    assert load_registry(state).active.digest == adapter_digest(path)


def test_a_gate_report_is_required(endpoint, state, adapter):
    with pytest.raises(GateFailedError, match="gate report is required"):
        promote(endpoint, state, ready(adapter("v1"), None))


@pytest.mark.parametrize("text", ["[]", "{}", '{"promoted": "true", "candidate": "soc"}', "nope"])
def test_malformed_gate_reports_are_not_a_pass(endpoint, state, adapter, tmp_path, text):
    report = tmp_path / "report.json"
    report.write_text(text)
    with pytest.raises(ConfigError):
        promote(endpoint, state, ready(adapter("v1"), report))


def test_force_needs_a_reason_and_records_it(endpoint, state, adapter, gate):
    path = adapter("v1")
    failing = gate(path, promoted=False)
    for reason in (None, "  "):
        with pytest.raises(ConfigError, match="--reason"):
            promote(endpoint, state, ready(path, failing, force=True, reason=reason))
    registry = promote(endpoint, state, ready(path, failing, force=True, reason="incident 12"))
    event = registry.history[-1]
    assert (event.forced, event.reason) == (True, "incident 12")
    assert registry.active.gate.promoted is False


def test_a_failed_verification_unloads_and_keeps_the_registry(
    server, endpoint, state, adapter, approved
):
    first = promote(endpoint, state, approved(adapter("v1")))
    server.reply = ""
    with pytest.raises(EndpointError, match="nothing was switched"):
        promote(endpoint, state, approved(adapter("v2")))
    assert load_registry(state) == first
    [unloaded] = server.bodies(UNLOAD)
    assert unloaded["lora_name"] != first.active.served_name
    assert first.active.served_name in server.models


def test_a_failed_load_keeps_the_registry(server, endpoint, state, adapter, approved):
    server.lora_status = 500
    with pytest.raises(EndpointError, match="adapter load failed"):
        promote(endpoint, state, approved(adapter("v1")))
    assert not state.exists()


def test_a_server_without_runtime_loading_is_explained(server, endpoint, state, adapter, approved):
    server.lora_status = 404
    with pytest.raises(EndpointError, match="runtime_lora"):
        promote(endpoint, state, approved(adapter("v1")))


def test_base_model_mismatch(monkeypatch, endpoint, state, adapter, approved):
    cards = [{"id": "base", "root": "org/other"}]
    monkeypatch.setattr(adapters, "model_cards", lambda _: cards)
    with pytest.raises(ConfigError, match=r"trained on 'org/base'"):
        promote(endpoint, state, approved(adapter("v1")))


def test_merged_weights_are_refused(endpoint, state, adapter, approved):
    path = adapter("v1")
    (path / "model-00001-of-00002.safetensors").write_bytes(b"x")
    with pytest.raises(ConfigError, match="full model weights"):
        promote(endpoint, state, approved(path))


def test_a_stale_baseline_is_noted(endpoint, state, adapter, approved):
    promote(endpoint, state, approved(adapter("v1")))
    notes = []
    promote(endpoint, state, approved(adapter("v2"), baseline="base"), note=notes.append)
    assert any("compared against 'base'" in note for note in notes)


def test_the_refusal_masks_a_password_in_the_url(state, adapter, approved):
    remote = EndpointSettings(base_url="http://ops:hunter2pw@10.1.2.3:8000/v1")
    with pytest.raises(ConfigError, match="without an API key") as caught:
        promote(remote, state, approved(adapter("v1")))
    assert "hunter2pw" not in str(caught.value)


def test_remote_servers_need_a_key(state, adapter, approved):
    remote = EndpointSettings(base_url="http://10.1.2.3:8000/v1")
    with pytest.raises(ConfigError, match="without an API key"):
        promote(remote, state, approved(adapter("v1")))


def test_concurrent_operations_are_refused(endpoint, state, adapter, approved):
    with adapters._locked(state), pytest.raises(ConfigError, match="another adapter operation"):
        promote(endpoint, state, approved(adapter("v1")))
    promote(endpoint, state, approved(adapter("v3")))


# --- rollback and reload ----------------------------------------------------


def test_rollback_swaps_without_loading(server, endpoint, state, adapter, approved):
    first = promote(endpoint, state, approved(adapter("v1")))
    second = promote(endpoint, state, approved(adapter("v2")))
    loads = len(server.bodies(LOAD))
    back = rollback(endpoint, state, reason="worse on phishing")
    assert (back.active, back.previous) == (first.active, second.active)
    assert len(server.bodies(LOAD)) == loads
    assert back.history[-1].reason == "worse on phishing"
    assert rollback(endpoint, state).active == second.active


def test_rolling_back_the_first_promotion_returns_to_the_base(
    server, endpoint, state, adapter, approved
):
    first = promote(endpoint, state, approved(adapter("v1")))
    back = rollback(endpoint, state)
    assert back.active is None
    assert adapters.active_name(state) == "base-model"
    assert server.bodies()[-1]["model"] == "base-model"
    assert rollback(endpoint, state).active == first.active


def test_rollback_after_a_restart_loads_again(server, endpoint, state, adapter, approved):
    first = promote(endpoint, state, approved(adapter("v1")))
    promote(endpoint, state, approved(adapter("v2")))
    server.models = ["base-model"]
    assert rollback(endpoint, state).active == first.active
    assert first.active.served_name in server.models


def test_rollback_refuses_changed_files(server, endpoint, state, adapter, approved):
    path = adapter("v1")
    promote(endpoint, state, approved(path))
    promote(endpoint, state, approved(adapter("v2")))
    server.models = ["base-model"]
    (path / "adapter_model.safetensors").write_bytes(b"other")
    before = load_registry(state)
    with pytest.raises(ConfigError, match="changed since"):
        rollback(endpoint, state)
    assert load_registry(state) == before


def test_rollback_to_a_broken_adapter_changes_nothing(server, endpoint, state, adapter, approved):
    promote(endpoint, state, approved(adapter("v1")))
    second = promote(endpoint, state, approved(adapter("v2")))
    server.reply = ""
    with pytest.raises(EndpointError):
        rollback(endpoint, state)
    assert load_registry(state) == second


def test_rollback_without_history(endpoint, state):
    with pytest.raises(ConfigError, match="nothing to roll back"):
        rollback(endpoint, state)


def test_reload_restores_both_after_a_restart(server, endpoint, state, adapter, approved):
    promote(endpoint, state, approved(adapter("v1")))
    registry = promote(endpoint, state, approved(adapter("v2")))
    assert reload(endpoint, state) == []
    server.models = ["base-model"]
    assert reload(endpoint, state) == [registry.active.served_name, registry.previous.served_name]


def test_a_damaged_registry_is_not_overwritten(endpoint, state, adapter, approved):
    state.parent.mkdir(parents=True)
    state.write_text('{"version": 1, "active"')
    with pytest.raises(ConfigError, match="not a valid adapter registry"):
        promote(endpoint, state, approved(adapter("v1")))
    assert state.read_text() == '{"version": 1, "active"'


# --- commands ---------------------------------------------------------------


def test_commands_end_to_end(server, state, adapter, gate):
    env = {"ARTIFISH_ADAPTER_STATE": str(state), "ARTIFISH_ENDPOINT__BASE_URL": server.base_url}

    def cli(*args: str):
        return CliRunner().invoke(app, ["adapter", *args], env=env)

    assert isinstance(cli("active").exception, ConfigError)
    path = adapter("v1")
    promoted = cli("promote", str(path), "--name", "soc", "--gate-report", str(gate(path)))
    assert promoted.exit_code == 0, promoted.output
    name = cli("active").stdout
    assert name == f"{load_registry(state).active.served_name}\n"

    status = json.loads(cli("status", "--json").stdout)
    assert status["active"] == {"name": name.strip(), "served": True}
    server.models = ["base-model"]
    assert "NOT served" in cli("status").stdout
    assert cli("reload").stdout == name

    assert cli("rollback", "--reason", "test").exit_code == 0
    assert cli("active").stdout == "base-model\n"
    assert "rollback" in cli("status").stdout


def test_status_works_while_the_server_is_down(state, adapter, server, endpoint, approved):
    promote(endpoint, state, approved(adapter("v1")))
    args = ["adapter", "status", "--state", str(state), "--url", "http://127.0.0.1:9/v1"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0
    assert "not reachable" in result.stdout
