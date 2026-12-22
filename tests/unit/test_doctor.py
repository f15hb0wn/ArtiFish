"""``artifish doctor``."""

from __future__ import annotations

import json
import subprocess
from collections import namedtuple

import pytest
from typer.testing import CliRunner

from artifish import doctor
from artifish.cli import app
from artifish.config import EndpointSettings

DEAD = "http://127.0.0.1:9/v1"


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    monkeypatch.setenv("ARTIFISH_ENDPOINT__BASE_URL", DEAD)
    # Importing torch takes seconds and says nothing about these checks.
    monkeypatch.setattr(doctor, "check_torch", lambda: doctor.Finding("torch", "info", "skipped"))


def run(*args: str, env: dict[str, str] | None = None):
    result = CliRunner().invoke(app, [*args, "doctor", "--json"], env=env)
    report = json.loads(result.stdout)
    return result, {finding["name"]: finding for finding in report["findings"]}


def test_runs_without_a_subcommand_and_an_offline_server_only_warns():
    result, findings = run()
    assert result.exit_code == 0
    assert findings["python"]["status"] == "ok"
    assert findings["endpoint"]["status"] == "warn"
    assert findings["pydantic"]["status"] == "ok"
    assert findings["extra train"]["status"] in {"ok", "info"}


def test_text_output_is_one_line_per_finding():
    result = CliRunner().invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert all(line[:4].strip() in {"ok", "info", "warn"} for line in result.stdout.splitlines())


def test_invalid_settings_fail_but_do_not_stop_the_report(tmp_path):
    file = tmp_path / "s.yaml"
    file.write_text("chat:\n  password: [hunter2secret]\n")
    result, findings = run("--config", str(file))
    assert result.exit_code == 1
    assert findings["settings"]["status"] == "fail"
    assert "hunter2secret" not in result.output
    assert "gpu" in findings


def test_secrets_are_reported_as_set_or_unset_only(tmp_path):
    file = tmp_path / "s.yaml"
    file.write_text("chat:\n  password: hunter2secret\n")
    result, findings = run("--config", str(file))
    assert findings["secret chat.password"]["detail"] == "set"
    assert findings["secret hub.token"]["detail"] == "unset"
    assert "hunter2" not in result.output


@pytest.mark.parametrize(
    ("text", "mode", "warned"),
    [
        ("chat:\n  password: hunter2secret\n", 0o644, True),
        ("chat:\n  password: hunter2secret\n", 0o640, True),
        ("chat:\n  password: hunter2secret\n", 0o600, False),
        ("chat:\n  port: 7000\n", 0o644, False),
    ],
)
def test_readable_settings_with_secrets_are_flagged(tmp_path, text, mode, warned):
    file = tmp_path / "s.yaml"
    file.write_text(text)
    file.chmod(mode)
    # A secret from the environment is not in the file, so it must not count.
    _, findings = run("--config", str(file), env={"HF_TOKEN": "hf_fromenvironment"})
    assert ("settings file" in findings) is warned


def test_endpoint_lists_models_and_notices_a_missing_one(server):
    env = {"ARTIFISH_ENDPOINT__BASE_URL": server.base_url}
    _, findings = run(env=env)
    assert findings["endpoint"]["status"] == "ok"
    assert "base-model" in findings["endpoint"]["detail"]
    _, findings = run(env={**env, "ARTIFISH_ENDPOINT__MODEL": "soc"})
    assert findings["endpoint"]["status"] == "warn"
    assert "'soc' is missing" in findings["endpoint"]["detail"]


def test_a_key_sent_in_clear_text_is_flagged(monkeypatch):
    monkeypatch.setattr(doctor, "model_cards", lambda _: [{"id": "m"}])

    def flagged(url: str) -> bool:
        findings = doctor.check_endpoint("endpoint", EndpointSettings(base_url=url, api_key="k"))
        return any("unencrypted" in finding.detail for finding in findings)

    assert flagged("http://models.example.com/v1")
    assert not flagged("https://models.example.com/v1")
    assert not flagged("http://127.0.0.1:8000/v1")


def test_low_disk_is_a_warning(monkeypatch):
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(doctor.shutil, "disk_usage", lambda _: usage(1, 1, 5 * 1024**3))
    _, findings = run()
    assert findings["disk (model cache)"]["status"] == "warn"


@pytest.mark.parametrize(
    ("stdout", "status", "detail"),
    [
        ("GPU A, 24576 MiB, 20000 MiB, 580.1\n", "ok", "GPU A, 24576 MiB total"),
        ("GPU B, [N/A], [N/A], 580.1\n", "ok", "[N/A] total"),
        ("", "warn", "no GPU"),
    ],
)
def test_gpu_report(monkeypatch, stdout, status, detail):
    monkeypatch.setattr(doctor.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        doctor.subprocess,
        "run",
        lambda args, **_: subprocess.CompletedProcess(args, 0, stdout=stdout),
    )
    finding = doctor.check_gpu()
    assert finding.status == status
    assert detail in finding.detail


def test_a_broken_driver_is_a_warning(monkeypatch):
    def fail(args, **_):
        raise subprocess.CalledProcessError(9, args)

    monkeypatch.setattr(doctor.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(doctor.subprocess, "run", fail)
    assert doctor.check_gpu().status == "warn"
