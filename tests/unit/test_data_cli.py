"""The ``artifish data`` commands, end to end on the bundled sample."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from artifish.data.balance import DEFAULT_CAP
from artifish.data.cli import app
from artifish.errors import ConfigError, DataError

EXAMPLES = Path(__file__).parents[2] / "examples" / "data"
SAMPLE = EXAMPLES / "syslog_sample.jsonl"


def run(*args) -> str:
    result = CliRunner().invoke(app, list(map(str, args)))
    if result.exception and not isinstance(result.exception, SystemExit):
        raise result.exception
    assert result.exit_code == 0, result.output
    return result.stdout


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def dataset(path: Path, *users: str, answer: str = "ok") -> Path:
    path.write_text(
        "".join(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": answer},
                    ],
                    "meta": {"family": f"f{i % 5}"},
                }
            )
            + "\n"
            for i, user in enumerate(users)
        )
    )
    return path


def test_sample_through_the_whole_pipeline(tmp_path):
    out = {name: tmp_path / f"{name}.jsonl" for name in ("all", "uniq", "bal", "train", "eval")}
    protect = ["--protect", EXAMPLES / "protect.yaml"]
    run("syslog", SAMPLE, "--products", EXAMPLES / "products", *protect, "-o", out["all"])
    assert "all valid" in run("validate", out["all"])
    assert "3 exact and 3 near" in run("dedup", out["all"], "-o", out["uniq"])
    run("balance", out["uniq"], "-o", out["bal"])
    run("split", out["bal"], "--train", out["train"], "--eval", out["eval"])
    stats = json.loads(run("stats", out["bal"], "--json"))

    assert len(rows(SAMPLE)) == 42
    assert len(rows(out["all"])) == 126
    assert len(stats["families"]) >= 4
    assert stats["largest_family_share"] <= DEFAULT_CAP
    assert stats["duplicates"] == {"exact": 0, "near": 0}
    train, held_out = rows(out["train"]), rows(out["eval"])
    assert len(train) + len(held_out) == stats["examples"]
    assert {e["meta"]["family"] for e in held_out} == set(stats["families"])
    assert not {e["meta"]["source"] for e in train} & {e["meta"]["source"] for e in held_out}

    text = out["all"].read_text(encoding="utf-8").lower()
    real = {"quillmere", "verdane", "oferris", "tquist", "quist", "svc-backup", "fs-02", "proxy-1"}
    for record in rows(SAMPLE):
        real |= {str(record.get(k)) for k in ("clientIP", "serverIP", "clientMac", "hostname")}
    for value in real - {"None", ""}:
        assert not re.search(rf"(?<![\w.]){re.escape(value.lower())}(?![\w.])", text), value


def test_sample_addresses_are_reserved():
    text = SAMPLE.read_text(encoding="utf-8")
    for address in re.findall(r"(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?![\d.])", text):
        assert address.startswith(("10.", "192.0.2.", "198.51.100.", "203.0.113.")), address


def test_convert(tmp_path):
    source = tmp_path / "in.csv"
    with source.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["instruction", "input_text", "output_text"])
        writer.writerow(["Explain", 'x, "y"', "line\nline"])
    run("convert", source, "-o", tmp_path / "out.jsonl", "--family", "logs")
    (row,) = rows(tmp_path / "out.jsonl")
    assert row["messages"][0]["content"] == 'Explain\n\nx, "y"'
    assert row["meta"] == {"family": "logs"}


def test_validate_fails_on_bad_rows(tmp_path):
    source = dataset(tmp_path / "in.jsonl", "a", "")
    with pytest.raises(DataError, match="1 of 2"):
        run("validate", source)


def test_sanitize_with_a_salt_file_is_repeatable(tmp_path):
    source = dataset(tmp_path / "in.jsonl", "jdoe from 81.2.69.160 on db1.corp.test")
    protect = tmp_path / "p.yaml"
    protect.write_text("usernames: [jdoe]\ninternal_domains: [corp.test]\n")
    salt = tmp_path / "salt"
    salt.write_text("0123456789abcdef0123\n")
    args = ["--protect", protect, "--salt-file", salt]
    report = json.loads(run("sanitize", source, "-o", tmp_path / "a.jsonl", *args, "--json"))
    run("sanitize", source, "-o", tmp_path / "b.jsonl", *args)
    assert report["replaced"] == {"domain": 1, "host": 1, "ipv4": 1, "user": 1}
    text = (tmp_path / "a.jsonl").read_text()
    assert text == (tmp_path / "b.jsonl").read_text()
    assert "jdoe" not in text
    assert "0123456789abcdef" not in text


@pytest.mark.parametrize(
    "content", ["users: [a]", "usernames: jdoe", "usernames: [no]", "- a", "a: [", "usernames:"]
)
def test_a_wrong_protect_file_is_refused(tmp_path, content):
    source = dataset(tmp_path / "in.jsonl", "x")
    protect = tmp_path / "p.yaml"
    protect.write_text(content)
    with pytest.raises(ConfigError, match=r"p\.yaml"):
        run("sanitize", source, "-o", tmp_path / "o.jsonl", "--protect", protect)
    assert not (tmp_path / "o.jsonl").exists()


@pytest.mark.parametrize("command", ["sanitize", "dedup", "balance"])
def test_input_and_existing_output_are_safe(tmp_path, command):
    source = dataset(
        tmp_path / "in.jsonl", *(f"question number {i} about {i * 7}" for i in range(9))
    )
    before = source.read_bytes()
    link = tmp_path / "link.jsonl"
    link.hardlink_to(source)
    for target in (source, link, tmp_path / "x" / ".." / "in.jsonl"):
        with pytest.raises(ConfigError, match="different file"):
            run(command, source, "-o", target, "--force")
    taken = tmp_path / "out.jsonl"
    taken.write_text("keep me")
    with pytest.raises(ConfigError, match="--force"):
        run(command, source, "-o", taken)
    assert taken.read_text() == "keep me"
    run(command, source, "-o", taken, "--force")
    assert taken.read_text() != "keep me"
    assert source.read_bytes() == before


def test_split_needs_two_different_outputs(tmp_path):
    source = dataset(tmp_path / "in.jsonl", "a", "b")
    with pytest.raises(ConfigError, match="different file"):
        run("split", source, "--train", tmp_path / "o.jsonl", "--eval", tmp_path / "o.jsonl")


def test_parsers(tmp_path):
    source = tmp_path / "in.csv"
    source.write_text("Product,Message,Code,Test\nFW,user=mkessler,f(),t()\n")
    run("parsers", source, "-o", tmp_path / "out.jsonl")
    assert len(rows(tmp_path / "out.jsonl")) == 4
    assert "mkessler" not in (tmp_path / "out.jsonl").read_text()


def test_an_export_without_usable_records_is_an_error(tmp_path):
    source = tmp_path / "in.jsonl"
    source.write_text('{"message": "no stream"}\n')
    with pytest.raises(DataError, match="no usable records"):
        run("syslog", source, "-o", tmp_path / "out.jsonl")


def test_names_that_were_kept_are_mentioned(tmp_path):
    source = tmp_path / "in.jsonl"
    records = [
        {"streamName": "cisco_asa", "message": "deny from db1.corp.test", "userName": "cisco"},
        {"streamName": "win", "message": "x", "hostname": "db1.corp.test"},
        {"streamName": "win", "message": "mercury up", "computer": "mercury.bank.test"},
        {"streamName": "auth", "message": "login of syslog", "userName": "syslog"},
    ]
    source.write_text("".join(json.dumps(r) + "\n" for r in records))
    args = [source, "--products", EXAMPLES / "products", "-o", tmp_path / "out.jsonl"]
    result = CliRunner().invoke(app, ["syslog", *map(str, args)])
    assert result.exit_code == 0, result.output
    assert "--internal-domain" in result.stderr
    assert "corp.test" in result.stderr
    assert "--protect" in result.stderr
    assert "cisco" in result.stderr
    assert "mercury" in result.stderr
    result = CliRunner().invoke(
        app, ["syslog", *map(str, args), "--force", "--internal-domain", "corp.test"]
    )
    assert "--internal-domain" not in result.stderr
