"""Examples from log records and parser code, and the export from a cluster."""

from __future__ import annotations

import csv
import json
import shutil
import socket
import ssl
import subprocess
import threading
from collections import namedtuple

import pytest

from artifish.config import CassandraSettings
from artifish.data.precinct import fetch_records, read_rows, tls_context
from artifish.data.sanitize import Sanitizer
from artifish.data.schema import validate_example
from artifish.data.syslog import (
    Product,
    build_parser_examples,
    build_syslog_examples,
    load_parser_rows,
    load_products,
    load_records,
    select_records,
    unwrap,
)
from artifish.errors import ConfigError, DataError, EndpointError

RECORD = {
    "streamname": "acme_fw",
    "organization": "Northfield",
    "username": "mkessler",
    "clientip": "81.2.69.160",
    "message": "NORTHFIELD deny mkessler from 81.2.69.160",
    "pipelineName": "p1",
    "clientSetIds": [4],
    "empty": "",
    "bytes": 0,
}
PRODUCTS = {"acme_fw": Product("FW", "Acme")}


def build(records, products=PRODUCTS):
    return build_syslog_examples(
        select_records(records), products=products, sanitizer=Sanitizer()
    ).examples


def test_three_tasks_per_record_agree_with_each_other():
    artifact, identify, explain = build([RECORD])
    for example in (artifact, identify, explain):
        assert validate_example(example) == []
        assert example["meta"]["family"] == "acme_fw"
    assert len({e["meta"]["source"] for e in (artifact, identify, explain)}) == 1
    assert [e["meta"]["task"] for e in (artifact, identify, explain)] == [
        "artifact",
        "identify",
        "explain",
    ]

    question, message = artifact["messages"][0]["content"].split("\n\n")
    assert question == "Create a JSON artifact from the message"
    fields = json.loads(artifact["messages"][1]["content"])
    assert set(fields) == {"streamName", "userName", "clientIP", "message"}
    assert fields["message"] == message
    assert fields["userName"] in message
    assert fields["clientIP"] in message
    assert identify["messages"][0]["content"].startswith("Identify this syslog message\n\n")
    assert identify["messages"][1]["content"] == "Product: FW\nVendor: Acme"
    assert explain["messages"][1]["content"].startswith(
        "This is a syslog message from a product called FW by Acme. "
        "The following fields were extracted from the message:\nstreamName: acme_fw\n"
    )


def test_real_values_are_gone_including_the_dropped_organisation():
    text = json.dumps(build([RECORD])).lower()
    for value in ("northfield", "mkessler", "81.2.69.160", "p1"):
        assert value not in text


def test_an_unknown_vendor_is_not_made_up():
    _, identify, explain = build([RECORD], products={})
    assert identify["messages"][1]["content"] == "Product: acme_fw"
    assert "from a product called acme_fw. " in explain["messages"][1]["content"]


def test_an_account_named_like_the_product_does_not_stop_the_build():
    records = [
        {"streamName": "linux_auth", "message": "invalid user cisco", "userName": "cisco"},
        {"streamName": "cisco_asa", "message": "Built inbound TCP connection"},
    ]
    sanitizer = Sanitizer()
    products = {"cisco_asa": Product("ASA", "Cisco")}
    result = build_syslog_examples(records, products=products, sanitizer=sanitizer)
    assert sanitizer.find_leaks(result.examples) == []
    assert sanitizer.kept_names == {"cisco"}
    answers = [e["messages"][1]["content"] for e in result.examples]
    assert "Product: ASA\nVendor: Cisco" in answers


def test_only_products_in_the_data_keep_their_names():
    record = {"streamName": "s", "message": "invalid user cisco", "userName": "cisco"}
    text = json.dumps(build([record], products={"other": Product("ASA", "Cisco")}))
    assert "cisco" not in text


def test_a_protected_vendor_is_replaced_in_the_answers():
    sanitizer = Sanitizer(organisations=["Acme"])
    result = build_syslog_examples(select_records([RECORD]), products=PRODUCTS, sanitizer=sanitizer)
    assert "Acme" not in json.dumps(result.examples)


@pytest.mark.parametrize("name", ["syslog", "product", "witfoo", "fields", "Message", "vendor"])
@pytest.mark.parametrize("listed", [False, True])
def test_names_that_the_tasks_are_worded_with(name, listed):
    """The fixed text of a task says nothing about the records."""
    record = {"streamName": "auth", "message": f"session of {name} by x9", "userName": name}
    sanitizer = Sanitizer(usernames=[name] if listed else [])
    result = build_syslog_examples([record], products={}, sanitizer=sanitizer)
    assert sanitizer.find_leaks(result.sources) == []
    assert len(result.sources) == len(result.examples)
    if listed:
        assert name not in json.dumps(result.sources)

    row = {"Product": "X", "Message": f"user={name} logged in", "Code": "a", "Test": "b"}
    sanitizer = Sanitizer(usernames=[name] if listed else [])
    result = build_parser_examples([row], sanitizer=sanitizer)
    assert sanitizer.find_leaks(result.sources) == []
    assert len(result.sources) == len(result.examples) == 4


def test_a_log_server_in_the_header():
    line = "Nov 03 08:14:02 syslog.bank.test sshd[99]: Failed password for bob from 203.0.113.9"
    sanitizer = Sanitizer()
    record = {"streamName": "auth", "message": line}
    result = build_syslog_examples([record], products={}, sanitizer=sanitizer)
    assert sanitizer.find_leaks(result.sources) == []
    assert "bank" not in json.dumps(result.examples)


def test_a_value_left_in_a_record_is_found():
    record = {"streamName": "auth", "message": "tunnel northfieldvpn", "organization": "Northfield"}
    sanitizer = Sanitizer()
    result = build_syslog_examples([record], products={}, sanitizer=sanitizer)
    assert {leak.row for leak in sanitizer.find_leaks(result.sources)} == {1}


def test_a_stream_named_after_the_customer():
    record = {"streamName": "acme_fw", "organization": "Acme", "message": "deny on acme edge"}
    sanitizer = Sanitizer()
    result = build_syslog_examples([record], products={}, sanitizer=sanitizer)
    assert sanitizer.find_leaks(result.examples) == []
    assert "acme" not in json.dumps(result.examples).lower()
    stream = result.examples[0]["meta"]["family"]
    assert result.examples[1]["messages"][1]["content"] == f"Product: {stream}"


def test_half_a_character_is_repaired_in_every_field():
    raw = {"streamName": "s", "message": "bad \ud83d x", "extra": {"k\udc00": ["\ud83d"]}}
    (record,) = select_records([raw])
    assert record["message"] == "bad \ufffd x"
    assert record["extra"] == {"k\ufffd": ["\ufffd"]}


@pytest.mark.parametrize("name", ["r.csv", "r.jsonl"])
def test_an_export_in_another_encoding(tmp_path, name):
    path = tmp_path / name
    text = "streamName,message\nx,café\n" if name == "r.csv" else '{"message": "café"}\n'
    path.write_bytes(text.encode("latin-1"))
    with pytest.raises(DataError, match=rf"{name}: not UTF-8 text"):
        list(load_records(path))


def test_parser_rows_in_another_encoding(tmp_path):
    path = tmp_path / "p.csv"
    path.write_bytes("Product,Message,Code,Test\nX,café,a,b\n".encode("latin-1"))
    with pytest.raises(DataError, match=r"p\.csv: not UTF-8 text"):
        list(load_parser_rows(path))


def test_unusable_records_are_skipped_and_sources_are_capped():
    records = [
        {"message": "m"},
        {"streamName": "s"},
        {"streamName": "unknown", "message": "m"},
        {"streamName": "s", "message": None},
        *({"streamName": "s", "message": f"m{i}"} for i in range(5)),
        *({"streamName": "t", "message": f"m{i}"} for i in range(5)),
    ]
    picked = [r["streamName"] for r in select_records(records, per_stream=3)]
    assert picked == ["s"] * 3 + ["t"] * 3
    assert len(list(select_records(records, per_stream=3, limit=4))) == 4


def test_rows_as_the_database_stores_them():
    incident = {"leads": {"1": {"artifact": {"message": "a"}}, "2": {"artifact": None}, "3": 5}}
    assert list(unwrap({"object": json.dumps(incident)})) == [{"message": "a"}]
    assert list(unwrap({"artifact_json": '{"message": "b"}'})) == [{"message": "b"}]
    assert list(unwrap({"artifact_json": "{broken"})) == []
    assert list(unwrap({"object": "{}"})) == []


def test_records_from_csv(tmp_path):
    path = tmp_path / "r.csv"
    with path.open("w", newline="") as handle:
        csv.writer(handle).writerows([["streamName", "message"], ["s", 'a "b", c']])
    assert list(load_records(path)) == [{"streamName": "s", "message": 'a "b", c'}]


def test_product_catalogue(tmp_path):
    (tmp_path / "a.json").write_text(
        '{"name": "FW", "vendor_name": "Acme", "streamNames": ["x", "y"]}'
    )
    (tmp_path / "b.json").write_text('{"name": "Z", "vendor_name": "Z"}')
    assert load_products(tmp_path) == dict.fromkeys(("x", "y"), Product("FW", "Acme"))
    (tmp_path / "c.json").write_text("[]")
    with pytest.raises(DataError, match=r"c\.json"):
        load_products(tmp_path)
    with pytest.raises(DataError, match="not found"):
        load_products(tmp_path / "nope")


def test_parser_tasks():
    row = {
        "Product": "FW",
        "Message": "user=mkessler ip=81.2.69.160",
        "Code": 'if (m["user"] == "mkessler") {\n  return 1;\n}',
        "Test": "expect(81.2.69.160)",
    }
    result = build_parser_examples([row, {**row, "Test": ""}], sanitizer=Sanitizer())
    assert result.records == 2
    assert [e["meta"]["task"] for e in result.examples] == [
        *("identify", "write_parser", "write_test", "explain_code"),
        *("identify", "write_parser", "explain_code"),
    ]
    assert all(validate_example(e) == [] for e in result.examples)
    text = json.dumps(result.examples)
    assert "mkessler" not in text
    assert "81.2.69.160" not in text
    assert "<code>if (m[" in result.examples[1]["messages"][1]["content"]


# --- cluster export ---------------------------------------------------------------


def test_certificates_are_verified_unless_told_otherwise(tmp_path):
    context = tls_context(CassandraSettings())
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname
    assert tls_context(CassandraSettings(), insecure=True).verify_mode == ssl.CERT_NONE
    with pytest.raises(ConfigError, match="ca_cert"):
        tls_context(CassandraSettings(ca_cert=tmp_path / "missing.pem"))


class FakeSession:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def execute(self, statement):
        self.queries.append(statement.query_string)
        if "incidents" in statement.query_string:
            Row = namedtuple("Row", ["object"])
            yield Row(json.dumps({"leads": {"1": {"artifact": {"message": "a"}}}}))
        else:
            Row = namedtuple("Row", ["artifact_json"])
            yield Row('{"message": "b"}')


def test_rows_of_both_tables_become_records():
    pytest.importorskip("cassandra")
    session = FakeSession()
    assert list(read_rows(session)) == [{"message": "a"}, {"message": "b"}]
    assert len(session.queries) == 2


def test_an_unreachable_cluster_is_reported_without_the_password():
    pytest.importorskip("cassandra")
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        port = closed.getsockname()[1]
    settings = CassandraSettings(port=port, username="u", password="hunter2secret")
    with pytest.raises(EndpointError, match=r"127\.0\.0\.1") as caught:
        list(fetch_records(settings))
    assert "hunter2" not in str(caught.value)


@pytest.fixture
def tls_server(tmp_path):
    """Accepts TLS as 'localhost' and records whether the client went through with it."""
    if not shutil.which("openssl"):
        pytest.skip("needs openssl")
    key, cert = tmp_path / "key.pem", tmp_path / "cert.pem"
    subprocess.run(
        [
            *("openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt"),
            *("ec_paramgen_curve:prime256v1", "-nodes", "-keyout", str(key), "-out", str(cert)),
            *("-days", "2", "-subj", "/CN=x", "-addext", "subjectAltName=DNS:localhost"),
        ],
        check=True,
        capture_output=True,
    )
    context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    context.load_cert_chain(cert, key)
    handshakes: list[bool] = []
    listener = socket.create_server(("127.0.0.1", 0))

    def serve() -> None:
        while True:
            try:
                raw, _ = listener.accept()
            except OSError:
                return
            try:
                with context.wrap_socket(raw, server_side=True) as connection:
                    handshakes.append(bool(connection.recv(1)))
            except OSError:
                handshakes.append(False)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    yield listener.getsockname()[1], cert, handshakes
    listener.shutdown(socket.SHUT_RDWR)
    listener.close()
    thread.join(timeout=5)


@pytest.mark.parametrize(
    ("host", "trusted", "insecure", "accepted"),
    [
        ("localhost", True, False, True),
        ("127.0.0.1", True, False, False),  # not the name in the certificate
        ("localhost", False, False, False),
        ("127.0.0.1", False, True, True),
    ],
)
def test_the_driver_checks_the_configured_name(tls_server, host, trusted, insecure, accepted):
    pytest.importorskip("cassandra")
    port, cert, handshakes = tls_server
    settings = CassandraSettings(hosts=[host], port=port, ca_cert=cert if trusted else None)
    with pytest.raises(EndpointError):  # the server speaks TLS but not Cassandra
        list(fetch_records(settings, insecure_tls=insecure))
    assert any(handshakes) == accepted
