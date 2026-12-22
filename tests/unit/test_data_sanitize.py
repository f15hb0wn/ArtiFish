"""Pseudonymisation: nothing real survives, relations and structure do."""

from __future__ import annotations

import ipaddress
import json
import re

import pytest

from artifish.data.sanitize import Sanitizer
from artifish.errors import ConfigError
from artifish.redact import MASK

SALT = b"0123456789abcdef"


def sanitizer(**kw) -> Sanitizer:
    kw.setdefault("salt", SALT)
    return Sanitizer(**kw)


def chat(user: str, answer: str = "ok", **meta) -> dict:
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ],
        "meta": {"family": "f", **meta},
    }


# --- consistency --------------------------------------------------------------


def test_same_value_same_stand_in_and_distinct_values_stay_distinct():
    text = "10.1.1.1 -> 8.8.8.8, 10.1.1.2 -> 8.8.8.8"
    a, b, c, d = re.findall(r"[\d.]+\d", sanitizer().clean(text))
    assert b == d
    assert len({a, b, c}) == 3


def test_salt_decides_the_mapping_and_defaults_to_random():
    text = "login from 81.2.69.160"
    assert sanitizer().clean(text) == sanitizer().clean(text)
    results = {Sanitizer().clean(text) for _ in range(6)}
    assert len(results) > 1


def test_short_salt_is_refused():
    with pytest.raises(ConfigError, match="16 bytes"):
        Sanitizer(salt=b"short")


def test_a_name_learned_from_one_row_is_replaced_in_another():
    result = sanitizer().sanitize(
        [chat('{"userName": "jdoe"}'), chat("session opened for jdoe by (uid=0)")]
    )
    assert "jdoe" not in json.dumps(result.rows)
    assert result.leaks == []
    assert result.replaced["user"] == 1


def test_stand_ins_are_never_real_values_of_the_corpus():
    rows = [chat(f"seen 192.168.{i // 250}.{i % 250}") for i in range(3000)]
    result = sanitizer().sanitize(rows)
    assert result.leaks == []
    fakes = {r["messages"][0]["content"] for r in result.rows}
    assert len(fakes) == 3000, "two real addresses were merged into one"


def test_input_is_not_modified():
    row = chat("from 81.2.69.160", src={"ip": "81.2.69.160"})
    before = json.dumps(row)
    sanitizer().sanitize([row])
    assert json.dumps(row) == before


# --- addresses ----------------------------------------------------------------


@pytest.mark.parametrize("network", ["10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"])
def test_private_addresses_stay_in_their_block(network):
    net = ipaddress.ip_network(network)
    real = str(net[1234])
    fake = sanitizer().clean(real)
    assert fake != real
    assert ipaddress.ip_address(fake) in net


def test_public_addresses_become_documentation_addresses():
    fake = ipaddress.ip_address(sanitizer().clean("81.2.69.160"))
    assert any(
        fake in ipaddress.ip_network(n)
        for n in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")
    )


def test_more_public_addresses_than_the_documentation_ranges_hold():
    s = sanitizer()
    reals = [str(ipaddress.ip_address("81.0.0.1") + i) for i in range(900)]
    s.learn(reals)
    fakes = {s.clean(r) for r in reals}
    assert len(fakes) == 900
    assert not any(ipaddress.ip_address(f).is_global for f in fakes)


@pytest.mark.parametrize(
    "text",
    [
        *("127.0.0.1", "0.0.0.0", "255.255.255.0", "255.255.255.255", "224.0.0.251", "::1", "::"),
        *("ff:ff:ff:ff:ff:ff", "00:00:00:00:00:00", "12:34:56", "2024-01-02T10:11:12"),
        *("std::string", "1.3.6.1.4.1.311.2", "999.1.1.1"),
        "sha1 AB:CD:EF:01:23:45:67:89:AB:CD:EF:01:23:45:67:89:AB:CD",
    ],
)
def test_values_that_identify_nobody_are_kept(text):
    assert sanitizer().clean(text) == text


@pytest.mark.parametrize(
    ("text", "real"),
    [
        ("IP 81.2.69.160.53 > 10.0.0.1.4242: UDP", "81.2.69.160"),
        ("src10.9.8.7", "10.9.8.7"),
        ("[10.9.8.7]:443.", "10.9.8.7"),
        ("010.009.008.007 denied", "010.009.008.007"),
        ("host ip-10-9-8-7.ec2.internal", "10-9-8-7"),
        ("::ffff:81.2.69.160", "81.2.69.160"),
        ("::ffff:5102:45a0", "5102:45a0"),
        ("src:2a02:c7f::1 up", "2a02:c7f::1"),
        ("[2a02:c7f::1]:443", "2a02:c7f::1"),
        ("2A02:0C7F:0:0:0:0:0:1", "2A02:0C7F"),
        ("fe80::a00:27ff:fe4e:66a1%eth0", "a00:27ff:fe4e:66a1"),
        ("IP6 2a02:c7f::1.53 > x", "2a02:c7f::1"),
        ("MAC:08:00:27:4e:66:a1", "08:00:27:4e:66:a1"),
        ("08-00-27-4E-66-A1", "08-00-27-4E-66-A1"),
        ("0800.274e.66a1", "0800.274e.66a1"),
        ("MAC=08:00:27:4e:66:a1:52:54:00:12:35:02:08:00 SRC", "08:00:27:4e:66:a1"),
        ("08:00:27:4e:66:a1 then 0800274e66a1", "0800274e66a1"),
        ("q=%2010.9.8.7", "10.9.8.7"),
        (r"x\n10.9.8.7", "10.9.8.7"),
        ("ip=%5B2a02:c7f::1%5D", "2a02:c7f::1"),
    ],
)
def test_addresses_are_found_in_the_forms_logs_use(text, real):
    s = sanitizer()
    result = s.clean(text)
    assert real.lower() not in result.lower()
    assert s.find_leaks([result]) == []


def test_every_spelling_of_an_address_maps_to_one_stand_in():
    s = sanitizer()
    assert s.clean("010.009.008.007") == s.clean("10.9.8.7")
    assert s.clean("2A02:0C7F:0:0:0:0:0:1") == s.clean("2a02:c7f::1")
    mac = s.clean("08:00:27:4e:66:a1")
    assert re.fullmatch(r"([0-9a-f]{2}:){5}[0-9a-f]{2}", mac)
    assert s.clean("08-00-27-4E-66-A1") == mac.replace(":", "-").upper()
    assert s.clean("0800.274e.66a1").replace(".", "") == mac.replace(":", "")


def test_ipv6_classes_are_preserved():
    s = sanitizer()
    assert s.clean("2a02:c7f::1").startswith("2001:db8:")
    assert ipaddress.ip_address(s.clean("fd12:3456::9")) in ipaddress.ip_network("fc00::/7")
    assert ipaddress.ip_address(s.clean("fe80::9")).is_link_local


# --- names --------------------------------------------------------------------


def test_names_are_replaced_on_token_boundaries_only():
    result = sanitizer(usernames=["al"]).clean("alert: al failed, also AL and svc_al")
    assert result.startswith("alert: ")
    assert "also" in result
    assert not re.search(r"(?<![a-z0-9])al(?![a-z0-9])", result, re.IGNORECASE)


def test_longest_name_wins():
    s = sanitizer(organisations=["Northfield", "Northfield Dental"])
    long, short = s.clean("Northfield Dental|Northfield").split("|")
    assert "Dental" not in long
    assert long != short


def test_case_and_spelling_variants_share_a_stand_in():
    s = sanitizer(organisations=["Northfield Dental"])
    lower = s.clean("northfield-dental")
    assert s.clean("NORTHFIELD_DENTAL") == lower.upper()
    assert s.clean("NorthfieldDental").lower() == lower
    assert s.clean("Northfield Dental").lower() == lower


@pytest.mark.parametrize(
    "text",
    [
        r"C:\Users\jdoe\x",
        r"NORTHFIELD\\jdoe",
        "user=NORTHFIELD%5Cjdoe",
        r"line\njdoe",
        "jdoe@NORTHFIELD",
        "(jdoe)",
        "/home/jdoe/.ssh",
        "jdoe_backup",
    ],
)
def test_names_are_found_next_to_escapes_and_separators(text):
    s = sanitizer(usernames=["jdoe"], organisations=["Northfield"])
    result = s.clean(text)
    assert "jdoe" not in result.lower()
    assert "northfield" not in result.lower()


def test_generic_accounts_keep_their_meaning_unless_listed():
    text = '{"userName": "root", "message": "root logged in"}'
    assert sanitizer().clean(text) == text
    assert "root" not in sanitizer(usernames=["root"]).clean(text)


@pytest.mark.parametrize(
    "record",
    [
        {"user": {"name": "mkessler"}},
        {"organization": "mkessler"},
        {"TargetUserName": "MKESSLER"},
        {"user_name": r"CORPNET\mkessler"},
        {"message": "action=deny user=mkessler dst=x"},
        {"message": 'suser="mkessler" act=login'},
        {"message": 'app: {"suser": "mkessler", "note": "cut sho'},
        {"clientHostname": "mkessler"},
    ],
)
def test_names_are_picked_up_from_fields(record):
    s = sanitizer()
    result = s.sanitize([{**record, "text": "seen mkessler and CORPNET"}])
    assert "mkessler" not in json.dumps(result.rows).lower()
    assert result.leaks == []


def test_hosts_under_internal_domains():
    s = sanitizer(internal_domains=["corp.northfield.test"])
    s.learn("Jan 1 dc01 kernel: x")
    out = s.clean("DC01 dc01.corp.northfield.test www.corp.northfield.test corp.northfield.test")
    bare, host, www, domain = out.split()
    assert host == f"{bare.lower()}.{domain}"
    assert www == f"www.{domain}", "a generic label says nothing about the owner"
    assert domain.endswith(".example")
    assert "northfield" not in out


@pytest.mark.parametrize(
    "line",
    [
        "<86>Nov  4 02:11:09 app-07 sshd[1]: x",
        "Nov 14 2025 02:11:09 app-07 : %ASA-6-1: x",
        "<34>1 2025-11-04T02:11:09.003Z app-07 su - ID47 - x",
        '{"ServiceName": "APP-07$"}',
    ],
)
def test_devices_are_found_in_syslog_headers_and_machine_accounts(line):
    result = sanitizer().sanitize([{"text": line}, {"text": "reboot of app-07 done"}])
    assert "app-07" not in json.dumps(result.rows).lower()


@pytest.mark.parametrize(
    "line",
    [
        "Nov  4 02:11:09 sshd2[1]: session for x",
        "2025-11-04T02:11:09Z Connection closed by peer",
        "2025-11-04T02:11:09Z ERROR main: failed",
    ],
)
def test_other_words_after_a_timestamp_are_not_devices(line):
    assert sanitizer().clean(line) == line


def test_one_name_in_two_roles_has_one_stand_in():
    s = sanitizer(internal_domains=["corp.test"])
    record = {"TargetDomainName": "WS-0312", "Computer": "ws-0312.corp.test"}
    out = s.clean(record)
    assert out["TargetDomainName"].lower() == out["Computer"].split(".")[0]


@pytest.mark.parametrize(
    "record",
    [
        {"message": "logon on Computer=WS-FIN-07.corp.bank.test"},
        {"workstation": "ws-fin-07.corp.bank.test."},
        {"devname": "WS-FIN-07.corp.bank.test:514"},
        {"message": "<86>Nov  4 02:11:09 ws-fin-07.corp.bank.test sshd[1]: x"},
    ],
)
def test_full_names_in_fields_that_only_name_machines(record):
    s = sanitizer()
    other = {"text": "ws-fin-07 is ws-fin-07.corp.bank.test, root@ws-fin-07.corp.bank.test"}
    result = s.sanitize([record, other])
    assert "fin-07" not in json.dumps(result.rows).lower()
    assert "bank" not in json.dumps(result.rows).lower()
    assert result.leaks == []
    short, full, mail = re.findall(r"[\w.@-]+\w", result.rows[1]["text"].replace(" is ", " "))
    assert full.split(".")[0] == short
    assert mail == f"root@{full}"
    assert s.kept_domains(result.rows) == []


@pytest.mark.parametrize("key", ["serverHostname", "clientHostname"])
def test_public_sites_do_not_replace_ordinary_words(key):
    rows = [
        {key: "login.microsoftonline.test", "message": "GET https://login.microsoftonline.test/"},
        {"message": "Failed login for x, update later.", "eventType": "login", "login": "no"},
    ]
    s = sanitizer()
    assert s.sanitize(rows).rows == rows
    assert s.kept_domains(rows) == ["microsoftonline.test"]


def test_a_machine_named_like_an_ordinary_word():
    rows = [
        {"computer": "mercury.bank.test", "text": "mercury.bank.test up"},
        {"text": "the planet Mercury"},
    ]
    s = sanitizer()
    result = s.sanitize(rows)
    assert "bank" not in json.dumps(result.rows)
    assert result.rows[1] == rows[1]
    assert result.leaks == []
    assert s.kept_labels(result.rows) == ["mercury"]
    assert s.kept_labels(result.rows[:1]) == []


@pytest.mark.parametrize("user", ["syslog", "man", "backup", "login"])
def test_accounts_that_every_system_has_are_kept(user):
    record = {"userName": user, "text": f"session opened for {user}"}
    assert sanitizer().clean(record) == record


def test_generic_full_names_are_kept():
    record = {"computer": "localhost.localdomain"}
    assert sanitizer().clean(record) == record


def test_domains_left_in_place_are_listed():
    rows = [
        {"host": "db1.corp.bank.test", "text": "x"},
        {"hostname": "www.shop.test:443", "dhost": "gone.test", "shost": "a.known.test"},
        {"computer": "ws1.eu.bank.test", "text": "dc1.eu.bank.test"},
        {"hostname": "10.9.8.7", "host": "v1.2"},
    ]
    s = sanitizer(internal_domains=["known.test"])
    result = s.sanitize(rows)
    assert s.kept_domains(result.rows) == [
        "corp.bank.test",
        "eu.bank.test",
        "gone.test",
        "shop.test",
    ]
    assert s.kept_domains([{"text": "xcorp.bank.test"}]) == []


def test_public_names_are_kept_unless_listed():
    s = sanitizer(organisations=["Fortinet"])
    s.keep(["The Cisco Project", "Fortinet"])
    text = "Cisco project, Fortinet"
    record = {"userName": "cisco", "company": "Fortinet", "host": "ci", "text": text}
    out = s.clean(record)
    assert out["userName"] == "cisco"
    assert out["text"].startswith("Cisco project, ")
    assert "Fortinet" not in out["text"]
    assert "ci" not in out["host"]
    assert s.kept_names == {"cisco"}


def test_well_known_groups_keep_their_meaning():
    text = '{"TargetUserName": "Domain Admins"}'
    assert sanitizer().clean(text) == text


@pytest.mark.parametrize("text", ["to=jo%40corp.test", r"cut\ncorp.test", "a%2Fdb1.corp.test"])
def test_domains_are_found_after_escapes(text):
    s = sanitizer(internal_domains=["corp.test"])
    out = s.clean(text)
    assert "corp.test" not in out
    assert s.find_leaks([out]) == []


def test_a_domain_glued_to_other_text_is_reported():
    result = sanitizer(internal_domains=["corp.test"]).sanitize([chat("see notcorp.test")])
    assert [(leak.kind, leak.exact) for leak in result.leaks] == [("domain", False)]


def test_code_is_not_mistaken_for_accounts():
    text = "f(user=name, host=value)\nname = data"
    assert sanitizer().clean(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "08:00:27:4e:66:a1.db7.corp.test",
        "2a02:c7f::9.db7.corp.test",
        "Acme Corp@corp.test",
        "08:00:27:4e:66:a1:52:54:00:12:35:02",
        "vlan 22:08:00:27:4e:66:a1",
        "port 22-08:00:27:4e:66:a1-81.2.69.160",
        "db7.corp.test-10.9.8.7_corp.test",
    ],
)
def test_values_that_touch_do_not_hide_each_other(text):
    s = sanitizer(internal_domains=["corp.test"], organisations=["Acme Corp"])
    out = s.clean(text).lower()
    for real in ("08:00:27", "52:54:00", "2a02", "acme", "corp.test", "81.2.69", "10.9.8.7"):
        assert real not in out


@pytest.mark.parametrize(
    ("text", "real"),
    [
        ("from c-73-12-44-9.hsd1.wa.isp.test[73.12.44.9]", "73-12-44-9"),
        ("dhcp-10-20-1-44 (10.20.1.44)", "10-20-1-44"),
        ("1-73-12-44-9.isp.test 73.12.44.9", "73-12-44-9"),
        ("host_010_020_001_044 10.20.1.44", "010_020_001_044"),
        ("9-44-12-73.static.isp.test [73.12.44.9]", "9-44-12-73"),
    ],
)
def test_host_names_made_of_a_known_address(text, real):
    s = sanitizer()
    result = s.clean(text)
    assert real not in result
    assert s.find_leaks([result]) == []
    leaks = [leak.kind for leak in s.find_leaks([real])]
    assert leaks == ["ipv4"]


def test_a_host_name_and_its_address_share_a_stand_in():
    name, reverse, address = (
        sanitizer().clean("c-73-12-44-9 r-9-44-12-73 73.12.44.9").replace("-", ".").split()
    )
    assert name == f"c.{address}"
    assert reverse.split(".")[1:] == address.split(".")[::-1]


def test_other_numbers_joined_by_dashes_are_kept():
    text = "part 73-12-44-9, 10_20_1_44 and 2024-10-12-44 for 8.8.4.4"
    assert sanitizer().clean(text).startswith("part 73-12-44-9, 10_20_1_44 and 2024-10-12-44 for ")


def test_an_address_at_the_end_of_an_object_identifier_is_reported():
    rows = [chat("10.9.8.7 up"), chat("1.3.6.1.2.1.4.20.1.1.10.9.8.7")]
    leaks = sanitizer().sanitize(rows).leaks
    assert [(leak.row, leak.kind, leak.exact) for leak in leaks] == [(2, "ipv4", False)]


def test_only_whole_domains_match():
    s = sanitizer(internal_domains=["corp.test", "eu.corp.test", "lan"])
    assert s.clean("notcorp.test example.org the lan is up") == (
        "notcorp.test example.org the lan is up"
    )
    assert "nas01" not in s.clean("nas01.lan")
    assert "eu" not in s.clean("db7.eu.corp.test").split(".")


def test_email_reuses_the_stand_ins_of_its_user_and_domain():
    s = sanitizer(internal_domains=["northfield.test"])
    s.learn("jdoe@northfield.test")
    mail, user, host = s.clean("jdoe@northfield.test jdoe northfield.test").split()
    assert mail == f"{user}@{host}"


def test_external_and_quoted_emails_are_replaced():
    result = sanitizer().clean("from='pat.lee+x@partner.com' to=<kim@mail.partner.com>")
    assert "partner" not in result
    assert "pat" not in result
    assert result.count("@") == 2


def test_unusable_names_are_refused():
    with pytest.raises(ConfigError, match="two characters"):
        sanitizer(usernames=["-"])
    with pytest.raises(ConfigError, match="domain"):
        sanitizer(internal_domains=["not a domain"])


# --- structure ----------------------------------------------------------------


def test_every_message_is_sanitized_and_json_stays_valid():
    answer = json.dumps(
        {"userName": "jdoe", "clientIP": "81.2.69.160", "path": "C:\\x\njdoe", "n": 1.50}, indent=4
    )
    row = chat("jdoe from 81.2.69.160", answer)
    row["messages"].insert(0, {"role": "system", "content": "You help jdoe."})
    row["messages"][-1]["tool_calls"] = [
        {"id": "1", "function": {"name": "block", "arguments": '{"ip": "81.2.69.160"}'}}
    ]
    result = sanitizer().sanitize([row])
    text = json.dumps(result.rows)
    assert "jdoe" not in text
    assert "81.2.69.160" not in text
    messages = result.rows[0]["messages"]
    parsed = json.loads(messages[2]["content"])
    assert parsed["userName"] in messages[0]["content"]
    assert parsed["path"] == f"C:\\x\n{parsed['userName']}"
    assert messages[2]["content"].startswith('{\n    "userName"')
    call = messages[2]["tool_calls"][0]
    assert json.loads(call["function"]["arguments"])["ip"] == parsed["clientIP"]
    assert call["function"]["name"] == "block"


def test_json_layout_numbers_and_repeated_keys_survive():
    text = '{ "a":1.50 ,"user":"jdoe","user":"kpark", "u":"\\u00e9 jdoe" }'
    out = sanitizer().clean(text)
    assert "jdoe" not in out
    assert "kpark" not in out
    assert out.startswith('{ "a":1.50 ,"user":"')
    assert "\\u00e9 " in out


def test_json_inside_prose_and_inside_strings():
    inner = json.dumps({"password": 'a"b c', "userName": "jdoe"})
    fenced = f"Result:\n```json\n{inner}\n```"
    out = sanitizer().clean(json.dumps({"message": fenced}))
    decoded = json.loads(out)["message"]
    parsed = json.loads(decoded.split("```json\n")[1].removesuffix("\n```"))
    assert parsed["password"] == MASK
    assert parsed["userName"] != "jdoe"


def test_message_keys_and_roles_are_untouched():
    row = chat("hello content", "ok")
    result = sanitizer(usernames=["content", "assistant"]).sanitize([row])
    assert [m["role"] for m in result.rows[0]["messages"]] == ["user", "assistant"]
    assert "content" not in result.rows[0]["messages"][0]["content"]


# --- credentials ----------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "login password=hunter2secret ok",
        '{"password": "correct horse battery"}',
        '{"api-key": "abcd efgh"}',
        '{"accessToken": "zzzzyyyyxxxx"}',
        '{"pin": 1, "password": 12345678}',
        '{"credentials": {"p": "correct horse"}}',
        "Authorization: Bearer abcdefghijklmnop",
        'User ID=svc;Pwd=hunter2x! and login password="correct horse battery"',
    ],
)
def test_credentials_are_masked(text):
    s = sanitizer()
    out = s.clean(text)
    assert MASK in out
    for secret in ("hunter2", "horse", "efgh", "zzzz", "12345678", "abcdefghijkl"):
        assert secret not in out
    if text.startswith("{"):
        json.loads(out)
    assert s.find_leaks([out]) == []


def test_tool_schemas_keep_their_secret_parameters():
    schema = {
        "type": "object",
        "properties": {
            "username": {"type": "string"},
            "password": {"type": "string", "description": "new password for jdoe"},
            "api_key": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "token": {"$ref": "#/$defs/Token"},
        },
        "required": ["username", "password"],
        "$defs": {"Token": {"type": "string", "minLength": 3}},
    }
    tools = [{"type": "function", "function": {"name": "reset_password", "parameters": schema}}]
    row = {**chat("Tools:\n" + json.dumps(tools, indent=1)), "tools": tools}
    s = sanitizer(usernames=["jdoe"])
    result = s.sanitize([row])
    (clean,) = result.rows
    assert "jdoe" not in json.dumps(clean)
    assert result.leaks == []
    embedded = json.loads(clean["messages"][0]["content"].removeprefix("Tools:\n"))
    for found in (clean["tools"], embedded):
        parameters = found[0]["function"]["parameters"]
        password = parameters["properties"].pop("password")
        assert password["description"].startswith("new password for ")
        expected = {**schema, "properties": dict(schema["properties"])}
        del expected["properties"]["password"]
        assert parameters == expected


@pytest.mark.parametrize("embedded", [False, True])
def test_real_secrets_near_schemas_are_masked(embedded):
    value = {
        "properties": {
            "password": {"type": "string", "default": "correct horse", "examples": ["horse 1"]},
            "secret": {"type": "string", "value": "correct horse"},
            "token": "correct horse",
            "note": {"password": {"type": "correct horse"}},
        },
        "arguments": {"password": {"type": "correct horse"}},
    }
    s = sanitizer()
    out = s.clean(json.dumps(value) if embedded else value)
    out = json.loads(out) if embedded else out
    assert "horse" not in json.dumps(out)
    assert out["properties"] == {
        "password": {"type": "string", "default": MASK, "examples": [MASK]},
        "secret": MASK,
        "token": MASK,
        "note": {"password": MASK},
    }
    assert s.find_leaks([out]) == []


def test_code_about_passwords_survives():
    tools = [{"name": "login", "parameters": {"properties": {"password": {"type": "string"}}}}]
    rows = [
        chat(f"You have these tools: {tools}", "password: { type: String, required: true }"),
        chat("explain", 'pw = getpass.getpass("Password:").strip() or default'),
        chat("q", 'cd $(dirname "$0"); PWD=$(pwd) ; export PWD\npwd = os.getcwd()'),
    ]
    result = sanitizer().sanitize(rows)
    assert result.rows == rows
    assert result.leaks == []


def test_half_a_character_in_embedded_json_can_still_be_written():
    s = sanitizer(usernames=["jdoe"])
    out = s.clean('{"é": "é jdoe \\ud83d"}')
    assert "jdoe" not in out
    json.loads(out.encode("utf-8"))


def test_flags_about_passwords_are_not_credentials():
    text = '{"passwordExpired": true, "password": ""}'
    assert sanitizer().clean(text) == text


# --- leak check -----------------------------------------------------------------


def test_leaks_are_reported_without_the_value():
    s = sanitizer(usernames=["mkessler"], organisations=["Acme"])
    s.learn("8.8.4.4 mail to a.b@partner.com 08:00:27:4e:66:a1 2a02:c7f::1")
    rows = [
        chat("fine"),
        chat("MKessler at 8.8.4.4", "08:00:27:4e:66:a1 and 2a02:c7f::1"),
        chat("a.b@partner.com", "password=hunter2secret"),
        chat("via acmevpn"),
    ]
    leaks = s.find_leaks(rows)
    assert {(k.row, k.kind, k.exact) for k in leaks} == {
        (2, "user", True),
        (2, "ipv4", True),
        (2, "mac", True),
        (2, "ipv6", True),
        (3, "email", True),
        (3, "credential", True),
        (4, "org", False),
    }
    report = " ".join(map(str, leaks))
    for value in ("mkessler", "8.8.4.4", "hunter2", "acmevpn"):
        assert value not in report.lower()


def test_names_inside_longer_words_are_reported_but_not_replaced():
    result = sanitizer(organisations=["acme"]).sanitize([chat("tunnel acmevpn01 to acme")])
    assert "acmevpn01" in result.rows[0]["messages"][0]["content"]
    assert [(leak.kind, leak.exact) for leak in result.leaks] == [("org", False)]


def test_a_real_user_named_like_a_stand_in_is_not_reported():
    result = sanitizer(usernames=["alice", "bob", "wendy9"]).sanitize([chat("alice bob wendy9 x")])
    assert result.leaks == []


def test_the_result_does_not_contain_salt_or_mapping():
    result = sanitizer(usernames=["jdoe"]).sanitize([chat("jdoe 8.8.8.8")])
    assert "0123456789abcdef" not in repr(result)
    assert "jdoe" not in repr(result)


def test_hostile_input_does_not_blow_up():
    s = sanitizer(internal_domains=["corp.test"], usernames=["jdoe"])
    for text in ("[" * 5000, "a." * 20000, "1:" * 20000, "a-" * 1000 + "@", '{"a":' * 3000):
        s.clean(text)
        s.kept_domains([text])
